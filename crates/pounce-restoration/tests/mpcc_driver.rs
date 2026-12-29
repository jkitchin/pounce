//! End-to-end tests of `pounce_restoration::mpcc_driver::solve_mpcc`: real
//! solves through `IpoptApplication`, on models whose answers are known in
//! closed form.

// Test-only shapes: a dense model spelled out loop by loop reads closer to
// the math than iterator chains, and the boxed callbacks are the model.
#![allow(clippy::type_complexity, clippy::needless_range_loop)]

use pounce_algorithm::application::{
    IpoptApplication, Ma57Config, default_backend_factory_with_sink, feral_config_from_options,
};
use pounce_algorithm::mpcc::{
    EXACT_STAGE_TAU, MpccStage, Reported, SCHOLTES_SCHEDULE, StationarityClass, TOUCHED_OPTIONS,
    opinion_rung_budget, schedule_opinion_budget,
};
use pounce_common::types::{Index, Number};
use pounce_nlp::mpcc::ComplementarityPair;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use pounce_restoration::mpcc_driver::{MpccOutcome, MpccSolveRecord, solve_mpcc};
use pounce_restoration::resto_alg_builder::RestoAlgorithmBuilder;
use pounce_restoration::resto_inner_solver::{
    InnerBackendFactoryFactory, make_default_restoration_factory_provider,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

const INF: Number = 1e19;

type Fx = Box<dyn Fn(&[Number]) -> Number>;
type Vx = Box<dyn Fn(&[Number]) -> Vec<Number>>;
type Mx = Box<dyn Fn(&[Number]) -> Vec<Vec<Number>>>;

/// A small dense-derivative model: objective, constraints, their Jacobian,
/// and the per-function Hessians (objective first, then one per row), so the
/// Lagrangian Hessian is assembled exactly.
struct Dense {
    n: usize,
    m: usize,
    x_l: Vec<Number>,
    x_u: Vec<Number>,
    g_l: Vec<Number>,
    g_u: Vec<Number>,
    x0: Vec<Number>,
    f: Fx,
    grad: Vx,
    g: Vx,
    jac: Mx,
    /// `hess(x)[0]` is ∇²f, `hess(x)[1 + i]` is ∇²g_i, each n×n.
    hess: Box<dyn Fn(&[Number]) -> Vec<Vec<Vec<Number>>>>,
    finalized: Rc<RefCell<Vec<Vec<Number>>>>,
}

impl TNLP for Dense {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: self.n as Index,
            m: self.m as Index,
            nnz_jac_g: (self.n * self.m) as Index,
            nnz_h_lag: (self.n * (self.n + 1) / 2) as Index,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&self.x_l);
        b.x_u.copy_from_slice(&self.x_u);
        b.g_l.copy_from_slice(&self.g_l);
        b.g_u.copy_from_slice(&self.g_u);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&self.x0);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some((self.f)(x))
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&(self.grad)(x));
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g.copy_from_slice(&(self.g)(x));
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for r in 0..self.m {
                    for c in 0..self.n {
                        irow[r * self.n + c] = r as Index;
                        jcol[r * self.n + c] = c as Index;
                    }
                }
            }
            SparsityRequest::Values { values } => {
                let j = (self.jac)(x.unwrap());
                for r in 0..self.m {
                    for c in 0..self.n {
                        values[r * self.n + c] = j[r][c];
                    }
                }
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _: bool,
        s: Number,
        lam: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let mut k = 0;
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for r in 0..self.n {
                    for c in 0..=r {
                        irow[k] = r as Index;
                        jcol[k] = c as Index;
                        k += 1;
                    }
                }
            }
            SparsityRequest::Values { values } => {
                let h = (self.hess)(x.unwrap());
                let lam = lam.unwrap();
                for r in 0..self.n {
                    for c in 0..=r {
                        let mut v = s * h[0][r][c];
                        for i in 0..self.m {
                            v += lam[i] * h[1 + i][r][c];
                        }
                        values[k] = v;
                        k += 1;
                    }
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, _: &IpoptData, _: &IpoptCq) {
        self.finalized.borrow_mut().push(sol.x.to_vec());
    }
}

fn app() -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.options_mut()
        .set_integer_value("print_level", 0, true, false)
        .unwrap();
    app.initialize().unwrap();
    let feral_cfg = feral_config_from_options(app.options());
    let sink = app.restoration_summary_sink();
    let bff_mint = move || -> InnerBackendFactoryFactory {
        let feral_cfg = feral_cfg.clone();
        let sink = std::sync::Arc::clone(&sink);
        Box::new(move || {
            default_backend_factory_with_sink(
                feral_cfg.clone(),
                Ma57Config::default(),
                std::sync::Arc::clone(&sink),
            )
        })
    };
    let provider = make_default_restoration_factory_provider(
        RestoAlgorithmBuilder::new(),
        app.algorithm_builder_from_options(),
        bff_mint,
    );
    app.set_restoration_factory_provider(provider);
    app
}

/// `benchmarks/mpcc`'s `qpec_small`:
///
/// ```text
/// min (x-1)^2 + (y1-1)^2 + y2^2,   0 <= x <= 2
///     0 <= y1 ⟂ 2 y1 - 1 - x >= 0
///     0 <= y2 ⟂ 2 y2 - 1 + x >= 0
/// ```
///
/// The answer is `(1, 1, 0)`, with the second pair **biactive** there — the
/// case the exact product is recorded failing on from some starts through
/// `benchmarks/mpcc`'s Python path. Through this path the exact-product stage
/// alone reaches it from all three starts (29, 38 and 29 iterations when
/// written), so this test is about the answer and the single finalize, not
/// about which stage produced it; the fallback is the next test's job.
fn qpec_small(x0: [Number; 3], finalized: Rc<RefCell<Vec<Vec<Number>>>>) -> Dense {
    let zero = || vec![vec![0.0; 3]; 3];
    Dense {
        n: 3,
        m: 2,
        x_l: vec![0.0, 0.0, 0.0],
        x_u: vec![2.0, INF, INF],
        g_l: vec![0.0, 0.0],
        g_u: vec![INF, INF],
        x0: x0.to_vec(),
        f: Box::new(|x| (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2) + x[2] * x[2]),
        grad: Box::new(|x| vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] - 1.0), 2.0 * x[2]]),
        g: Box::new(|x| vec![2.0 * x[1] - 1.0 - x[0], 2.0 * x[2] - 1.0 + x[0]]),
        jac: Box::new(|_| vec![vec![-1.0, 2.0, 0.0], vec![1.0, 0.0, 2.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            for i in 0..3 {
                f[i][i] = 2.0;
            }
            vec![f, zero(), zero()]
        }),
        finalized,
    }
}

fn qpec_pairs() -> Vec<ComplementarityPair> {
    vec![
        ComplementarityPair { row: 0, var: 1 },
        ComplementarityPair { row: 1, var: 2 },
    ]
}

#[test]
fn qpec_small_reaches_the_answer_from_every_gate0_start() {
    for x0 in [[0.0, 0.5, 0.5], [0.0, 0.0, 0.0], [2.0, 1.5, 0.0]] {
        let finalized = Rc::new(RefCell::new(Vec::new()));
        let mut app = app();
        let tnlp: Rc<RefCell<dyn TNLP>> =
            Rc::new(RefCell::new(qpec_small(x0, Rc::clone(&finalized))));
        let mut lines = Vec::new();
        let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |l| {
            lines.push(l.to_string())
        })
        .unwrap();
        assert!(
            out.accepted_by.is_some(),
            "start {x0:?}: no stage accepted: {:?}",
            out.solves
        );
        assert!(
            out.max_abs_product <= 1e-4,
            "start {x0:?}: {}",
            out.max_abs_product
        );
        for (got, want) in out.x.iter().zip([1.0, 1.0, 0.0]) {
            assert!((got - want).abs() < 1e-4, "start {x0:?}: x = {:?}", out.x);
        }
        // Strongly stationary, with the second pair biactive.
        let cert = out.certificate.as_ref().unwrap();
        assert_eq!(
            (cert.class, cert.n_biactive),
            (StationarityClass::S, 1),
            "start {x0:?}: {cert:?}"
        );
        // The model saw exactly one solution, and it is the reported one.
        let seen = finalized.borrow();
        assert_eq!(seen.len(), 1, "start {x0:?}: {} finalizes", seen.len());
        assert_eq!(seen[0], out.x);
    }
}

/// Two variables, one equality and two pairs: the exact product would make
/// three equalities in two unknowns, which the solver refuses before
/// iterating (`Not_Enough_Degrees_Of_Freedom`, as upstream Ipopt does). The
/// continuation's products are inequalities, and its finish falls back to
/// `G·H <= 0` for the same reason. The only feasible point is (0.5, 0.5).
///
/// ```text
/// min (x-0.3)^2 + (y-0.9)^2   s.t.  x + y = 1
///     0 <= x ⟂ y - 0.5 >= 0,   0 <= y ⟂ x - 0.5 >= 0
/// ```
#[test]
fn an_over_determined_model_is_answered_through_the_inequality_finish() {
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let zero = || vec![vec![0.0; 2]; 2];
    let model = Dense {
        n: 2,
        m: 3,
        x_l: vec![0.0, 0.0],
        x_u: vec![INF, INF],
        g_l: vec![1.0, 0.5, 0.5],
        g_u: vec![1.0, INF, INF],
        x0: vec![0.2, 0.2],
        f: Box::new(|x| (x[0] - 0.3).powi(2) + (x[1] - 0.9).powi(2)),
        grad: Box::new(|x| vec![2.0 * (x[0] - 0.3), 2.0 * (x[1] - 0.9)]),
        g: Box::new(|x| vec![x[0] + x[1], x[1], x[0]]),
        jac: Box::new(|_| vec![vec![1.0, 1.0], vec![0.0, 1.0], vec![1.0, 0.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero(), zero(), zero()]
        }),
        finalized: Rc::clone(&finalized),
    };
    let pairs = vec![
        ComplementarityPair { row: 1, var: 0 },
        ComplementarityPair { row: 2, var: 1 },
    ];
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let out = solve_mpcc(&mut app, tnlp, pairs, &mut |_| {}).unwrap();
    assert_eq!(
        out.accepted_by,
        Some(MpccStage::Continuation),
        "{:?}",
        out.solves
    );
    assert!(
        out.solves
            .iter()
            .any(|s| s.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom),
        "the equality finish should have been refused: {:?}",
        out.solves
    );
    // A refused solve never iterated. It used to be recorded with the
    // iteration count of the solve before it -- the application's statistics
    // were left standing by a solve that returned before running -- and
    // `total_iterations` counted those iterations twice.
    for s in &out.solves {
        if s.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom {
            assert_eq!(s.iterations, 0, "{:?}", out.solves);
        }
    }
    assert_eq!(
        out.total_iterations,
        out.solves.iter().map(|s| s.iterations).sum::<usize>(),
        "{:?}",
        out.solves
    );
    assert!(
        (out.x[0] - 0.5).abs() < 1e-5 && (out.x[1] - 0.5).abs() < 1e-5,
        "{:?}",
        out.x
    );
    assert_eq!(finalized.borrow().len(), 1);
    // Three active gradients in R^2: MPCC-LICQ fails, the multipliers are a
    // set, and with no biactive pair the set search finds S.
    let cert = out.certificate.unwrap();
    assert_eq!(
        (cert.class, cert.n_biactive, cert.multipliers_unique),
        (StationarityClass::S, 0, false),
        "{cert:?}"
    );
}

/// `ralph1`: `min 2x - y,  x >= 0,  0 <= y ⟂ y - x >= 0`. The solution is the
/// origin, where no S-stationary multiplier exists (it is M-stationary only).
/// The driver converges there and must say so: accepted, but certified W,
/// not S — the case where "the solver succeeded" and "this is a strongly
/// stationary point" part ways. Three active gradients in R^2 make the
/// multipliers a set, so this exercises the certificate's set search; its
/// unique-multiplier path is covered by `pounce_algorithm::mpcc`'s tests.
#[test]
fn a_converged_point_that_is_not_strongly_stationary_is_reported_as_such() {
    let zero = || vec![vec![0.0; 2]; 2];
    let model = Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, 0.0],
        x_u: vec![INF, INF],
        g_l: vec![0.0],
        g_u: vec![INF],
        x0: vec![1.0, 2.0],
        f: Box::new(|x| 2.0 * x[0] - x[1]),
        grad: Box::new(|_| vec![2.0, -1.0]),
        g: Box::new(|x| vec![x[1] - x[0]]),
        jac: Box::new(|_| vec![vec![-1.0, 1.0]]),
        hess: Box::new(move |_| vec![zero(), zero()]),
        finalized: Rc::new(RefCell::new(Vec::new())),
    };
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 0, var: 1 }],
        &mut |_| {},
    )
    .unwrap();
    // A W point is a fallback, not an answer (PR review): `accepted_by` is
    // reserved for a strongly stationary answer.
    assert_eq!(out.accepted_by, None, "{:?}", out.solves);
    assert!(out.fallback.is_some(), "{:?}", out.solves);
    assert!(
        matches!(out.reported, Reported::WeakFallback(_)),
        "{:?}",
        out.reported
    );
    assert!(out.x.iter().all(|v| v.abs() < 1e-4), "{:?}", out.x);
    let cert = out.certificate.unwrap();
    assert_eq!(
        (cert.class, cert.n_biactive),
        (StationarityClass::W, 1),
        "{cert:?}"
    );
}

/// CALIPSO.jl's `nonconvex/complementarity` example, pairs declared:
///
/// ```text
/// min (x0 - 5)^2 + (2 x1 + 1)^2,   x >= 0,
///   2(x1 - 1) - 1.5 x1 + x2 - 0.5 x3 + x4 = 0
///   3 x0 - x1 - 3 - x5 = 0,  -x0 + 0.5 x1 + 4 - x6 = 0,  -x0 - x1 + 7 - x7 = 0
///   0 <= x_{2+k}  ⟂  x_{5+k} >= 0,   k = 0, 1, 2
/// ```
///
/// From the origin the exact-product stage converges to a W-stationary point
/// at objective 85; the continuation reaches the S-stationary optimum
/// `(1, 0, 2, 0, 0, 0, 3, 6)` at 17. A W point must not end the ladder.
#[test]
fn a_weakly_stationary_point_does_not_stop_the_search_for_a_strong_one() {
    let zero = || vec![vec![0.0; 8]; 8];
    let unit = |j: usize| {
        let mut r = vec![0.0; 8];
        r[j] = 1.0;
        r
    };
    let model = Dense {
        n: 8,
        m: 7,
        x_l: vec![0.0; 8],
        x_u: vec![INF; 8],
        g_l: vec![0.0; 7],
        g_u: vec![0.0, 0.0, 0.0, 0.0, INF, INF, INF],
        x0: vec![0.0; 8],
        f: Box::new(|x| (x[0] - 5.0).powi(2) + (2.0 * x[1] + 1.0).powi(2)),
        grad: Box::new(|x| {
            let mut g = vec![0.0; 8];
            g[0] = 2.0 * (x[0] - 5.0);
            g[1] = 4.0 * (2.0 * x[1] + 1.0);
            g
        }),
        g: Box::new(|x| {
            vec![
                2.0 * (x[1] - 1.0) - 1.5 * x[1] + x[2] - 0.5 * x[3] + x[4],
                3.0 * x[0] - x[1] - 3.0 - x[5],
                -x[0] + 0.5 * x[1] + 4.0 - x[6],
                -x[0] - x[1] + 7.0 - x[7],
                x[5],
                x[6],
                x[7],
            ]
        }),
        jac: Box::new(move |_| {
            vec![
                vec![0.0, 0.5, 1.0, -0.5, 1.0, 0.0, 0.0, 0.0],
                vec![3.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                vec![-1.0, 0.5, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
                vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                unit(5),
                unit(6),
                unit(7),
            ]
        }),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 8.0;
            let mut h = vec![f];
            h.extend((0..7).map(|_| zero()));
            h
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    };
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let pairs = (0..3)
        .map(|k| ComplementarityPair {
            row: 4 + k,
            var: 2 + k,
        })
        .collect();
    let out = solve_mpcc(&mut app, tnlp, pairs, &mut |_| {}).unwrap();
    // The S optimum is the answer, whichever stage's copy of it is reported:
    // under the coupled continuation the exact stage's relaxed path reaches
    // the same point and wins the comparison by solver noise.
    assert!(
        matches!(
            out.accepted_by,
            Some(MpccStage::Continuation | MpccStage::Exact)
        ),
        "{:?}",
        out.solves
    );
    for (got, want) in out.x.iter().zip([1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 6.0]) {
        assert!((got - want).abs() < 1e-4, "x = {:?}", out.x);
    }
    assert_eq!(out.certificate.unwrap().class, StationarityClass::S);
}

/// Two branches, two objectives:
///
/// ```text
/// min (x - 0.9)^2 + (y - 1)^2   s.t.  0 <= x ⟂ y >= 0
/// ```
///
/// `(0, 1)` at 0.81 is the optimum; `(0.9, 0)` at 1.0 is an S-stationary
/// local minimum. From `(0.9, 0.01)` the cold exact product commits to the
/// near branch and stops at the local minimum, while a relaxation sees both.
/// Every candidate runs (the continuation, and the exact stage's relaxed path
/// and cold solve), and the lower objective is the answer whichever produced
/// it.
#[test]
fn the_continuation_and_the_exact_product_both_run_and_the_lower_objective_wins() {
    let model = two_branch([0.9, 0.01]);
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let mut lines = Vec::new();
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 0, var: 0 }],
        &mut |l| lines.push(l.to_string()),
    )
    .unwrap();
    let solved: Vec<_> = lines
        .iter()
        .filter(|l| l.contains("solved the model"))
        .collect();
    assert!(
        solved.len() >= 2 && solved.iter().any(|l| l.contains("exact product")),
        "both stages answer: {lines:#?}"
    );
    assert!(
        out.x[0].abs() < 1e-5 && (out.x[1] - 1.0).abs() < 1e-5,
        "{:?} {lines:#?}",
        out.x
    );
    assert_eq!(out.certificate.unwrap().class, StationarityClass::S);
    assert!(out.solves.iter().all(|s| s.stage != MpccStage::Penalty));
}

/// The previous model maximized through `obj_scaling_factor = -1`
/// (upstream's spelling of "maximize"): same answer, certified S. The stage
/// comparison and the certificate work on the minimized `σ·f`; on the raw
/// `f` the certificate's multipliers carry the wrong sign.
#[test]
fn a_negative_obj_scaling_factor_is_maximized_and_certified_on_its_sign() {
    let zero = || vec![vec![0.0; 2]; 2];
    let model = Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![0.0],
        g_u: vec![INF],
        x0: vec![0.9, 0.01],
        f: Box::new(|x| -((x[0] - 0.9).powi(2) + (x[1] - 1.0).powi(2))),
        grad: Box::new(|x| vec![-2.0 * (x[0] - 0.9), -2.0 * (x[1] - 1.0)]),
        g: Box::new(|x| vec![x[1]]),
        jac: Box::new(|_| vec![vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = -2.0;
            f[1][1] = -2.0;
            vec![f, zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    };
    let mut app = app();
    app.options_mut()
        .read_from_str("obj_scaling_factor -1\n", true)
        .unwrap();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 0, var: 0 }],
        &mut |_| {},
    )
    .unwrap();
    assert!(
        out.x[0].abs() < 1e-5 && (out.x[1] - 1.0).abs() < 1e-5,
        "{:?} {:?}",
        out.x,
        out.solves
    );
    assert_eq!(out.certificate.unwrap().class, StationarityClass::S);
    assert!(
        matches!(out.reported, Reported::Answer(_)),
        "{:?}",
        out.reported
    );
}

/// `Dense` with an intermediate callback that stops the solve on its
/// `stop_at`-th call.
struct Stopping {
    inner: Dense,
    calls: Rc<RefCell<usize>>,
    stop_at: usize,
    /// `false` on the `stop_at`-th call only (a stop button), rather than
    /// on every call from there on.
    once: bool,
    /// Sleep this many milliseconds in the given call, to spend a wall-time
    /// limit at a chosen point of the run.
    nap: Option<(usize, u64)>,
    /// The call numbers that saw iteration 0: one per interior-point pass.
    starts: Rc<RefCell<Vec<usize>>>,
}

impl TNLP for Stopping {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.get_nlp_info()
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], n: bool) -> Option<Number> {
        self.inner.eval_f(x, n)
    }
    fn eval_grad_f(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_grad_f(x, n, g)
    }
    fn eval_g(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_g(x, n, g)
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, n: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.eval_jac_g(x, n, mode)
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        n: bool,
        s: Number,
        lam: Option<&[Number]>,
        nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner.eval_h(x, n, s, lam, nl, mode)
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, d: &IpoptData, q: &IpoptCq) {
        self.inner.finalize_solution(sol, d, q)
    }
    fn wants_intermediate_callback(&self) -> bool {
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, _: &IpoptData, _: &IpoptCq) -> bool {
        *self.calls.borrow_mut() += 1;
        let k = *self.calls.borrow();
        if st.iter == 0 {
            self.starts.borrow_mut().push(k);
        }
        if let Some((at, ms)) = self.nap
            && at == k
        {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
        if self.once {
            k != self.stop_at
        } else {
            k < self.stop_at
        }
    }
}

/// The caller's intermediate callback reaches the lowered solves and can
/// stop them (PR review of #1103: `MpccTnlp` dropped it, so a callback that
/// returned `false` on its 3rd call was never called and the run reported
/// `Solve_Succeeded`). A stop ends the whole ladder: no later stage runs.
#[test]
fn the_callers_intermediate_callback_is_called_and_can_stop_the_solve() {
    let calls = Rc::new(RefCell::new(0));
    let model = Stopping {
        inner: qpec_small([0.0, 0.5, 0.5], Rc::new(RefCell::new(Vec::new()))),
        calls: Rc::clone(&calls),
        stop_at: 3,
        once: false,
        nap: None,
        starts: Rc::default(),
    };
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |_| {}).unwrap();
    assert_eq!(*calls.borrow(), 3, "{:?}", out.solves);
    assert_eq!(out.status, ApplicationReturnStatus::UserRequestedStop);
    assert_eq!(out.solves.len(), 1, "the ladder went on: {:?}", out.solves);
    assert_eq!(out.accepted_by, None);
}

/// A stop wherever it lands — a relaxation, the primal-only rung, the
/// continuation's finish, the exact stage's retry — ends the run there
/// (PR review of #1103: a stop in an unchecked solve was dropped, and one
/// returned once during the finish was overridden by a success). Swept over
/// every callback of the unstopped run, for a callback that returns `false`
/// once and for one that keeps returning it: the run reports
/// `User_Requested_Stop`, the stopped solve is the last one started, and no
/// callback is made after the stop.
#[test]
fn a_stop_anywhere_in_the_ladder_ends_it() {
    let solve = |stop_at: usize, once: bool| {
        let calls = Rc::new(RefCell::new(0));
        let model = Stopping {
            inner: qpec_small([0.0, 0.5, 0.5], Rc::new(RefCell::new(Vec::new()))),
            calls: Rc::clone(&calls),
            stop_at,
            once,
            nap: None,
            starts: Rc::default(),
        };
        let mut app = app();
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |_| {}).unwrap();
        let n = *calls.borrow();
        (out, n)
    };
    let (free, total) = solve(usize::MAX, false);
    assert_ne!(free.status, ApplicationReturnStatus::UserRequestedStop);
    assert!(
        free.solves.len() > 3 && total > 20,
        "{total} {:?}",
        free.solves
    );
    // Every call for a one-time stop; a persistent stop lands in the same
    // places, so every tenth call covers it.
    for (once, stride) in [(true, 1), (false, 10)] {
        for stop_at in (1..=total).step_by(stride) {
            let (out, n) = solve(stop_at, once);
            let ctx = format!("stop at call {stop_at} (once = {once}): {:?}", out.solves);
            assert_eq!(
                out.status,
                ApplicationReturnStatus::UserRequestedStop,
                "{ctx}"
            );
            assert_eq!(n, stop_at, "callbacks after the stop; {ctx}");
            assert_eq!(
                out.solves.last().map(|s| s.status),
                Some(ApplicationReturnStatus::UserRequestedStop),
                "a solve started after the stop; {ctx}"
            );
        }
    }
}

/// An infeasible complementarity model: `x >= 1`, `y >= 1` and
/// `x + y <= 1.5` cannot hold together whatever the pair does. Every stage
/// runs and fails, so every option any stage writes is written.
///
/// ```text
/// min x^2 + y^2   s.t.  x + y <= 1.5,   0 <= x - 1 ⟂ y - 1 >= 0
/// ```
fn infeasible_pair(finalized: Rc<RefCell<Vec<Vec<Number>>>>) -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    Dense {
        n: 2,
        m: 2,
        x_l: vec![1.0, 0.0],
        x_u: vec![INF, INF],
        g_l: vec![-INF, 1.0],
        g_u: vec![1.5, INF],
        x0: vec![1.5, 1.5],
        f: Box::new(|x| x[0] * x[0] + x[1] * x[1]),
        grad: Box::new(|x| vec![2.0 * x[0], 2.0 * x[1]]),
        g: Box::new(|x| vec![x[0] + x[1], x[1]]),
        jac: Box::new(|_| vec![vec![1.0, 1.0], vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero(), zero()]
        }),
        finalized,
    }
}

/// The ℓ₁ penalty stage solves the model unlifted (gh#1136 review). The
/// penalty makes equality rows elastic and keeps inequalities hard, so run on
/// the lifted model it would soften each lifted row `g - s_H w = c` (the
/// paired row, an inequality kept hard when unlifted): a different
/// subproblem, which took MacMPEC pack-comp2p-32 from 310 penalty
/// iterations to max_iter. It starts from the model's own start, so lifted
/// or not, the penalty solve must be the same solve, to the bit.
#[test]
fn the_penalty_stage_runs_unlifted() {
    let penalty = |lift: &str| {
        let mut app = app();
        app.options_mut()
            .read_from_str(&format!("complementarity_lift {lift}\n"), true)
            .unwrap();
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(infeasible_pair(Rc::new(
            RefCell::new(Vec::new()),
        ))));
        let out = solve_mpcc(
            &mut app,
            tnlp,
            vec![ComplementarityPair { row: 1, var: 0 }],
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out.lifted, usize::from(lift == "yes"));
        let p: Vec<_> = out
            .solves
            .iter()
            .filter(|s| s.stage == MpccStage::Penalty)
            .map(|s| (s.status, s.iterations, s.max_abs_product.to_bits()))
            .collect();
        assert_eq!(p.len(), 1, "{:?}", out.solves);
        p[0]
    };
    assert_eq!(penalty("yes"), penalty("no"));
}

/// The ℓ₁ penalty stage calls the caller's intermediate callback and honours
/// a stop from it (gh#1279). `L1PenaltyBarrierTnlp` forwarded no callback
/// hook, so once the ladder reached the penalty no callback fired at all: a
/// caller's deadline went unseen for minutes on a 54k-variable model.
/// [`a_stop_anywhere_in_the_ladder_ends_it`] could not see it, because its
/// model is answered before the penalty runs; this one is infeasible, so
/// every stage runs. Swept over every callback of the unstopped run, as
/// there, with the last one asserted to land in the penalty.
#[test]
fn the_penalty_stage_calls_the_callers_callback_and_honours_a_stop() {
    let pairs = || vec![ComplementarityPair { row: 1, var: 0 }];
    let solve = |stop_at: usize| {
        let calls = Rc::new(RefCell::new(0));
        let model = Stopping {
            inner: infeasible_pair(Rc::new(RefCell::new(Vec::new()))),
            calls: Rc::clone(&calls),
            stop_at,
            once: true,
            nap: None,
            starts: Rc::default(),
        };
        let mut app = app();
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let out = solve_mpcc(&mut app, tnlp, pairs(), &mut |_| {}).unwrap();
        let n = *calls.borrow();
        (out, n)
    };
    let (free, total) = solve(usize::MAX);
    let penalty: Vec<_> = free
        .solves
        .iter()
        .filter(|s| s.stage == MpccStage::Penalty)
        .collect();
    assert_eq!(penalty.len(), 1, "{:?}", free.solves);
    assert!(penalty[0].iterations > 0, "{:?}", free.solves);
    // Every iteration of every solve fires at least once (iteration 0
    // included), the penalty's among them.
    let iterations: usize = free.solves.iter().map(|s| s.iterations).sum();
    assert!(
        total > iterations,
        "{total} callbacks for {iterations} iterations: {:?}",
        free.solves
    );
    for stop_at in 1..=total {
        let (out, n) = solve(stop_at);
        let ctx = format!("stop at call {stop_at} of {total}: {:?}", out.solves);
        assert_eq!(
            out.status,
            ApplicationReturnStatus::UserRequestedStop,
            "{ctx}"
        );
        assert_eq!(n, stop_at, "callbacks after the stop; {ctx}");
        let last = out.solves.last().unwrap();
        assert_eq!(
            last.status,
            ApplicationReturnStatus::UserRequestedStop,
            "{ctx}"
        );
        if stop_at == total {
            assert_eq!(last.stage, MpccStage::Penalty, "{ctx}");
        }
    }
}

/// `max_wall_time` / `max_cpu_time` bound the whole run, not each lowered
/// solve (gh#1279, the gh#1176 rule the second-opinion ladder follows). The
/// driver never held the application's run clock, so every lowered solve
/// restarted it and was given the caller's whole limit afresh.
///
/// On `infeasible_pair` with each objective evaluation slowed to 5 ms, every
/// stage runs and no one solve takes 55% of the run, so a limit of 60% of the
/// unlimited run's time is one no solve reaches on a fresh clock: without the
/// hold the run finishes, unlimited. With it, the run ends at the limit with
/// the time-limit status and starts no solve after the one that ran out.
/// Timed against the unlimited run on the same machine, not in fixed seconds,
/// so a slow or instrumented build (`make coverage`) moves both together
/// (review of #1280). Both arms the driver runs: the interior point, and the
/// active-set SQP (`algorithm = active-set-sqp`).
#[test]
fn the_wall_time_limit_covers_the_whole_run() {
    let pairs = || vec![ComplementarityPair { row: 1, var: 0 }];
    let solve = |algorithm: &str, limit: Option<Number>| {
        let mut model = infeasible_pair(Rc::new(RefCell::new(Vec::new())));
        model.f = Box::new(|x| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            x[0] * x[0] + x[1] * x[1]
        });
        let mut app = app();
        app.options_mut()
            .read_from_str(&format!("algorithm {algorithm}\n"), true)
            .unwrap();
        if let Some(t) = limit {
            app.options_mut()
                .set_numeric_value("max_wall_time", t, true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let t0 = std::time::Instant::now();
        let out = solve_mpcc(&mut app, tnlp, pairs(), &mut |_| {}).unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let still_set = app
            .options()
            .get_numeric_value("max_wall_time", "")
            .unwrap();
        (out, secs, still_set)
    };
    for algorithm in ["interior-point", "active-set-sqp"] {
        // The baseline is the fastest of three unlimited runs. A scheduler
        // stall only adds time, and one stall in a single baseline run breaks
        // the test either way. On the active-set SQP arm (five ~25 ms solves)
        // CI showed both: a stall that made one solve 280 ms of a 382 ms run,
        // failing the 55% precondition below; and one that made the first
        // solve 97 ms, so 60% of the inflated 0.203 s baseline exceeded a
        // stall-free run (0.122 s against ~0.12 s), and the limited run
        // finished without reaching it. The precondition and the limit both
        // come from the fastest run, so a single stall cannot decide the test.
        let (free, free_secs) = (0..3)
            .map(|_| {
                let (free, free_secs, _) = solve(algorithm, None);
                (free, free_secs)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        {
            let ctx = format!("{algorithm}: unlimited {free_secs:.3} s, {:?}", free.solves);
            assert!(free.solves.len() > 3, "{ctx}");
            let longest = free.solves.iter().map(|s| s.seconds).fold(0.0, Number::max);
            assert!(
                longest < 0.55 * free_secs,
                "no solve may reach the limit alone; {ctx}"
            );
        }
        let ctx = format!("{algorithm}: unlimited {free_secs:.3} s, {:?}", free.solves);
        let limit = 0.6 * free_secs;
        let (out, secs, still_set) = solve(algorithm, Some(limit));
        let ctx = format!(
            "{ctx}\nlimited to {limit:.3} s: {secs:.3} s, {:?}",
            out.solves
        );
        assert_eq!(
            out.status,
            ApplicationReturnStatus::MaximumWallTimeExceeded,
            "{ctx}"
        );
        assert_eq!(
            out.solves.last().map(|s| s.status),
            Some(ApplicationReturnStatus::MaximumWallTimeExceeded),
            "a solve started after the limit was spent; {ctx}"
        );
        assert!(secs < 0.9 * free_secs, "{ctx}");
        // The caller's option is the caller's again.
        assert_eq!(still_set, (limit, true), "{ctx}");
    }
}

/// The other arm of the time limit: a stage that runs out of time after an
/// earlier one answered does not take the answer back (gh#1279). On
/// `two_branch` the continuation answers and the exact stage runs to compare;
/// a callback that sleeps past `max_wall_time` a few iterations into the
/// exact stage spends the limit there. The continuation's answer is
/// reported, certified S, and no solve starts after the one that ran out.
#[test]
fn an_answer_in_hand_survives_a_later_stage_running_out_of_time() {
    let solve = |nap: Option<(usize, u64)>, limit: Option<Number>| {
        let starts = Rc::new(RefCell::new(Vec::new()));
        let model = Stopping {
            inner: two_branch([0.9, 0.01]),
            calls: Rc::new(RefCell::new(0)),
            stop_at: usize::MAX,
            once: false,
            nap,
            starts: Rc::clone(&starts),
        };
        let mut app = app();
        if let Some(t) = limit {
            app.options_mut()
                .set_numeric_value("max_wall_time", t, true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let out = solve_mpcc(
            &mut app,
            tnlp,
            vec![ComplementarityPair { row: 0, var: 0 }],
            &mut |_| {},
        )
        .unwrap();
        let starts = starts.borrow().clone();
        (out, starts)
    };
    let (free, starts) = solve(None, None);
    assert_eq!(
        free.accepted_by,
        Some(MpccStage::Continuation),
        "{:?}",
        free.solves
    );
    // One pass per solve record on this model, so the first exact record's
    // iteration 0 is that solve's first callback.
    assert_eq!(
        starts.len(),
        free.solves.len(),
        "{starts:?} {:?}",
        free.solves
    );
    let first_exact = free
        .solves
        .iter()
        .position(|s| s.stage == MpccStage::Exact)
        .unwrap_or_else(|| panic!("no exact stage: {:?}", free.solves));
    let (out, _) = solve(Some((starts[first_exact] + 2, 400)), Some(0.3));
    let last = out.solves.last().unwrap();
    assert_eq!(last.stage, MpccStage::Exact, "{:?}", out.solves);
    assert_eq!(
        last.status,
        ApplicationReturnStatus::MaximumWallTimeExceeded,
        "{:?}",
        out.solves
    );
    assert_eq!(
        out.accepted_by,
        Some(MpccStage::Continuation),
        "{:?}",
        out.solves
    );
    assert_eq!(out.status, free.status, "{:?}", out.solves);
    assert_eq!(out.x, free.x);
    assert_eq!(out.certificate.unwrap().class, StationarityClass::S);
}

/// A panic inside a lowered solve leaves the application as the caller set
/// it (review of #1280): each lowered solve is charged what is left of the
/// run as its own `max_wall_time` / `max_cpu_time`, and a restore made only
/// after `optimize_tnlp` returned never ran when the solve panicked. The CLI's
/// FFI guard and the Python frontend keep the application after catching a
/// panic, so every later solve on it ran under the shrunken limit. The model
/// panics on its 20th objective evaluation, inside the first lowered solve.
#[test]
fn a_panicking_solve_leaves_the_callers_time_limits_and_clock() {
    let mut model = infeasible_pair(Rc::new(RefCell::new(Vec::new())));
    let evals = std::cell::Cell::new(0usize);
    model.f = Box::new(move |x| {
        evals.set(evals.get() + 1);
        assert!(evals.get() < 20, "deliberate panic for the test");
        x[0] * x[0] + x[1] * x[1]
    });
    let mut app = app();
    app.options_mut()
        .set_numeric_value("max_wall_time", 1000.0, true, false)
        .unwrap();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let pairs = vec![ComplementarityPair { row: 1, var: 0 }];
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        solve_mpcc(&mut app, tnlp, pairs, &mut |_| {})
    }));
    assert!(
        caught.is_err(),
        "the model's panic did not reach the caller"
    );
    assert_eq!(
        app.options()
            .get_numeric_value("max_wall_time", "")
            .unwrap(),
        (1000.0, true)
    );
    // Not set by the caller, so unset again, not left at the run's remainder.
    assert_eq!(
        app.options()
            .get_numeric_value("max_cpu_time", "")
            .unwrap()
            .1,
        false
    );
    assert!(!app.run_clock_held());
}

/// No stage can succeed: the driver reports the exact-product stage's
/// verdict — what a plain solve of the lowered model says — forwards that
/// one point to the model, and has run every stage.
#[test]
fn when_no_stage_succeeds_the_exact_verdict_is_reported() {
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(infeasible_pair(Rc::clone(&finalized))));
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 1, var: 0 }],
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(out.accepted_by, None, "{:?}", out.solves);
    let exact = out.solves.iter().find(|s| s.stage == MpccStage::Exact);
    assert_eq!(
        Some(out.status),
        exact.map(|s| s.status),
        "{:?}",
        out.solves
    );
    assert!(
        out.solves
            .iter()
            .any(|s| s.stage == MpccStage::Continuation)
    );
    assert!(out.solves.iter().any(|s| s.stage == MpccStage::Penalty));
    assert_eq!(finalized.borrow().len(), 1);
}

/// Gate 0's `infeasible_pair`: two equalities force `(1/2, 1/2)`, where the
/// product is 1/4, so the MPCC has no feasible point; and the model is
/// square, so the exact product's equality row is refused before iteration
/// 0. Declared, this once reported a relaxed solve's `Solve_Succeeded`
/// (continuation first, nothing answering) and, before that, forwarded the
/// refused stage's empty point. The exact stage's relaxation `G·H <= 1e-6`
/// is infeasible too (the product is pinned at 1/4). Its cold solve is
/// refused as `G·H = 0` (the square model) and retried as `G·H <= 0`, which
/// reaches the same verdict with a point of its own; that verdict —
/// infeasible — is what is reported.
///
/// ```text
/// min x^2 + y^2   s.t.  x + y = 1,  x - y = 0,   0 <= x ⟂ y >= 0
/// ```
#[test]
fn a_square_infeasible_model_reports_the_exact_verdict_with_a_point() {
    let zero = || vec![vec![0.0; 2]; 2];
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let model = Dense {
        n: 2,
        m: 3,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![1.0, 0.0, 0.0],
        g_u: vec![1.0, 0.0, INF],
        x0: vec![0.0, 0.0],
        f: Box::new(|x| x[0] * x[0] + x[1] * x[1]),
        grad: Box::new(|x| vec![2.0 * x[0], 2.0 * x[1]]),
        g: Box::new(|x| vec![x[0] + x[1], x[0] - x[1], x[1]]),
        jac: Box::new(|_| vec![vec![1.0, 1.0], vec![1.0, -1.0], vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero(), zero(), zero()]
        }),
        finalized: Rc::clone(&finalized),
    };
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 2, var: 0 }],
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(out.accepted_by, None, "{:?}", out.solves);
    let exact: Vec<_> = out
        .solves
        .iter()
        .filter(|s| s.stage == MpccStage::Exact)
        .collect();
    assert_eq!(exact.len(), 3, "{:?}", out.solves);
    assert_eq!(exact[0].tau, Some(EXACT_STAGE_TAU), "{:?}", out.solves);
    assert_eq!(
        exact[1].status,
        ApplicationReturnStatus::NotEnoughDegreesOfFreedom,
        "the cold G·H = 0 is refused: {:?}",
        out.solves
    );
    assert_eq!(exact[2].tau, None, "the G·H <= 0 retry: {:?}", out.solves);
    assert_eq!(
        exact[0].status,
        ApplicationReturnStatus::InfeasibleProblemDetected,
        "{:?}",
        out.solves
    );
    assert_eq!(out.status, exact[0].status);
    // The continuation's finish is refused before iteration 0 (the square
    // model's equality row) and has no point of its own: it must not report
    // the schedule's last point (PR review: `finalize_solution` never runs for
    // a solve refused before iteration 0, so an uncleared capture carried the
    // previous solve's x and products).
    let refused = out
        .solves
        .iter()
        .find(|s| s.status == ApplicationReturnStatus::NotEnoughDegreesOfFreedom)
        .expect("the finish's equality row is refused");
    assert!(
        refused.max_abs_product.is_infinite(),
        "the refused solve reports a point: {:?}",
        out.solves
    );
    assert!(
        !matches!(
            out.status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        ),
        "{:?}",
        out.status
    );
    assert_eq!(out.x.len(), 2);
    assert_eq!(finalized.borrow().len(), 1);
    assert_eq!(finalized.borrow()[0].len(), 2);
}

/// Every option a stage writes reads afterwards exactly as before, set-ness
/// included. On the infeasible model every stage runs, so the warm-start
/// options and `l1_exact_penalty_barrier` are all written during the solve;
/// none of it may leak into the caller's next solve.
#[test]
fn options_are_restored_to_set_ness() {
    let mut app = app();
    // One option the caller set, the rest left unset.
    app.options_mut()
        .set_numeric_value("mu_init", 0.05, true, false)
        .unwrap();
    let show = |app: &IpoptApplication| -> Vec<String> {
        TOUCHED_OPTIONS
            .iter()
            .map(|k| {
                let set = app.options().names().any(|n| n == *k);
                let v = app
                    .options()
                    .get_string_value(k, "")
                    .map(|(v, _)| v)
                    .unwrap_or_default();
                format!("{k} set={set} {v}")
            })
            .collect()
    };
    let before = show(&app);
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(infeasible_pair(Rc::new(
        RefCell::new(Vec::new()),
    ))));
    let out = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 1, var: 0 }],
        &mut |_| {},
    )
    .unwrap();
    assert!(
        out.solves.iter().any(|s| s.stage == MpccStage::Penalty),
        "{:?}",
        out.solves
    );
    assert_eq!(before, show(&app));
}

#[test]
fn a_pair_it_cannot_lower_is_refused_with_the_reason() {
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(mixed(false)));
    // y has no finite bound and row 0 is free: neither one-sided nor mixed.
    let e = solve_mpcc(
        &mut app,
        tnlp,
        vec![ComplementarityPair { row: 0, var: 1 }],
        &mut |_| {},
    )
    .err()
    .unwrap();
    assert!(e.contains("one-sided") && e.contains("mixed"), "{e}");
}

/// The equality-split model, where the two formulations reach different
/// S-stationary points (PR review, round 2):
///
/// ```text
/// min x^2 + 2 y^2   s.t.  x + y = 1,   0 <= x ⟂ y >= 0
/// ```
///
/// The branches are `(1, 0)` with `f = 1` and `(0, 1)` with `f = 2`; from
/// `(0.5, 0.5)` both formulations reach the first.
fn equality_split() -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    Dense {
        n: 2,
        m: 2,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![1.0, 0.0],
        g_u: vec![1.0, INF],
        x0: vec![0.5, 0.5],
        f: Box::new(|x| x[0] * x[0] + 2.0 * x[1] * x[1]),
        grad: Box::new(|x| vec![2.0 * x[0], 4.0 * x[1]]),
        g: Box::new(|x| vec![x[0] + x[1], x[1]]),
        jac: Box::new(|_| vec![vec![1.0, 1.0], vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 4.0;
            vec![f, zero(), zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

fn solve_with_strategy(
    model: Dense,
    strategy: Option<&str>,
    pair: ComplementarityPair,
) -> MpccOutcome {
    let mut app = app();
    if let Some(s) = strategy {
        app.options_mut()
            .read_from_str(&format!("complementarity_strategy {s}\n"), true)
            .unwrap();
    }
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    solve_mpcc(&mut app, tnlp, vec![pair], &mut |_| {}).unwrap()
}

fn stages(out: &MpccOutcome) -> Vec<MpccStage> {
    let mut s: Vec<MpccStage> = out.solves.iter().map(|r| r.stage).collect();
    s.dedup();
    s
}

/// `complementarity_strategy` (PR review, round 4): `both` (the default)
/// runs the two formulations and keeps the better answer; `exact` and
/// `continuation` run only theirs, so a user who knows which works pays for
/// one.
#[test]
fn complementarity_strategy_picks_the_formulations_that_run() {
    let pair = ComplementarityPair { row: 1, var: 0 };
    let f = |out: &MpccOutcome| out.x[0] * out.x[0] + 2.0 * out.x[1] * out.x[1];

    let both = solve_with_strategy(equality_split(), None, pair);
    assert_eq!(stages(&both), [MpccStage::Continuation, MpccStage::Exact]);
    assert!((f(&both) - 1.0).abs() < 1e-6, "{:?}", both.x);

    let exact = solve_with_strategy(equality_split(), Some("exact"), pair);
    assert_eq!(stages(&exact), [MpccStage::Exact], "{:?}", exact.solves);
    assert!((f(&exact) - 1.0).abs() < 1e-6, "{:?}", exact.x);
    assert_eq!(exact.accepted_by, Some(MpccStage::Exact));

    let cont = solve_with_strategy(equality_split(), Some("continuation"), pair);
    assert_eq!(
        stages(&cont),
        [MpccStage::Continuation],
        "{:?}",
        cont.solves
    );
    assert!((f(&cont) - 1.0).abs() < 1e-6, "{:?}", cont.x);
    assert_eq!(cont.accepted_by, Some(MpccStage::Continuation));

    // The ladder's iterations are the single route's, not both.
    let iters = |o: &MpccOutcome| o.total_iterations;
    assert!(iters(&exact) < iters(&both) && iters(&cont) < iters(&both));
}

/// With `continuation` alone and nothing answering, the verdict is never a
/// relaxed solve's: on `infeasible_pair` the first relaxation is already
/// infeasible, so no finish runs, the penalty runs as the last resort, and
/// the infeasibility verdict is reported. The exact stage never runs.
#[test]
fn continuation_alone_still_reports_an_infeasible_verdict() {
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let out = solve_with_strategy(
        infeasible_pair(Rc::clone(&finalized)),
        Some("continuation"),
        ComplementarityPair { row: 1, var: 0 },
    );
    assert_eq!(out.accepted_by, None, "{:?}", out.solves);
    assert!(out.solves.iter().all(|s| s.stage != MpccStage::Exact));
    assert!(out.solves.iter().any(|s| s.stage == MpccStage::Penalty));
    assert_eq!(
        out.status,
        ApplicationReturnStatus::InfeasibleProblemDetected,
        "{:?}",
        out.solves
    );
    assert_eq!(finalized.borrow().len(), 1);
}

/// A model whose relaxations are feasible but whose MPCC is not:
///
/// ```text
/// min x^2 + y^2   s.t.  x + y = 1,  x >= 0.3,  y >= 0.3,   0 <= x ⟂ y >= 0
/// ```
///
/// `x·y >= 0.21` on the feasible segment, so `τ = 1` solves and `τ = 0.1` is
/// already infeasible, the schedule stops there, and the exact finish from
/// the `τ = 1` point is infeasible too; the relaxed point's products are far
/// outside tolerance, so nothing answers.
fn relaxation_only_feasible() -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    Dense {
        n: 2,
        m: 4,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![1.0, 0.0, 0.3, 0.3],
        g_u: vec![1.0, INF, INF, INF],
        x0: vec![0.5, 0.5],
        f: Box::new(|x| x[0] * x[0] + x[1] * x[1]),
        grad: Box::new(|x| vec![2.0 * x[0], 2.0 * x[1]]),
        g: Box::new(|x| vec![x[0] + x[1], x[1], x[0], x[1]]),
        jac: Box::new(|_| {
            vec![
                vec![1.0, 1.0],
                vec![0.0, 1.0],
                vec![1.0, 0.0],
                vec![0.0, 1.0],
            ]
        }),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero(), zero(), zero(), zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// With `continuation` alone, the exact stage is not there to supply the
/// verdict, so the continuation's own exact finish does: on a model whose
/// relaxations solve and whose MPCC is infeasible, the reported status is the
/// finish's, never the `τ = 1` relaxation's `Solve_Succeeded`.
#[test]
fn continuation_alone_reports_its_exact_finish_as_the_verdict() {
    let out = solve_with_strategy(
        relaxation_only_feasible(),
        Some("continuation"),
        ComplementarityPair { row: 1, var: 0 },
    );
    assert_eq!(out.accepted_by, None, "{:?}", out.solves);
    assert!(
        out.solves
            .iter()
            .any(|s| s.tau.is_some() && s.status == ApplicationReturnStatus::SolveSucceeded),
        "no relaxation solved: {:?}",
        out.solves
    );
    let finish = out
        .solves
        .iter()
        .rfind(|s| s.stage == MpccStage::Continuation && s.tau.is_none())
        .expect("the finish ran");
    assert_ne!(finish.status, ApplicationReturnStatus::SolveSucceeded);
    assert_eq!(out.status, finish.status, "{:?}", out.solves);
}

/// A mixed pair, `0 <= x <= 1 ⟂ g = y - x` with `y` and the row free, whose
/// optimum is at the bound named: `min (x - 0.5)² + (y - 2)²` at `(0, 2)`,
/// `g = 2 >= 0` (f = 0.25); `min (x - 2)² + y²` at `(1, 0)`, `g = -1 <= 0`
/// (f = 1). The interior branch `y = x` is worse on both.
fn mixed(at_upper: bool) -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    let (cx, cy) = if at_upper { (2.0, 0.0) } else { (0.5, 2.0) };
    Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, -INF],
        x_u: vec![1.0, INF],
        g_l: vec![-INF],
        g_u: vec![INF],
        x0: vec![0.5, 0.5],
        f: Box::new(move |x| (x[0] - cx).powi(2) + (x[1] - cy).powi(2)),
        grad: Box::new(move |x| vec![2.0 * (x[0] - cx), 2.0 * (x[1] - cy)]),
        g: Box::new(|x| vec![x[1] - x[0]]),
        jac: Box::new(|_| vec![vec![-1.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// A mixed (two-sided) pair is lowered and solved, not refused. Every
/// strategy returns a strongly stationary point that satisfies the pair (in
/// the box; `g >= 0` at 0, `g <= 0` at 1, `g = 0` between); the default runs
/// both formulations and reaches the optimum at whichever bound it lies. A
/// single formulation can stop at a local minimum: from `(0.5, 0.5)` on the
/// lower-bound model the exact product reaches `(1, 1)`, `f = 1.25` — the
/// interior branch `y = x` pressed against `x <= 1`, a genuine local minimum.
#[test]
fn a_mixed_pair_is_solved_at_either_bound() {
    for (at_upper, want, f_want) in [(false, [0.0, 2.0], 0.25), (true, [1.0, 0.0], 1.0)] {
        let (cx, cy) = if at_upper { (2.0, 0.0) } else { (0.5, 2.0) };
        for strategy in [None, Some("exact"), Some("continuation")] {
            let model = mixed(at_upper);
            let fin = Rc::clone(&model.finalized);
            let out = solve_with_strategy(model, strategy, ComplementarityPair { row: 0, var: 0 });
            let ctx = format!(
                "upper={at_upper} {strategy:?}: x = {:?}, {:?}",
                out.x, out.solves
            );
            assert!(out.accepted_by.is_some(), "{ctx}");
            assert_eq!(
                out.certificate.as_ref().map(|c| c.class),
                Some(StationarityClass::S),
                "{ctx}"
            );
            assert_eq!(fin.borrow().len(), 1, "one forwarded answer; {ctx}");
            // The mixed conditions, to the solve's accuracy.
            let (x, g) = (out.x[0], out.x[1] - out.x[0]);
            assert!((-1e-8..=1.0 + 1e-8).contains(&x), "{ctx}");
            let resid = (x.min(g.max(0.0))).max((1.0 - x).min((-g).max(0.0)));
            assert!(resid < 1e-6, "mixed residual {resid}; {ctx}");
            if strategy.is_none() {
                for (a, b) in out.x.iter().zip(want) {
                    assert!((a - b).abs() < 1e-6, "want {want:?}; {ctx}");
                }
                let f = (out.x[0] - cx).powi(2) + (out.x[1] - cy).powi(2);
                assert!((f - f_want).abs() < 1e-6, "f = {f}; {ctx}");
            }
        }
    }
}

/// The branch escape's pieces, as the driver chains them, from a point no
/// formulation stops at on its own: the corner `(0, 0)` of
/// `min (x - 1)² + (y - 1)²`, `0 <= x ⟂ y >= 0` (row `y >= 0`). The check
/// finds a descending branch; the branch NLP -- the lowered model with the
/// held side pinned and the product rows free, warm-started at the corner --
/// reaches that branch's optimum, `(0, 1)` or `(1, 0)` with `f = 1`, below
/// the corner's `f = 2` and certified S.
#[test]
fn a_branch_nlp_leaves_a_corner_that_is_not_b_stationary() {
    use pounce_algorithm::mpcc::{
        BVerdict, CertificateInput, branch_bounds, certify, check_b_stationarity,
    };
    use pounce_nlp::mpcc::{Lowering, MpccTnlp, StartOverride};

    let zero = || vec![vec![0.0; 2]; 2];
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let corner = || Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![0.0],
        g_u: vec![INF],
        x0: vec![0.5, 0.5],
        f: Box::new(|x| (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2)),
        grad: Box::new(|x| vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] - 1.0)]),
        g: Box::new(|x| vec![x[1]]),
        jac: Box::new(|_| vec![vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero()]
        }),
        finalized: Rc::clone(&finalized),
    };
    let pairs = vec![ComplementarityPair { row: 0, var: 0 }];
    let jac = [(0usize, 1usize, 1.0)];
    let (xl, xu, gl, gu) = ([0.0, -INF], [INF, INF], [0.0], [INF]);
    let inp =
        |x: &'static [f64; 2], gf: &'static [f64; 2], g: &'static [f64; 1]| CertificateInput {
            x,
            grad_f: gf,
            g,
            jac: &jac,
            x_l: &xl,
            x_u: &xu,
            g_l: &gl,
            g_u: &gu,
            pairs: &pairs,
            solver_tol: 1e-8,
            feas_tol: 1e-4,
        };
    let at_corner = inp(&[0.0, 0.0], &[-2.0, -2.0], &[0.0]);
    let BVerdict::NotB { held, .. } = check_b_stationarity(&at_corner).verdict else {
        panic!("the corner should not be B-stationary")
    };
    let bounds = branch_bounds(&at_corner, &held);

    let inner: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(corner()));
    let w = Rc::new(RefCell::new(
        MpccTnlp::new(Rc::clone(&inner), pairs.clone(), Lowering::Ineq).unwrap(),
    ));
    w.borrow_mut().set_defer_inner_finalize(true);
    w.borrow_mut().set_branch(Some(bounds));
    w.borrow_mut().set_start_override(Some(StartOverride {
        x: vec![0.0, 0.0],
        ..Default::default()
    }));
    let mut app = app();
    let lowered: Rc<RefCell<dyn TNLP>> = w.clone();
    let status = app.optimize_tnlp(lowered);
    assert!(
        matches!(
            status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        ),
        "{status:?}"
    );
    let x = w.borrow().last_x().to_vec();
    let f = (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
    assert!((f - 1.0).abs() < 1e-6, "x = {x:?}, f = {f}");
    assert!(
        x[0].abs() < 1e-6 || x[1].abs() < 1e-6,
        "complementary: {x:?}"
    );
    let (gf, g) = ([2.0 * (x[0] - 1.0), 2.0 * (x[1] - 1.0)], [x[1]]);
    let cert = certify(&CertificateInput {
        x: &x,
        grad_f: &gf,
        g: &g,
        ..inp(&[0.0, 0.0], &[0.0, 0.0], &[0.0])
    });
    assert_eq!(cert.class, StationarityClass::S, "{cert:?}");
    // The inner model saw no finalize: the branch solve is deferred like
    // every lowered solve, so only the driver forwards an answer.
    assert!(finalized.borrow().is_empty());
}

/// The exact stage's and the finish's iteration budgets never raise the
/// caller's own `max_iter`, and the option reads afterwards as the caller
/// left it -- set, at their value -- even though a budgeted stage wrote it.
/// qpec_small's continuation answers, so both budgets are written here.
#[test]
fn iteration_budgets_respect_and_restore_the_callers_max_iter() {
    for caller in [None, Some(7)] {
        let mut app = app();
        if let Some(it) = caller {
            app.options_mut()
                .set_integer_value("max_iter", it, true, false)
                .unwrap();
            // `max_iter` bounds one attempt. Under 7 the continuation does
            // not answer, so the exact stage runs on the caller's own cap,
            // where a `mu_strategy_fallback` re-solve is a second attempt
            // exactly as in a standalone solve. Off, the per-solve count is
            // the attempt's. (It used to hold with the fallback on only
            // because the first fallback in a run switched it off for the
            // rest.)
            app.options_mut()
                .set_string_value("mu_strategy_fallback", "no", true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(qpec_small(
            [0.0, 0.5, 0.5],
            Rc::new(RefCell::new(Vec::new())),
        )));
        let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |_| {}).unwrap();
        if let Some(it) = caller {
            // The budgeted solves: the exact stage and the continuation's
            // finish. (A relaxation's spent count can exceed `max_iter`: it
            // includes the solver's own re-solves, which no budget governs.)
            let budgeted = out.solves.iter().filter(|s| {
                s.stage == MpccStage::Exact
                    || (s.stage == MpccStage::Continuation && s.tau.is_none())
            });
            for s in budgeted {
                assert!(
                    s.iterations <= it as usize,
                    "a solve ran past the caller's max_iter {it}: {:?}",
                    out.solves
                );
            }
        } else {
            assert!(out.accepted_by.is_some(), "{:?}", out.solves);
            assert!(
                out.solves.iter().any(|s| s.stage == MpccStage::Exact),
                "the exact stage did not run: {:?}",
                out.solves
            );
        }
        let set = app.options().names().any(|n| n == "max_iter");
        let v = app
            .options()
            .get_integer_value("max_iter", "")
            .map(|(v, _)| v)
            .unwrap();
        assert_eq!(set, caller.is_some(), "max_iter set-ness leaked");
        assert_eq!(v, caller.unwrap_or(3000), "max_iter value leaked");
    }
}

/// The exact stage's relaxed path by what its relaxed solve returns --
/// converged (tighten to the continuation's last `τ`, then the exact finish),
/// infeasible (that verdict is the model's: the square infeasible model
/// above), or failed some other way (here out of iterations, when it
/// contributes no candidate) -- and, whichever it is, the cold exact product
/// after it.
#[test]
fn the_exact_stage_runs_its_relaxed_path_and_the_cold_exact_product() {
    let run = |max_iter: Option<i32>| {
        let mut app = app();
        app.options_mut()
            .set_string_value("complementarity_strategy", "exact", true, false)
            .unwrap();
        if let Some(it) = max_iter {
            app.options_mut()
                .set_integer_value("max_iter", it, true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(qpec_small(
            [0.0, 0.5, 0.5],
            Rc::new(RefCell::new(Vec::new())),
        )));
        solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |_| {}).unwrap()
    };
    let taus = |out: &MpccOutcome| -> Vec<Option<f64>> {
        out.solves
            .iter()
            .filter(|s| s.stage == MpccStage::Exact)
            .map(|s| s.tau)
            .collect()
    };
    // Converged: relaxed, tightened, finished; then the cold solve. The
    // answer is S.
    let ok = run(None);
    assert_eq!(
        taus(&ok),
        [Some(EXACT_STAGE_TAU), Some(1e-8), None, None],
        "{:?}",
        ok.solves
    );
    assert_eq!(ok.accepted_by, Some(MpccStage::Exact), "{:?}", ok.solves);
    // Out of iterations: the relaxation fails without a verdict, and the
    // cold solve still runs.
    let failed = run(Some(2));
    let exact: Vec<_> = failed
        .solves
        .iter()
        .filter(|s| s.stage == MpccStage::Exact)
        .collect();
    assert_eq!(exact[0].tau, Some(EXACT_STAGE_TAU), "{:?}", failed.solves);
    assert_eq!(
        exact[0].status,
        ApplicationReturnStatus::MaximumIterationsExceeded,
        "{:?}",
        failed.solves
    );
    // The cold `G·H = 0` fails too, so `G·H <= 0` follows it (gh#776): it
    // used to run only when the equality was refused.
    assert_eq!(exact.len(), 3, "{:?}", failed.solves);
    assert_eq!(exact[1].tau, None, "no cold solve: {:?}", failed.solves);
    assert_eq!(
        exact[2].tau, None,
        "no cold `<= 0` solve: {:?}",
        failed.solves
    );
}

/// The exact stage's cold `G·H = 0` solve runs only until two exact answers
/// are in hand ([`skips_cold_solve`] holds the relaxed-point branch). Three
/// branches:
///
/// * qpec_small: the continuation and the exact stage's relaxed path land on
///   the same answer ("agree"); no cold solve.
/// * the two-branch model, from `(0.9, 0.01)`: the relaxed path settles on
///   the near branch (1.0) and the continuation on the optimum (0.81). Both
///   finishes converge, so two exact answers are in hand: the better is kept
///   and there is still no cold solve (it used to run here, as a third
///   opinion that never changed a MacMPEC or `relu_nn` outcome).
/// * the same model under `complementarity_strategy=exact`: no continuation
///   answer, so the cold solve runs after the relaxed path. It lands on the
///   near branch too, `(0.9, 0)`: without the continuation, nothing reaches
///   the optimum from this start.
#[test]
fn the_cold_exact_product_runs_only_until_two_exact_answers_are_in_hand() {
    let exact_taus = |out: &MpccOutcome| -> Vec<Option<f64>> {
        out.solves
            .iter()
            .filter(|s| s.stage == MpccStage::Exact)
            .map(|s| s.tau)
            .collect()
    };
    // Agree: relaxed, 1e-8 step, finish -- and no cold solve.
    let mut app = app();
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(qpec_small(
        [0.0, 0.5, 0.5],
        Rc::new(RefCell::new(Vec::new())),
    )));
    let mut lines = Vec::new();
    let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |l| {
        lines.push(l.to_string())
    })
    .unwrap();
    assert_eq!(
        exact_taus(&out),
        [Some(EXACT_STAGE_TAU), Some(1e-8), None],
        "{:?} {lines:#?}",
        out.solves
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("skipping the cold exact product")),
        "{lines:#?}"
    );
    for (got, want) in out.x.iter().zip([1.0, 1.0, 0.0]) {
        assert!((got - want).abs() < 1e-4, "x = {:?}", out.x);
    }

    // Disagree: the continuation reaches the optimum (0.81) and the relaxed
    // path the near branch (1.0), both from converged finishes: no cold
    // solve, and the comparison keeps the continuation's optimum.
    let disagree = |strategy: Option<&str>| {
        let mut app = crate::app();
        if let Some(st) = strategy {
            app.options_mut()
                .set_string_value("complementarity_strategy", st, true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(two_branch([0.9, 0.01])));
        let mut lines = Vec::new();
        let out = solve_mpcc(
            &mut app,
            tnlp,
            vec![ComplementarityPair { row: 0, var: 0 }],
            &mut |l| lines.push(l.to_string()),
        )
        .unwrap();
        (out, lines)
    };
    let (out, lines) = disagree(None);
    assert_eq!(
        exact_taus(&out),
        [Some(EXACT_STAGE_TAU), Some(1e-8), None],
        "{:?} {lines:#?}",
        out.solves
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("both reached the exact product")
                && l.contains("skipping the cold exact product")),
        "{lines:#?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("exact product solved the model") && l.contains("1.000000e0")),
        "the relaxed path's answer is the near branch: {lines:#?}"
    );
    assert_eq!(
        out.reported,
        Reported::Answer(MpccStage::Continuation),
        "{lines:#?}"
    );
    assert!(
        out.x[0].abs() < 1e-5 && (out.x[1] - 1.0).abs() < 1e-5,
        "{:?} {lines:#?}",
        out.x
    );

    // No continuation (strategy `exact`): the relaxed path alone has
    // answered, so the cold exact product runs after its three solves.
    let (out, lines) = disagree(Some("exact"));
    assert_eq!(
        exact_taus(&out),
        [Some(EXACT_STAGE_TAU), Some(1e-8), None, None],
        "{:?} {lines:#?}",
        out.solves
    );
    assert!(
        !lines
            .iter()
            .any(|l| l.contains("skipping the cold exact product")),
        "{lines:#?}"
    );
    assert!(
        (out.x[0] - 0.9).abs() < 1e-5 && out.x[1].abs() < 1e-5,
        "{:?} {lines:#?}",
        out.x
    );
}

/// MacMPEC `scholtes4` with its objective multiplied by `c`:
///
/// ```text
/// min c·(z1 + z2 - z3)   s.t.  z3 - 4 z1 <= 0,  z3 - 4 z2 <= 0,
///                              0 <= z1 ⟂ z2 >= 0
/// ```
///
/// `f* = 0` at the origin, a biactive corner. Relaxed to `z1·z2 <= τ` the
/// optimum is `z1 = z2 = sqrt(τ)`, `z3 = 4·sqrt(τ)`, `f = -2c·sqrt(τ)`: below
/// `f*` by an amount that scales with `c`.
fn scholtes4(c: Number) -> Dense {
    let zero = || vec![vec![0.0; 3]; 3];
    Dense {
        n: 3,
        m: 3,
        x_l: vec![0.0, 0.0, -INF],
        x_u: vec![INF, INF, INF],
        g_l: vec![-INF, -INF, 0.0],
        g_u: vec![0.0, 0.0, INF],
        x0: vec![1.0, 1.0, 0.0],
        f: Box::new(move |x| c * (x[0] + x[1] - x[2])),
        grad: Box::new(move |_| vec![c, c, -c]),
        g: Box::new(|x| vec![x[2] - 4.0 * x[0], x[2] - 4.0 * x[1], x[1]]),
        jac: Box::new(|_| {
            vec![
                vec![-4.0, 0.0, 1.0],
                vec![0.0, -4.0, 1.0],
                vec![0.0, 1.0, 0.0],
            ]
        }),
        hess: Box::new(move |_| vec![zero(), zero(), zero(), zero()]),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// Two branches, two objectives:
///
/// ```text
/// min (x - 0.9)^2 + (y - 1)^2   s.t.  0 <= x ⟂ y >= 0
/// ```
///
/// `(0, 1)` at 0.81 is the optimum; `(0.9, 0)` at 1.0 is an S-stationary
/// local minimum.
fn two_branch(x0: [Number; 2]) -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![0.0],
        g_u: vec![INF],
        x0: x0.to_vec(),
        f: Box::new(|x| (x[0] - 0.9).powi(2) + (x[1] - 1.0).powi(2)),
        grad: Box::new(|x| vec![2.0 * (x[0] - 0.9), 2.0 * (x[1] - 1.0)]),
        g: Box::new(|x| vec![x[1]]),
        jac: Box::new(|_| vec![vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[0][0] = 2.0;
            f[1][1] = 2.0;
            vec![f, zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// A corner where the relaxation buys far more than its first-order value:
///
/// ```text
/// min -z3   s.t.  z3^k <= z1·z2,   0 <= z1 ⟂ z2 >= 0,   z in [0, 1]^3
/// ```
///
/// The exact model forces `z3 = 0`. Relaxed to `z1·z2 <= τ`, `z3 = τ^(1/k)`
/// and `f = -τ^(1/k)`, so the product row's multiplier is `τ^(1/k - 1)/k` and
/// the first-order value of the slack is `τ^(1/k)/k`: `1/k` of what it
/// actually buys. At `k = 20`, `τ = 1e-8` that is `0.02` against `0.398`.
fn concave_corner(k: i32) -> Dense {
    let kf = k as Number;
    Dense {
        n: 3,
        m: 2,
        x_l: vec![0.0, 0.0, 0.0],
        x_u: vec![1.0, 1.0, 1.0],
        g_l: vec![-INF, 0.0],
        g_u: vec![0.0, INF],
        x0: vec![0.5, 0.5, 0.5],
        f: Box::new(|x| -x[2]),
        grad: Box::new(|_| vec![0.0, 0.0, -1.0]),
        g: Box::new(move |x| vec![x[2].powi(k) - x[0] * x[1], x[1]]),
        jac: Box::new(move |x| {
            vec![
                vec![-x[1], -x[0], kf * x[2].powi(k - 1)],
                vec![0.0, 1.0, 0.0],
            ]
        }),
        hess: Box::new(move |x| {
            let z = vec![vec![0.0; 3]; 3];
            let mut h0 = z.clone();
            h0[0][1] = -1.0;
            h0[1][0] = -1.0;
            h0[2][2] = kf * (kf - 1.0) * x[2].powi(k - 2);
            vec![z.clone(), h0, z]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

fn run(
    model: Dense,
    pairs: Vec<ComplementarityPair>,
    max_iter: Option<Index>,
) -> (MpccOutcome, Vec<String>) {
    run_tnlp(model, pairs, max_iter)
}

fn run_tnlp<T: TNLP + 'static>(
    model: T,
    pairs: Vec<ComplementarityPair>,
    max_iter: Option<Index>,
) -> (MpccOutcome, Vec<String>) {
    run_tnlp_with(model, pairs, max_iter, &[])
}

fn run_tnlp_with<T: TNLP + 'static>(
    model: T,
    pairs: Vec<ComplementarityPair>,
    max_iter: Option<Index>,
    strings: &[(&str, &str)],
) -> (MpccOutcome, Vec<String>) {
    let mut app = app();
    for (k, v) in strings {
        app.options_mut()
            .set_string_value(k, v, true, false)
            .unwrap();
    }
    if let Some(mi) = max_iter {
        app.options_mut()
            .set_integer_value("max_iter", mi, true, false)
            .unwrap();
    }
    let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
    let mut lines = Vec::new();
    let out = solve_mpcc(&mut app, tnlp, pairs, &mut |l| lines.push(l.to_string())).unwrap();
    (out, lines)
}

/// gh#1128: the finish-drift test must not depend on the objective's units.
/// On `scholtes4` the continuation's relaxed point sits at `-2c·sqrt(τ)` and
/// its exact finish reaches the corner at `0`, which is the answer. The old
/// allowance, `10·sqrt(p)·max(1, |f|)`, stayed at `1e-3` while the slack
/// grew with `c`: at `c = 10` the finish read as drifted and the relaxed
/// point, below `f*`, was kept. The allowance now comes from the relaxed
/// point's multipliers, which scale with `c`.
#[test]
fn the_finish_drift_verdict_does_not_change_with_the_objectives_scale() {
    for c in [0.1, 1.0, 10.0, 1e3] {
        let (out, lines) = run(
            scholtes4(c),
            vec![ComplementarityPair { row: 2, var: 0 }],
            None,
        );
        assert!(
            !lines.iter().any(|l| l.contains("drifted")),
            "scholtes4 x{c}: {lines:#?}"
        );
        assert_eq!(
            out.reported,
            Reported::WeakFallback(MpccStage::Continuation),
            "scholtes4 x{c}: {lines:#?}"
        );
        assert!(
            out.x.iter().all(|v| v.abs() < 1e-6),
            "scholtes4 x{c}: the finish (the origin) is reported, not the relaxed point: {:?} {lines:#?}",
            out.x
        );
    }
}

/// The other branch of the same test: a finish worse than its relaxed start
/// by more than the allowance is not taken, and the relaxed point -- every
/// product within its `τ` -- stands in for it. On `concave_corner(20)` the
/// relaxation at `τ = 1e-8` buys `0.398` against a first-order value of
/// `0.02`, so both the continuation's finish and the relaxed path's read as
/// drifted and the continuation's relaxed point (`z3 = τ^(1/20)`) is
/// reported.
///
/// This locks in a known false positive. The exact model forces `z3 = 0`,
/// so the finish at `0` *is* the answer and the relaxed point at `-0.398`
/// is below `f*`; the rule cannot tell a finish that wandered from one that
/// removed a slack worth twenty times its first-order value. The fixture is
/// here because it reaches the drifted branch, not because the verdict is
/// right: a rule that catches the second-order underestimate should change
/// this test, and a fixture whose finish genuinely wanders (the shape of
/// MacMPEC `pack-comp1p-32`) should replace it.
#[test]
fn a_finish_that_drifts_past_the_allowance_leaves_the_relaxed_point() {
    let (out, lines) = run(
        concave_corner(20),
        vec![ComplementarityPair { row: 1, var: 0 }],
        None,
    );
    for label in ["Scholtes continuation", "exact product"] {
        assert!(
            lines
                .iter()
                .any(|l| l.contains(&format!("{label}'s exact finish drifted"))),
            "{label}: {lines:#?}"
        );
    }
    assert_eq!(
        out.reported,
        Reported::FeasibleUncertified(MpccStage::Continuation)
    );
    assert!(
        (out.x[2] - (1e-8f64).powf(0.05)).abs() < 1e-6,
        "the relaxed point at tau = 1e-8: {:?} {lines:#?}",
        out.x
    );
    assert!(
        out.max_abs_product <= 1e-8 * (1.0 + 1e-6),
        "{}",
        out.max_abs_product
    );
}

/// `Dense` recording `mu` at every solve's iteration 0 (the barrier the solve
/// started from).
struct MuAtStart {
    inner: Dense,
    mu0: Rc<RefCell<Vec<Number>>>,
}

impl TNLP for MuAtStart {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.get_nlp_info()
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], n: bool) -> Option<Number> {
        self.inner.eval_f(x, n)
    }
    fn eval_grad_f(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_grad_f(x, n, g)
    }
    fn eval_g(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_g(x, n, g)
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, n: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.eval_jac_g(x, n, mode)
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        n: bool,
        s: Number,
        lam: Option<&[Number]>,
        nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner.eval_h(x, n, s, lam, nl, mode)
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, d: &IpoptData, q: &IpoptCq) {
        self.inner.finalize_solution(sol, d, q)
    }
    fn wants_intermediate_callback(&self) -> bool {
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, _: &IpoptData, _: &IpoptCq) -> bool {
        if st.iter == 0 {
            self.mu0.borrow_mut().push(st.mu);
        }
        true
    }
}

/// A continuation rung whose warm-started solve fails is retried once from
/// the previous rung's `x` alone, at the barrier that rung ended on rather
/// than `mu_init`'s default `0.1`, on a budget of twice its iterations (at
/// least `pounce_algorithm::mpcc::RUNG_RETRY_FLOOR`, never above the caller's `max_iter`). On
/// `concave_corner(2)` under `max_iter = 21`, with `mu_strategy_fallback`
/// off, the warm `τ = 1e-1` rung runs out of iterations and the retry
/// converges in 20 (also under 20; from 7 to 19 the retry fails too, and
/// from 22 the rung converges), after which the schedule moves on to `1e-2`.
/// (Tuned at 12 on `1e-2` while a first fallback switched the rest off.)
/// The retry's failing arm -- the schedule ending at the last converged
/// rung -- is reached by `scholtes4` under `max_iter = 6`, below.
#[test]
fn a_failed_warm_rung_is_retried_from_its_primal_point_at_its_barrier() {
    let mu0 = Rc::new(RefCell::new(Vec::new()));
    let model = MuAtStart {
        inner: concave_corner(2),
        mu0: Rc::clone(&mu0),
    };
    // `mu_strategy_fallback` off: with it on, the fallback rescues the rung
    // before the driver's retry is reached
    // (`the_fallback_stays_live_on_every_rung_of_a_run`).
    let (out, lines) = run_tnlp_with(
        model,
        vec![ComplementarityPair { row: 1, var: 0 }],
        Some(21),
        &[("mu_strategy_fallback", "no")],
    );
    let mu0 = mu0.borrow();
    // One iteration 0 per solve up to the ℓ₁ penalty, so `mu0` is indexed by
    // solve position there. The penalty fires one per ρ pass, several within
    // its one record, and the stages after it run last. (This read "one per
    // solve" over the whole run while the penalty fired no callback at all,
    // gh#1279: a B-escape's iteration 0 made the count come out even.)
    let before_penalty = out
        .solves
        .iter()
        .position(|s| s.stage == MpccStage::Penalty)
        .unwrap_or(out.solves.len());
    assert!(
        out.solves[..before_penalty]
            .iter()
            .all(|s| s.stage != MpccStage::Branch),
        "{:?}",
        out.solves
    );
    assert!(
        mu0.len() > before_penalty,
        "one iteration 0 per solve before the penalty, and the penalty's: {} for {:?}",
        mu0.len(),
        out.solves
    );
    let cont: Vec<(usize, &_)> = out
        .solves
        .iter()
        .enumerate()
        .filter(|(_, s)| s.stage == MpccStage::Continuation)
        .collect();
    let k = cont
        .windows(2)
        .position(|w| w[0].1.tau == w[1].1.tau && w[0].1.tau.is_some())
        .unwrap_or_else(|| panic!("no rung was retried: {:?} {lines:#?}", out.solves));
    let ((_, failed), (retry_idx, retry)) = (cont[k], cont[k + 1]);
    assert_eq!(failed.tau, Some(1e-1), "{:?}", out.solves);
    assert_eq!(
        failed.status,
        ApplicationReturnStatus::MaximumIterationsExceeded
    );
    assert!(
        matches!(
            retry.status,
            ApplicationReturnStatus::SolveSucceeded
                | ApplicationReturnStatus::SolvedToAcceptableLevel
        ),
        "{:?}",
        out.solves
    );
    // The barrier the previous converged rung ended on, not `mu_init`'s 0.1.
    assert!(
        mu0[retry_idx] < 1e-2,
        "retry started at mu = {}",
        mu0[retry_idx]
    );
    // The schedule goes on past the retried rung: the next `τ` runs, warm
    // from the retry.
    let taus: Vec<_> = cont.iter().map(|(_, s)| s.tau).collect();
    assert_eq!(taus.get(k + 2), Some(&Some(1e-2)), "{taus:?}");
}

/// The retry's other arm: on `scholtes4` under `max_iter = 6` the warm
/// `τ = 1e-5` rung and its retry both run out of iterations, and the
/// schedule ends there -- the finish starts from the last converged rung,
/// `τ = 1e-4`, and no later rung runs.
#[test]
fn a_failed_rung_retry_ends_the_schedule() {
    let (out, lines) = run(
        scholtes4(1.0),
        vec![ComplementarityPair { row: 2, var: 0 }],
        Some(6),
    );
    let taus: Vec<_> = out
        .solves
        .iter()
        .filter(|s| s.stage == MpccStage::Continuation)
        .map(|s| (s.tau, s.status))
        .collect();
    let mi = ApplicationReturnStatus::MaximumIterationsExceeded;
    let k = taus
        .iter()
        .position(|t| t.0 == Some(1e-5))
        .unwrap_or_else(|| panic!("{taus:?} {lines:#?}"));
    assert_eq!(
        &taus[k..k + 2],
        &[(Some(1e-5), mi), (Some(1e-5), mi)],
        "{taus:?}"
    );
    assert_eq!(
        taus[k + 2].0,
        None,
        "the finish follows the failed retry: {taus:?}"
    );
    assert_eq!(taus.len(), k + 3, "{taus:?}");
}

/// A strictly complementary answer at `f* = 0`:
///
/// ```text
/// min a·x + (y - yt)^2   s.t.  0 <= x ⟂ y >= 0
/// ```
///
/// unique optimum `(0, yt)`.
fn zero_optimum(a: Number, yt: Number, x0: [Number; 2]) -> Dense {
    let zero = || vec![vec![0.0; 2]; 2];
    Dense {
        n: 2,
        m: 1,
        x_l: vec![0.0, -INF],
        x_u: vec![INF, INF],
        g_l: vec![0.0],
        g_u: vec![INF],
        x0: x0.to_vec(),
        f: Box::new(move |x| a * x[0] + (x[1] - yt).powi(2)),
        grad: Box::new(move |x| vec![a, 2.0 * (x[1] - yt)]),
        g: Box::new(|x| vec![x[1]]),
        jac: Box::new(|_| vec![vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            let mut f = zero();
            f[1][1] = 2.0;
            vec![f, zero()]
        }),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// gh#1128 follow-up (PR #1130 review): with only the relative and slack
/// terms, two exact answers at `f* = 0` agreed only if both read exactly
/// `0`, so solver noise -- the continuation at `1e-11` (`z_l·x`, `z_l = a`),
/// the relaxed path at `5e-20` -- sent 11 of these 24 cases into the cold
/// exact solve, and `a = 1, yt = 0.01` from `(1, 0)` then reported the cold
/// solve's point. The two points' complementarity gaps are the floor: every
/// case skips it and reports the continuation.
#[test]
fn two_answers_at_zero_that_differ_by_solver_noise_skip_the_cold_solve() {
    for a in [0.01, 1.0, 100.0] {
        for yt in [1.0, 0.01] {
            for x0 in [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]] {
                let (out, lines) = run(
                    zero_optimum(a, yt, x0),
                    vec![ComplementarityPair { row: 0, var: 0 }],
                    None,
                );
                let case = format!("a={a} yt={yt} x0={x0:?}");
                assert!(
                    lines
                        .iter()
                        .any(|l| l.contains("skipping the cold exact product")),
                    "{case}: {lines:#?}"
                );
                assert_eq!(
                    out.reported,
                    Reported::Answer(MpccStage::Continuation),
                    "{case}: {lines:#?}"
                );
                assert!(
                    out.x[0].abs() < 1e-6 && (out.x[1] - yt).abs() < 1e-6,
                    "{case}: {:?}",
                    out.x
                );
            }
        }
    }
}

/// The driver solves every stage on one application, and a
/// `mu_strategy_fallback` in one used to switch it off for the rest: the
/// retry put `mu_strategy` back as a caller-set value, which disables the
/// default-on fallback. On `concave_corner(2)` under `max_iter = 12` the
/// `τ = 1e-1` and `τ = 1e-2` rungs both reach the cap and both must be
/// rescued, each at more than the cap (attempt plus re-solve); with the leak
/// only the first was, and `1e-2` fell to the driver's own rung retry.
#[test]
fn the_fallback_stays_live_on_every_rung_of_a_run() {
    let mu0 = Rc::new(RefCell::new(Vec::new()));
    let model = MuAtStart {
        inner: concave_corner(2),
        mu0: Rc::clone(&mu0),
    };
    let (out, _) = run_tnlp(
        model,
        vec![ComplementarityPair { row: 1, var: 0 }],
        Some(12),
    );
    let rescued: Vec<_> = out
        .solves
        .iter()
        .filter(|s| {
            s.stage == MpccStage::Continuation
                && s.tau.is_some()
                && s.iterations > 12
                && s.status == ApplicationReturnStatus::SolveSucceeded
        })
        .map(|s| s.tau)
        .collect();
    assert_eq!(rescued, vec![Some(1e-1), Some(1e-2)], "{:?}", out.solves);
    // No rung was retried by the driver: every `τ` appears once.
    let taus: Vec<_> = out
        .solves
        .iter()
        .filter(|s| s.stage == MpccStage::Continuation)
        .map(|s| s.tau)
        .collect();
    assert!(taus.windows(2).all(|w| w[0] != w[1]), "{:?}", out.solves);
}

/// `complementarity_continuation`: the default runs the first rung, one
/// coupled solve that ends at the schedule's last `τ` (so every decorator
/// between the algorithm and `MpccTnlp` forwarded `update_with_barrier`: a
/// missing forwarder leaves `τ` where it started and the schedule resumes),
/// then the finish; `schedule` runs the nine rungs. Both reach the optimum.
#[test]
fn the_coupled_continuation_replaces_the_schedule_in_one_solve() {
    let cont_taus = |out: &MpccOutcome| -> Vec<Option<f64>> {
        out.solves
            .iter()
            .filter(|s| s.stage == MpccStage::Continuation)
            .map(|s| s.tau)
            .collect()
    };
    for continuation in ["coupled", "schedule"] {
        let mut app = app();
        app.options_mut()
            .set_string_value("complementarity_continuation", continuation, true, false)
            .unwrap();
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(qpec_small(
            [0.0, 0.5, 0.5],
            Rc::new(RefCell::new(Vec::new())),
        )));
        let mut lines = Vec::new();
        let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |l| {
            lines.push(l.to_string())
        })
        .unwrap();
        let taus = cont_taus(&out);
        if continuation == "coupled" {
            assert_eq!(taus.len(), 3, "{taus:?} {lines:#?}");
            assert_eq!(taus[0], Some(1.0));
            let t = taus[1].unwrap();
            assert!(
                (t - 1e-8).abs() < 1e-15,
                "the coupled solve ends at the floor: {taus:?}"
            );
            assert_eq!(taus[2], None, "then the finish");
            assert!(
                !lines.iter().any(|l| l.contains("resuming the schedule")),
                "{lines:#?}"
            );
        } else {
            let mut want: Vec<Option<f64>> = SCHOLTES_SCHEDULE.iter().map(|&t| Some(t)).collect();
            want.push(None);
            assert_eq!(taus, want, "{lines:#?}");
        }
        for (got, want) in out.x.iter().zip([1.0, 1.0, 0.0]) {
            assert!((got - want).abs() < 1e-4, "{continuation}: x = {:?}", out.x);
        }
    }
}

/// The coupled continuation's first-rung branch (review of #1135, item 2):
/// a `τ = 1` solve that does not converge ends the continuation, as the
/// schedule's own first rung does (no earlier rung to retry from), rather
/// than being solved again. Both settings run exactly one continuation solve.
#[test]
fn a_first_rung_that_fails_ends_the_continuation_either_way() {
    for continuation in ["coupled", "schedule"] {
        let mut app = app();
        app.options_mut()
            .set_string_value("complementarity_continuation", continuation, true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_iter", 1, true, false)
            .unwrap();
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(two_branch([0.9, 0.01])));
        let mut lines = Vec::new();
        let out = solve_mpcc(
            &mut app,
            tnlp,
            vec![ComplementarityPair { row: 0, var: 0 }],
            &mut |l| lines.push(l.to_string()),
        )
        .unwrap();
        let cont: Vec<_> = out
            .solves
            .iter()
            .filter(|s| s.stage == MpccStage::Continuation)
            .collect();
        assert_eq!(cont.len(), 1, "{continuation}: {:?}", out.solves);
        assert_eq!(cont[0].tau, Some(1.0));
        assert!(
            lines
                .iter()
                .any(|l| l.contains("did not solve its first relaxation")),
            "{continuation}: {lines:#?}"
        );
    }
}

/// gh#1373: the driver's statistics are its last solve's, but their
/// evaluation counts are the run's: every lowered solve's calls on the model
/// and the certificate's direct evaluations between them.
#[test]
fn the_driver_reports_every_evaluation_the_model_received() {
    use pounce_algorithm::run_eval_count::{CountingTnlp, RunEvalCounter};
    let finalized = Rc::new(RefCell::new(Vec::new()));
    let mut app = app();
    let seen = Rc::new(RunEvalCounter::default());
    seen.start_run();
    let tnlp = CountingTnlp::wrap(
        Rc::new(RefCell::new(qpec_small([0.0, 0.5, 0.5], finalized))),
        Rc::clone(&seen),
    );
    let out = solve_mpcc(&mut app, tnlp, qpec_pairs(), &mut |_| {}).unwrap();
    assert!(
        out.solves.len() >= 2,
        "the premise: more than one solve ran"
    );
    let t = seen.tally();
    let s = &out.statistics;
    assert_eq!(
        (
            s.num_obj_evals,
            s.num_obj_grad_evals,
            s.num_constr_evals,
            s.num_constr_jac_evals,
            s.num_hess_evals
        ),
        (t.obj, t.grad, t.constr, t.jac, t.hess)
    );
}

/// One variable whose row restates its bound with an offset:
///
/// ```text
/// min P/2 x^2 + c x   s.t.  0 <= x ⟂ M x + q >= 0,   0 <= x <= 3
/// ```
///
/// `M x + q > 0` on the whole box, so `x = 0` is the only feasible point, and
/// the branch the driver re-solves from there has its only variable fixed.
fn one_variable_pair(x0: Number) -> Dense {
    let (p, c, m, q) = (
        0.8234839429957097,
        -1.337789603360993,
        0.6392537296451111,
        0.04167888456169666,
    );
    Dense {
        n: 1,
        m: 1,
        x_l: vec![0.0],
        x_u: vec![3.0],
        g_l: vec![-q],
        g_u: vec![2.0 * INF],
        x0: vec![x0],
        f: Box::new(move |x| 0.5 * p * x[0] * x[0] + c * x[0]),
        grad: Box::new(move |x| vec![p * x[0] + c]),
        g: Box::new(move |x| vec![m * x[0]]),
        jac: Box::new(move |_| vec![vec![m]]),
        hess: Box::new(move |_| vec![vec![vec![p]], vec![vec![0.0]]]),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

#[test]
fn a_branch_that_fixes_every_variable_is_solved_not_a_panic() {
    for x0 in [0.0, 0.5] {
        let (out, lines) = run(
            one_variable_pair(x0),
            vec![ComplementarityPair { row: 0, var: 0 }],
            None,
        );
        assert_eq!(
            out.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{lines:#?}"
        );
        assert!(out.x[0].abs() < 1e-6, "x0 = {x0}: {:?}", out.x);
    }
}

/// Two sides that cannot both be zero-free, each in a unit of its own:
///
/// ```text
/// min (x/ux - 0.4)^2 + (y/uy - 0.3)^2   s.t.  0 <= x ⟂ y >= 0,  x/ux, y/uy <= 1
/// ```
///
/// The answer is `(0.4 ux, 0)`, at 0.09. Without the pair it is
/// `(0.4 ux, 0.3 uy)`, whose product is `0.12 ux uy`.
fn pair_in_units(ux: Number, uy: Number, finalized: Rc<RefCell<Vec<Vec<Number>>>>) -> Dense {
    Dense {
        n: 2,
        m: 1,
        // `y >= 0` is the row's alone, so that the multipliers are unique.
        x_l: vec![0.0, -uy],
        x_u: vec![ux, uy],
        g_l: vec![0.0],
        g_u: vec![2.0 * INF],
        x0: vec![0.5 * ux, 0.5 * uy],
        f: Box::new(move |x| (x[0] / ux - 0.4).powi(2) + (x[1] / uy - 0.3).powi(2)),
        grad: Box::new(move |x| vec![2.0 * (x[0] / ux - 0.4) / ux, 2.0 * (x[1] / uy - 0.3) / uy]),
        g: Box::new(|x| vec![x[1]]),
        jac: Box::new(|_| vec![vec![0.0, 1.0]]),
        hess: Box::new(move |_| {
            vec![
                vec![vec![2.0 / ux / ux, 0.0], vec![0.0, 2.0 / uy / uy]],
                vec![vec![0.0; 2]; 2],
            ]
        }),
        finalized,
    }
}

/// `tau = 1e-8` is met by the product of any two numbers near `1e-4`, so sides
/// measured in such units were reported complementary with both of them at a
/// third of their size.
#[test]
fn a_pair_is_complementary_in_the_units_of_its_sides() {
    let pairs = || vec![ComplementarityPair { row: 0, var: 0 }];
    let measured = |lines: &[String]| lines.iter().any(|l| l.contains("solving again in them"));
    // Sides of an ordinary size, both small, and one large beside one tiny. On
    // the last kind the answer may hold as the model states it, where the two
    // bounds of a tiny side are too close to tell which one holds it.
    for (ux, uy, scaled) in [
        (1.0, 1.0, Some(false)),
        (100.0, 10.0, Some(false)),
        (1e-4, 1e-4, Some(true)),
        (1e-3, 1e-5, Some(true)),
        (1e3, 1e-6, None),
        (1e-6, 1e3, None),
    ] {
        let name = format!("ux = {ux:e}, uy = {uy:e}");
        let finalized = Rc::new(RefCell::new(Vec::new()));
        let (out, lines) = run(pair_in_units(ux, uy, Rc::clone(&finalized)), pairs(), None);
        if let Some(scaled) = scaled {
            assert_eq!(measured(&lines), scaled, "{name}: {lines:#?}");
        }
        assert_eq!(
            out.status,
            ApplicationReturnStatus::SolveSucceeded,
            "{name}"
        );
        let (x, y) = (out.x[0] / ux, out.x[1] / uy);
        assert!(
            x.min(y).abs() < 1e-6,
            "{name}: both sides are off zero: {x}, {y}"
        );
        // The other branch ends at `(0, 0.3 uy)`, which is a minimum too.
        let (want, f) = match scaled.is_none() && x < y {
            true => ([0.0, 0.3], 0.16),
            false => ([0.4, 0.0], 0.09),
        };
        assert!(
            (x - want[0]).abs() < 1e-5 && (y - want[1]).abs() < 1e-5,
            "{name}: ({x}, {y})"
        );
        assert!((out.statistics.final_objective - f).abs() < 1e-6, "{name}");
        // The model sees its own units, and so do the multipliers.
        assert_eq!(*finalized.borrow(), [out.x.clone()], "{name}");
        let cert = out.certificate.as_ref().unwrap();
        assert_eq!(cert.class, StationarityClass::S, "{name}: {cert:?}");
        if scaled.is_none() {
            continue;
        }
        let mm = cert.multipliers.as_ref().unwrap();
        let reduced = mm.lambda[0] - mm.z_l[1] + mm.z_u[1];
        assert!((-0.6 + reduced * uy).abs() < 1e-4, "{name}: {mm:?}");
        assert!((mm.z_l[0] * ux).abs() < 1e-4, "{name}: {mm:?}");
    }
}

/// A linear objective on a box of `±3` with two pairs, whose variables are
/// measured in `ux`, rows in `ur` and objective in `f`.
///
/// Its local minima are at -7.9397 and -5.5569, one on each side of the second
/// pair.
fn linear_pairs_in_units(ux: [Number; 5], ur: [Number; 2], f: Number) -> Dense {
    let c = [1.74889, -1.77203, -1.46478, 1.47072, 0.687116];
    let rows = [
        [-0.877136, -0.659297, -0.896137, 0.607644, -0.762865],
        [0.131129, 0.830596, -0.0293637, -0.414628, 0.914337],
    ];
    let q = [0.0180002, 0.685838];
    let grad: Vec<Number> = (0..5).map(|j| c[j] * f / ux[j]).collect();
    let jac: Vec<Vec<Number>> = (0..2)
        .map(|i| (0..5).map(|j| rows[i][j] * ur[i] / ux[j]).collect())
        .collect();
    let dot = |a: &[Number], x: &[Number]| a.iter().zip(x).map(|(a, x)| a * x).sum::<Number>();
    let (gf, gg) = (grad.clone(), jac.clone());
    Dense {
        n: 5,
        m: 2,
        x_l: (0..5)
            .map(|j| [0.0, 0.0, -3.0, -3.0, -3.0][j] * ux[j])
            .collect(),
        x_u: ux.iter().map(|u| 3.0 * u).collect(),
        g_l: (0..2).map(|i| -q[i] * ur[i]).collect(),
        g_u: vec![2.0 * INF; 2],
        x0: ux.iter().map(|u| 0.5 * u).collect(),
        f: Box::new(move |x| dot(&gf, x)),
        grad: Box::new(move |_| grad.clone()),
        g: Box::new(move |x| gg.iter().map(|r| dot(r, x)).collect()),
        jac: Box::new(move |_| jac.clone()),
        hess: Box::new(|_| vec![vec![vec![0.0; 5]; 5]; 3]),
        finalized: Rc::new(RefCell::new(Vec::new())),
    }
}

/// The certificate reads its residual against the largest entry of the model, and
/// a product is held to an absolute number. In the units of the second case the
/// first had called a point strongly stationary at -1.62; in those of the third
/// the second had let through -7.9479, below the minimum.
#[test]
fn a_certificate_is_read_in_the_units_of_the_model() {
    let pairs = || (0..2).map(|k| ComplementarityPair { row: k, var: k });
    for (ux, ur, f) in [
        ([1.0; 5], [1.0; 2], 1.0),
        (
            [114.963, 105.355, 0.00492514, 1.42351, 0.419998],
            [489.144, 3.40625],
            0.000678035,
        ),
        ([10.0, 1e-3, 1e3, 1.0, 100.0], [1.0, 1e-3], 100.0),
    ] {
        let (out, lines) = run(linear_pairs_in_units(ux, ur, f), pairs().collect(), None);
        assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded);
        let value = out.statistics.final_objective / f;
        assert!(
            (value + 7.9397).abs() < 1e-3 || (value + 5.5569).abs() < 1e-3,
            "{ux:?}: no local minimum has the value {value}: {lines:#?}"
        );
    }
}

/// A time limit does not discard a converged relaxation (gh#1482). When an
/// exact finish *fails*, the driver answers with the relaxed point it started
/// from, whose products are at most `1e-8`; when the same finish *ran out of
/// time*, the run left the ladder with that point unreported and answered
/// `Maximum_WallTime_Exceeded` (500-bus security-constrained OPF: converged
/// at 17 s, limit at 30 s, no answer).
///
/// The limit is spent in every lowered solve of the run in turn, by a
/// callback that sleeps past it, in each arm that holds relaxed points: the
/// coupled continuation, the schedule, and the exact stage alone. Wherever it
/// lands:
///
/// * after a converged relaxation inside the product tolerance, the run
///   answers, certified S, no worse than that relaxation;
/// * before any, it reports the time limit and no answer;
/// * no solve starts after the one that ran out.
///
/// The fourth arm is a model whose pair is settled at `τ = 1` already
/// (`min (x - 1)^2 + (y + 1)^2`, `0 <= x ⟂ y >= 0`: the relaxation's answer
/// has `y = 0`), so that a limit landing in the coupled solve itself has a
/// point to keep. On `qpec_small` the only one before it has a product near 1.
///
/// The user's own stop in the same place still ends the run with nothing
/// (`a_stop_anywhere_in_the_ladder_ends_it`).
#[test]
fn a_time_limit_keeps_the_converged_relaxation_it_lands_after() {
    let settled = || qpec_linked([1.0, -1.0], [2.0, 2.0], [1.0, 0.0], -1.0);
    let small = || (qpec_small([0.0, 0.5, 0.5], Rc::default()), qpec_pairs());
    let solve = |arm: &str, opts: &str, nap: Option<(usize, u64)>, limit: Option<Number>| {
        let starts = Rc::new(RefCell::new(Vec::new()));
        let (inner, pairs) = if arm == "settled" { settled() } else { small() };
        let model = Stopping {
            inner,
            calls: Rc::default(),
            stop_at: usize::MAX,
            once: false,
            nap,
            starts: Rc::clone(&starts),
        };
        let mut app = app();
        app.options_mut().read_from_str(opts, true).unwrap();
        if let Some(t) = limit {
            app.options_mut()
                .set_numeric_value("max_wall_time", t, true, false)
                .unwrap();
        }
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(model));
        let out = solve_mpcc(&mut app, tnlp, pairs, &mut |_| {}).unwrap();
        let starts = starts.borrow().clone();
        (out, starts)
    };
    let continuation = "complementarity_strategy continuation\n";
    let schedule = format!("{continuation}complementarity_continuation schedule\n");
    for (arm, opts) in [
        ("coupled", continuation),
        ("schedule", &schedule),
        ("exact", "complementarity_strategy exact\n"),
        ("settled", continuation),
    ] {
        let (free, starts) = solve(arm, opts, None, None);
        // At least one pass per solve (a solve can take a second pass inside
        // it), so every solve is landed in.
        assert!(
            starts.len() >= free.solves.len(),
            "{arm}: {:?}",
            free.solves
        );
        let (mut answered, mut empty) = (0, 0);
        for first_call in &starts {
            let (out, _) = solve(arm, opts, Some((*first_call, 400)), Some(0.3));
            let ctx = format!("{arm}, limit at callback {first_call}: {:?}", out.solves);
            let k = out.solves.len() - 1;
            if out.solves[k].status != ApplicationReturnStatus::MaximumWallTimeExceeded {
                // Spent in the second pass of a solve whose first had already
                // converged: the solve keeps its answer, and so does the run.
                assert!(out.accepted_by.is_some(), "{ctx}");
                continue;
            }
            // The last converged solve before it, if its point is one the
            // ladder accepts (`constr_viol_tol`).
            let held = out.solves[..k]
                .iter()
                .rev()
                .find(|s| s.status == ApplicationReturnStatus::SolveSucceeded)
                .filter(|s| s.max_abs_product <= 1e-6);
            if held.is_some() {
                answered += 1;
                assert_eq!(out.status, ApplicationReturnStatus::SolveSucceeded, "{ctx}");
                assert!(out.accepted_by.is_some(), "{ctx}");
                assert_eq!(out.certificate.unwrap().class, StationarityClass::S);
                assert!(out.max_abs_product <= 1e-6, "{ctx}");
            } else if out.accepted_by.is_none() {
                empty += 1;
                assert_eq!(
                    out.status,
                    ApplicationReturnStatus::MaximumWallTimeExceeded,
                    "{ctx}"
                );
            }
        }
        assert!(
            answered > 0 && empty > 0,
            "{arm}: {answered} landings answered and {empty} did not; both must be reached: {:?}",
            free.solves
        );
    }
}

/// A QPEC with a separable objective and one linear row:
///
/// ```text
/// min Σ q_i/2·(x_i - t_i)^2   s.t.  a·x >= b,  0 <= x_{2k} ⟂ x_{2k+1} >= 0
/// ```
fn qpec_linked<const N: usize>(
    t: [Number; N],
    q: [Number; N],
    a: [Number; N],
    b: Number,
) -> (Dense, Vec<ComplementarityPair>) {
    let p = N / 2;
    let sides = move |x: &[Number]| (0..p).map(|k| x[2 * k + 1]).collect::<Vec<_>>();
    let mut g_l = vec![0.0; p + 1];
    g_l[p] = b;
    let model = Dense {
        n: N,
        m: p + 1,
        x_l: (0..N)
            .map(|i| if i % 2 == 0 { 0.0 } else { -INF })
            .collect(),
        x_u: vec![INF; N],
        g_l,
        g_u: vec![INF; p + 1],
        x0: vec![0.0; N],
        f: Box::new(move |x| (0..N).map(|i| 0.5 * q[i] * (x[i] - t[i]).powi(2)).sum()),
        grad: Box::new(move |x| (0..N).map(|i| q[i] * (x[i] - t[i])).collect()),
        g: Box::new(move |x| {
            let mut g = sides(x);
            g.push((0..N).map(|i| a[i] * x[i]).sum());
            g
        }),
        jac: Box::new(move |_| {
            let mut j = vec![vec![0.0; N]; p + 1];
            for k in 0..p {
                j[k][2 * k + 1] = 1.0;
            }
            j[p] = a.to_vec();
            j
        }),
        hess: Box::new(move |_| {
            let mut h = vec![vec![vec![0.0; N]; N]; p + 2];
            for i in 0..N {
                h[0][i][i] = q[i];
            }
            h
        }),
        finalized: Rc::default(),
    };
    let pairs = (0..p)
        .map(|k| ComplementarityPair { row: k, var: 2 * k })
        .collect();
    (model, pairs)
}

/// The two-pair model on which the coupled solve and the schedule end at
/// different strongly stationary points, the schedule's the better.
fn schedule_wins() -> (Dense, Vec<ComplementarityPair>) {
    qpec_linked(
        [4.0, 2.0, 0.0, 0.0],
        [1.0, 3.0, 2.0, 1.0],
        [2.0, 0.0, 1.0, -2.0],
        3.0,
    )
}

/// The same with the coupled solve's the better.
fn coupled_wins() -> (Dense, Vec<ComplementarityPair>) {
    qpec_linked(
        [5.0, 1.0, 2.0, -1.0],
        [3.0, 1.0, 2.0, 3.0],
        [-1.0, 2.0, -1.0, 1.0],
        1.0,
    )
}

fn continuation_solves(out: &MpccOutcome) -> Vec<&MpccSolveRecord> {
    out.solves
        .iter()
        .filter(|s| s.stage == MpccStage::Continuation)
        .collect()
}

/// gh#1481: under the default `complementarity_continuation = both` the
/// schedule runs as a second opinion on the coupled continuation and the
/// better point is the answer. One model per outcome of the comparison: the
/// schedule better (its point is finished and reported), the coupled solve
/// better, and the two agreeing (in neither is the schedule's point finished).
/// `coupled` alone stops at the worse point of the first and `schedule` alone
/// at the worse point of the second, which is what makes them the fixtures.
#[test]
fn the_schedule_is_a_second_opinion_on_the_coupled_continuation() {
    let solve = |(model, pairs): (Dense, Vec<ComplementarityPair>), how: Option<&str>| {
        let mut strings = vec![("complementarity_strategy", "continuation")];
        strings.extend(how.map(|h| ("complementarity_continuation", h)));
        let (out, lines) = run_tnlp_with(model, pairs, None, &strings);
        assert!(out.accepted_by.is_some(), "{how:?}: {lines:#?}");
        (out, lines)
    };
    let f = |out: &MpccOutcome| out.statistics.final_objective;
    let rungs = SCHOLTES_SCHEDULE.len();
    for (name, model, said, better, finished) in [
        (
            "schedule wins",
            schedule_wins as fn() -> _,
            "found a better point",
            "schedule",
            1,
        ),
        (
            "coupled wins",
            coupled_wins as fn() -> _,
            "found no better point",
            "coupled",
            0,
        ),
    ] {
        let (coupled, _) = solve(model(), Some("coupled"));
        let (schedule, _) = solve(model(), Some("schedule"));
        let (both, lines) = solve(model(), None);
        let (win, lose) = if better == "schedule" {
            (f(&schedule), f(&coupled))
        } else {
            (f(&coupled), f(&schedule))
        };
        assert!(win < lose - 1e-2, "{name}: {win} against {lose}");
        assert!((f(&both) - win).abs() < 1e-5, "{name}: {}", f(&both));
        assert!(
            lines
                .iter()
                .any(|l| l.contains("second opinion") && l.contains(said)),
            "{name}: {lines:#?}"
        );
        // The coupled route's own solves, then the rungs below the first,
        // then the winner's finish and nothing else.
        assert_eq!(
            continuation_solves(&both).len(),
            continuation_solves(&coupled).len() + (rungs - 1) + finished,
            "{name}: {:?}",
            both.solves
        );
    }
    let model = || (qpec_small([0.0, 0.5, 0.5], Rc::default()), qpec_pairs());
    let (coupled, _) = solve(model(), Some("coupled"));
    let (both, lines) = solve(model(), None);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("second opinion") && l.contains(", agrees")),
        "{lines:#?}"
    );
    assert_eq!(f(&both), f(&coupled), "the coupled answer is kept");
    assert_eq!(
        continuation_solves(&both).len(),
        continuation_solves(&coupled).len() + (rungs - 1),
        "{:?}",
        both.solves
    );
}

/// `min W(x) + y^2 + 2y`, `0 <= x ⟂ y >= 0`, where `W` has a minimum of 0 at 1
/// and a second one, of `rise`, at 3. From 0 every solve goes to the first. In
/// the `at`-th lowered solve the model shows a parabola around the second
/// instead, so that solve alone converges there: a stationary point of the
/// model, and a worse one by `rise`.
fn two_wells(rise: Number, lured: Rc<Cell<bool>>) -> (Dense, Vec<ComplementarityPair>) {
    // `W`, its slope and its curvature. The rise is the cubic step whose slope
    // is zero at both ends.
    let wells = move |x: Number| -> [Number; 3] {
        let (a, b) = (x - 1.0, x - 3.0);
        if lured.get() {
            return [rise + b * b, 2.0 * b, 2.0];
        }
        let s = a / 2.0;
        [
            a * a * b * b + rise * s * s * (3.0 - 2.0 * s),
            2.0 * a * b * (a + b) + rise * 3.0 * s * (1.0 - s),
            2.0 * (a * a + 4.0 * a * b + b * b) + rise * 1.5 * (1.0 - 2.0 * s),
        ]
    };
    let (mut model, pairs) = qpec_linked([1.0, -1.0], [2.0, 2.0], [1.0, 0.0], -1.0);
    let (f, grad, hess) = (wells.clone(), wells.clone(), wells);
    model.f = Box::new(move |x| f(x[0])[0] + x[1] * (x[1] + 2.0));
    model.grad = Box::new(move |x| vec![grad(x[0])[1], 2.0 * (x[1] + 1.0)]);
    model.hess = Box::new(move |x| {
        let mut h = vec![vec![vec![0.0; 2]; 2]; 3];
        (h[0][0][0], h[0][1][1]) = (hess(x[0])[2], 2.0);
        h
    });
    (model, pairs)
}

/// [`two_wells`] with the lure on for the `at`-th lowered solve only. A solve
/// asks for the Hessian's structure as it begins, before the model's value at
/// its start; the driver's own checks between solves open with the model's
/// size.
struct Lured {
    inner: MuAtStart,
    at: usize,
    lured: Rc<Cell<bool>>,
}

impl TNLP for Lured {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.lured.set(false);
        self.inner.get_nlp_info()
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], n: bool) -> Option<Number> {
        self.inner.eval_f(x, n)
    }
    fn eval_grad_f(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_grad_f(x, n, g)
    }
    fn eval_g(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_g(x, n, g)
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, n: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.eval_jac_g(x, n, mode)
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        n: bool,
        s: Number,
        lam: Option<&[Number]>,
        nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        if x.is_none() {
            let begun = self.inner.mu0.borrow().len() + 1;
            self.lured.set(begun == self.at);
        }
        self.inner.eval_h(x, n, s, lam, nl, mode)
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, d: &IpoptData, q: &IpoptCq) {
        self.inner.finalize_solution(sol, d, q)
    }
    fn wants_intermediate_callback(&self) -> bool {
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, d: &IpoptData, q: &IpoptCq) -> bool {
        self.inner.intermediate_callback(st, d, q)
    }
}

/// The coupled route on [`Lured`].
fn lured(rise: Number, at: usize) -> MpccOutcome {
    let lured = Rc::new(Cell::new(false));
    let (inner, pairs) = two_wells(rise, lured.clone());
    let mu0 = Rc::default();
    let model = Lured {
        inner: MuAtStart { inner, mu0 },
        at,
        lured,
    };
    let coupled = [
        ("complementarity_strategy", "continuation"),
        ("complementarity_continuation", "coupled"),
    ];
    run_tnlp_with(model, pairs, None, &coupled).0
}

/// A finish on the relaxed point's branch that converges somewhere worse, one
/// leg per outcome. The relaxed objective is 2e-9 and the finish ends at
/// `rise`.
///
/// * Worse by more than the relaxed point's slack and gap: refused, and the
///   exact product is solved. It used to be taken as the finish and then
///   dropped for the relaxed point, the exact product never tried (MacMPEC
///   `bem-milanc30-s`).
/// * Worse by more than the slack but within the gap: that is noise, so there
///   is no further solve, and the better of the two, the relaxed point, is the
///   answer.
/// * Within the slack: the finish is the answer.
#[test]
fn a_branch_finish_that_ends_worse_leaves_the_exact_product_its_turn() {
    let finishes = |out: &MpccOutcome| -> Vec<Number> {
        let exact = out.solves.iter().filter(|s| s.tau.is_none());
        exact.map(|s| s.objective).collect()
    };
    for (rise, exact_solves, x) in [(0.5, 2, 1.0), (1.1e-8, 1, 1.0), (5e-9, 1, 3.0)] {
        // The third solve is the finish: two solves of the relaxation first.
        let out = lured(rise, 3);
        let f = finishes(&out);
        assert_eq!(
            out.solves.len(),
            2 + exact_solves,
            "{rise}: {:?}",
            out.solves
        );
        assert_eq!(f.len(), exact_solves, "{rise}: {:?}", out.solves);
        assert!(
            (f[0] - rise).abs() < 1e-6 * rise,
            "precondition: {rise}: {f:?}"
        );
        assert!((out.x[0] - x).abs() < 1e-6, "{rise}: {:?}", out.x);
        // The relaxed point's product is about 1e-9, an exact finish's zero.
        let relaxed = out.max_abs_product > 1e-12;
        assert_eq!(relaxed, rise == 1.1e-8, "{rise}: {}", out.max_abs_product);
    }
}

/// `Dense` whose objective gradient is wrong by an amount that changes at
/// every evaluation from the `from`-th solve on, so no solve after it reaches
/// its tolerance: each runs until its iteration limit. With `lasts` the noise
/// stops after that many evaluations of a solve, which then converges late.
struct Noisy {
    inner: MuAtStart,
    from: usize,
    lasts: usize,
    solve: usize,
    evals: usize,
}

impl TNLP for Noisy {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        self.inner.get_nlp_info()
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.get_bounds_info(b)
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }
    fn eval_f(&mut self, x: &[Number], n: bool) -> Option<Number> {
        self.inner.eval_f(x, n)
    }
    fn eval_grad_f(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        let ok = self.inner.eval_grad_f(x, n, g);
        let solve = self.inner.mu0.borrow().len();
        if solve != self.solve {
            (self.solve, self.evals) = (solve, 0);
        }
        if solve >= self.from && self.evals < self.lasts {
            self.evals += 1;
            let sign = if self.evals % 2 == 0 { 1.0 } else { -1.0 };
            g.iter_mut().for_each(|v| *v += 0.1 * sign);
        }
        ok
    }
    fn eval_g(&mut self, x: &[Number], n: bool, g: &mut [Number]) -> bool {
        self.inner.eval_g(x, n, g)
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, n: bool, mode: SparsityRequest<'_>) -> bool {
        self.inner.eval_jac_g(x, n, mode)
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        n: bool,
        s: Number,
        lam: Option<&[Number]>,
        nl: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.inner.eval_h(x, n, s, lam, nl, mode)
    }
    fn finalize_solution(&mut self, sol: Solution<'_>, d: &IpoptData, q: &IpoptCq) {
        self.inner.finalize_solution(sol, d, q)
    }
    fn wants_intermediate_callback(&self) -> bool {
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, d: &IpoptData, q: &IpoptCq) -> bool {
        self.inner.intermediate_callback(st, d, q)
    }
}

/// `schedule_wins` with every solve from the `from`-th on [`Noisy`].
fn noisy_from(from: usize, strings: &[(&str, &str)]) -> (MpccOutcome, Vec<String>) {
    noisy(from, usize::MAX, strings)
}

fn noisy(from: usize, lasts: usize, strings: &[(&str, &str)]) -> (MpccOutcome, Vec<String>) {
    let (inner, pairs) = schedule_wins();
    let model = Noisy {
        inner: MuAtStart {
            inner,
            mu0: Rc::default(),
        },
        from,
        lasts,
        solve: 0,
        evals: 0,
    };
    run_tnlp_with(model, pairs, None, strings)
}

/// The second opinion's two iteration limits, one leg each. Running out of
/// either costs nothing but itself: the coupled answer is reported. The coupled
/// route takes 34 iterations here, so the budget is its floor, 200.
///
/// * One rung may take half ([`opinion_rung_budget`]): the second rung never
///   converges, stops at 100 and is not retried. Without that limit it takes
///   everything the first left.
/// * All rungs together take no more than the whole
///   ([`schedule_opinion_budget`]): every rung converges late, none reaches
///   half, and the one the budget runs out in gets exactly what is left.
#[test]
fn the_second_opinion_stops_at_its_budget_and_keeps_the_coupled_answer() {
    let cont = [("complementarity_strategy", "continuation")];
    let check = |out: &MpccOutcome, lines: &[String]| -> (Vec<usize>, usize) {
        let its: Vec<_> = continuation_solves(out)
            .iter()
            .map(|s| s.iterations)
            .collect();
        let (coupled, opinion) = its.split_at(3);
        let cap = schedule_opinion_budget(coupled.iter().sum());
        assert_eq!(cap, 200, "{its:?}");
        let spent: usize = opinion.iter().sum();
        let said = format!("({spent} iterations of {cap})");
        assert!(
            lines
                .iter()
                .any(|l| l.contains("did not reach τ = 1e-8") && l.contains(&said)),
            "{said}: {lines:#?}"
        );
        assert_eq!(out.accepted_by, Some(MpccStage::Continuation));
        let f = out.statistics.final_objective;
        assert!((f - 17.0).abs() < 1e-6, "the coupled answer: {f}");
        (opinion.to_vec(), cap)
    };

    let (out, lines) = noisy_from(5, &cont);
    let (its, cap) = check(&out, &lines);
    assert_eq!(its.len(), 2, "no retry: {its:?}");
    assert!(its[0] > 0 && its[0] < opinion_rung_budget(cap), "{its:?}");
    assert_eq!(its[1], opinion_rung_budget(cap), "{its:?}");

    let (out, lines) = noisy(4, 60, &cont);
    let (its, cap) = check(&out, &lines);
    assert!(its.len() > 2, "{its:?}");
    assert!(
        its.iter().all(|&n| n < opinion_rung_budget(cap)),
        "no rung reaches its own limit: {its:?}"
    );
    assert_eq!(its.iter().sum::<usize>(), cap, "{its:?}");
}

/// gh#1482: a relaxed point is finished on its branch, and the exact product
/// is tried only where the branch does not answer. The three outcomes of the
/// branch solve, each deciding how many solves the coupled finish takes:
///
/// * it answers (`schedule_wins`): one solve, the products exactly zero;
/// * it runs out of iterations: one exact attempt more, not three (over 91
///   NOSBENCH models the later two starts never recovered such a point);
/// * it converges to a point the finish refuses (a biactive corner the branch
///   leaves weakly stationary): every exact start in turn, until one
///   converges -- here the second.
#[test]
fn a_relaxed_point_is_finished_on_its_branch_first() {
    let opts = [
        ("complementarity_strategy", "continuation"),
        ("complementarity_continuation", "coupled"),
    ];
    // The solves between the coupled one and whatever follows the finish.
    let finish = |out: &MpccOutcome| -> Vec<(ApplicationReturnStatus, usize, Number)> {
        continuation_solves(out)[2..]
            .iter()
            .take_while(|s| s.tau.is_none())
            .map(|s| (s.status, s.iterations, s.max_abs_product))
            .collect()
    };
    let ok = ApplicationReturnStatus::SolveSucceeded;
    let capped = ApplicationReturnStatus::MaximumIterationsExceeded;

    let (model, pairs) = schedule_wins();
    let (out, _) = run_tnlp_with(model, pairs, None, &opts);
    let fin = finish(&out);
    assert_eq!(fin.len(), 1, "answered: {fin:?}");
    assert_eq!((fin[0].0, fin[0].2), (ok, 0.0), "answered: {fin:?}");

    let (out, lines) = noisy_from(3, &opts);
    let fin = finish(&out);
    assert_eq!(fin.len(), 2, "out of budget: {fin:?} {lines:#?}");
    for f in &fin {
        assert_eq!((f.0, f.1), (capped, 100), "out of budget: {fin:?}");
    }
    // Neither finish answered; the relaxed point they started from does.
    assert_eq!(out.accepted_by, Some(MpccStage::Continuation));
    assert!(out.max_abs_product > 0.0 && out.max_abs_product <= 1e-8 * (1.0 + 1e-6));

    let (model, pairs) = qpec_linked([0.0, 2.0], [2.0, 4.0], [1.0, -2.0], 0.0);
    let (out, _) = run_tnlp_with(model, pairs, None, &opts);
    let fin = finish(&out);
    assert_eq!(fin.len(), 3, "refused: {fin:?}");
    assert_eq!(fin[0].0, ok, "the branch itself solves: {fin:?}");
    assert_ne!(fin[1].0, ok, "the first exact start fails: {fin:?}");
    assert_eq!(fin[2].0, ok, "the second converges: {fin:?}");
}

/// The exact stage behind a continuation both of whose routes answered: when
/// its relaxed path does not answer there is no cold exact product after it.
/// With one route (the `coupled` setting) the cold product still runs. The path
/// is made to fail in both; it starts at the thirteenth solve and at the
/// fourth.
#[test]
fn two_routes_of_the_continuation_leave_the_exact_stage_one_solve() {
    let skipping = "both routes of the continuation are behind an exact answer";
    for (how, from, cold) in [("both", 13, false), ("coupled", 4, true)] {
        let (out, lines) = noisy_from(from, &[("complementarity_continuation", how)]);
        assert!(
            continuation_solves(&out)
                .iter()
                .all(|s| s.status == ApplicationReturnStatus::SolveSucceeded),
            "{how}: {:?}",
            out.solves
        );
        let exact: Vec<_> = out
            .solves
            .iter()
            .filter(|s| s.stage == MpccStage::Exact)
            .map(|s| (s.tau, s.status))
            .collect();
        assert_eq!(exact[0].0, Some(EXACT_STAGE_TAU), "{how}: {exact:?}");
        assert_ne!(
            exact[0].1,
            ApplicationReturnStatus::SolveSucceeded,
            "{how}: {exact:?}"
        );
        assert_eq!(exact.len() > 1, cold, "{how}: {exact:?}");
        assert_eq!(
            lines.iter().any(|l| l.contains(skipping)),
            !cold,
            "{how}: {lines:#?}"
        );
        assert_eq!(out.accepted_by, Some(MpccStage::Continuation), "{how}");
    }
}
