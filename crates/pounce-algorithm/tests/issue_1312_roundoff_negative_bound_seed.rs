//! gh#1312 — one bound multiplier at `-1e-15` must not discard the whole
//! supplied block.
//!
//! The model is the issue's own:
//!
//! ```text
//! min (x1-1)^2 + (x2-2)^2 + 2(x3+5)^2 + 0.1 x1^4
//!  s.t. x1^2 + x2 = 2,  x1 + x2 + x3 <= 6,  x1 >= -5,  0 <= x3 <= 2
//! ```
//!
//! At the optimum `x3` sits on its lower bound with `z_L = 20`; the other
//! bound multipliers are ~1e-12. Before the fix the gh#617 sign test
//! refused the packed `z_L` block for a `-1e-15` at the *inactive* `x1`
//! bound, so iteration 0 started with `inf_du = 20` (the dropped active
//! multiplier) and the restart took 7 iterations against 5 for the clean
//! seed.
//!
//! The rule now branches on whether a negative entry is within round-off
//! of zero, so both branches have a fixture: `-1e-15` (made unseeded, the
//! block is kept) and `-1e-3` at the same entry (clearly negative, the
//! block is still refused).

use pounce_algorithm::application::IpoptApplication;
use pounce_algorithm::init::warm_start::{BlockVerdict, WarmStartDiagnostics};
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
    TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Default)]
struct Model {
    x0: Option<Vec<Number>>,
    lambda0: Option<Vec<Number>>,
    z_l0: Option<Vec<Number>>,
    z_u0: Option<Vec<Number>>,
    out: Option<Seed>,
}

#[derive(Clone, Debug)]
struct Seed {
    x: Vec<Number>,
    lambda: Vec<Number>,
    z_l: Vec<Number>,
    z_u: Vec<Number>,
}

impl TNLP for Model {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 2,
            nnz_jac_g: 5,
            nnz_h_lag: 3,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let inf = 1e19;
        b.x_l.copy_from_slice(&[-5.0, -inf, 0.0]);
        b.x_u.copy_from_slice(&[inf, inf, 2.0]);
        b.g_l.copy_from_slice(&[2.0, -inf]);
        b.g_u.copy_from_slice(&[2.0, 6.0]);
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        if sp.init_x {
            match &self.x0 {
                Some(x) => sp.x.copy_from_slice(x),
                None => sp.x.fill(0.0),
            }
        }
        if let (true, Some(l)) = (sp.init_lambda, &self.lambda0) {
            sp.lambda.copy_from_slice(l);
        }
        if sp.init_z {
            if let Some(z) = &self.z_l0 {
                sp.z_l.copy_from_slice(z);
            }
            if let Some(z) = &self.z_u0 {
                sp.z_u.copy_from_slice(z);
            }
        }
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(
            (x[0] - 1.0).powi(2)
                + (x[1] - 2.0).powi(2)
                + 2.0 * (x[2] + 5.0).powi(2)
                + 0.1 * x[0].powi(4),
        )
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = 2.0 * (x[0] - 1.0) + 0.4 * x[0].powi(3);
        g[1] = 2.0 * (x[1] - 2.0);
        g[2] = 4.0 * (x[2] + 5.0);
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] * x[0] + x[1];
        g[1] = x[0] + x[1] + x[2];
        true
    }

    fn eval_jac_g(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0, 1, 1, 1]);
                jcol.copy_from_slice(&[0, 1, 0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                values.copy_from_slice(&[2.0 * x[0], 1.0, 1.0, 1.0, 1.0]);
            }
        }
        true
    }

    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1, 2]);
                jcol.copy_from_slice(&[0, 1, 2]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                let l = lambda.unwrap();
                values.copy_from_slice(&[
                    obj_factor * (2.0 + 1.2 * x[0] * x[0]) + 2.0 * l[0],
                    2.0 * obj_factor,
                    4.0 * obj_factor,
                ]);
            }
        }
        true
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        self.out = Some(Seed {
            x: sol.x.to_vec(),
            lambda: sol.lambda.to_vec(),
            z_l: sol.z_l.to_vec(),
            z_u: sol.z_u.to_vec(),
        });
    }
}

fn app(warm: bool) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_numeric_value("tol", 1e-10, true, false).unwrap();
    if warm {
        o.set_string_value("warm_start_init_point", "yes", true, false)
            .unwrap();
    }
    app.initialize().unwrap();
    app
}

fn cold() -> Seed {
    let mut app = app(false);
    let m = Rc::new(RefCell::new(Model::default()));
    let status = app.optimize_tnlp(Rc::clone(&m) as Rc<RefCell<dyn TNLP>>);
    assert!(matches!(status, ApplicationReturnStatus::SolveSucceeded));
    let seed = m.borrow().out.clone().unwrap();
    // The regime the issue describes: x3 active at its lower bound with a
    // large multiplier, the x1 lower bound inactive with a tiny one.
    assert!(seed.x[2].abs() < 1e-6, "x = {:?}", seed.x);
    assert!((seed.z_l[2] - 20.0).abs() < 1e-4, "z_L = {:?}", seed.z_l);
    assert!(seed.z_l[0].abs() < 1e-6, "z_L = {:?}", seed.z_l);
    seed
}

fn warm(seed: &Seed) -> (ApplicationReturnStatus, i32, WarmStartDiagnostics) {
    let mut app = app(true);
    let m = Rc::new(RefCell::new(Model {
        x0: Some(seed.x.clone()),
        lambda0: Some(seed.lambda.clone()),
        z_l0: Some(seed.z_l.clone()),
        z_u0: Some(seed.z_u.clone()),
        out: None,
    }));
    let status = app.optimize_tnlp(m as Rc<RefCell<dyn TNLP>>);
    (
        status,
        app.statistics().iteration_count,
        app.warm_start_diagnostics()
            .expect("a warm solve must report diagnostics"),
    )
}

#[test]
fn roundoff_negative_at_an_inactive_bound_keeps_the_block() {
    let seed = cold();
    let (st_clean, it_clean, d_clean) = warm(&seed);
    let mut noisy = seed.clone();
    noisy.z_l[0] = -1e-15;
    let (st, it, d) = warm(&noisy);
    eprintln!(
        "gh#1312: clean it={it_clean} inf_du={:e} {:?}; -1e-15 it={it} inf_du={:e} {:?}",
        d_clean.dual_residual, d_clean.bound_duals, d.dual_residual, d.bound_duals
    );
    assert!(matches!(st_clean, ApplicationReturnStatus::SolveSucceeded));
    assert!(matches!(st, ApplicationReturnStatus::SolveSucceeded));
    assert_ne!(d.bound_duals, BlockVerdict::Rejected);
    assert_eq!(d.bound_duals_rejected, 0);
    // Before the fix this read 20: the discarded active multiplier.
    assert!(
        d.dual_residual <= 10.0 * d_clean.dual_residual.max(1e-8),
        "iteration 0 must start as stationary as the clean seed: {:e} vs {:e}",
        d.dual_residual,
        d_clean.dual_residual
    );
    assert!(
        it <= it_clean,
        "round-off must not cost iterations: {it} vs {it_clean}"
    );
}

/// The other branch: a clearly negative entry at the same inactive bound
/// is still refused. Without this the round-off allowance could have
/// switched the sign test off and the test above would stay green.
#[test]
fn a_clearly_negative_entry_still_refuses_the_block() {
    let mut seed = cold();
    seed.z_l[0] = -1e-3;
    let (st, _it, d) = warm(&seed);
    assert!(matches!(st, ApplicationReturnStatus::SolveSucceeded));
    assert_eq!(d.bound_duals, BlockVerdict::Rejected);
    assert!(d.bound_duals_rejected > 0);
}

/// Runs a warm start with a file journal at `print_level` 4 and returns
/// what the journal recorded.
fn warm_journal(seed: &Seed, tag: &str) -> String {
    let path = std::env::temp_dir().join(format!("pounce-gh1312-{tag}-{}.log", std::process::id()));
    let path_str = path.to_str().unwrap().to_string();
    {
        let mut app = app(true);
        assert!(app.open_output_file(&path_str, 4));
        let m = Rc::new(RefCell::new(Model {
            x0: Some(seed.x.clone()),
            lambda0: Some(seed.lambda.clone()),
            z_l0: Some(seed.z_l.clone()),
            z_u0: Some(seed.z_u.clone()),
            out: None,
        }));
        let status = app.optimize_tnlp(m as Rc<RefCell<dyn TNLP>>);
        assert!(matches!(status, ApplicationReturnStatus::SolveSucceeded));
    }
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    text
}

/// A refused block is reported in the solver's output, not only in
/// `warm_start_diagnostics()`: the cost of a refusal is a slower solve,
/// and nothing else on the console says why.
#[test]
fn a_refused_block_is_reported_in_the_journal() {
    let mut seed = cold();
    seed.z_l[0] = -1e-3;
    let text = warm_journal(&seed, "refused");
    assert!(
        text.contains("warm start refused"),
        "no refusal warning in the journal:\n{text}"
    );
}

/// The other branch: a kept block prints no such warning.
#[test]
fn a_kept_block_prints_no_refusal_warning() {
    let seed = cold();
    let text = warm_journal(&seed, "kept");
    assert!(
        !text.contains("warm start refused"),
        "refusal warning on a kept block:\n{text}"
    );
}
