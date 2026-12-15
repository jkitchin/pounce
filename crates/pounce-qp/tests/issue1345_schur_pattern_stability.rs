//! gh#1345: the Schur path's K_max keeps one sparsity pattern across resets.
//!
//! Above `SOFT_DROP_MIN_DIM` the Schur path's base matrix K_max holds a bound
//! slot only for the bounds active or near-active at the warm start (P1), and
//! every slot it holds carries both its constraint entries and its `(p, p)`
//! diagonal whatever its state, the state living in the values alone. A reset
//! after adds and drops among held slots therefore factors the pattern the
//! backend factored last, so FERAL reuses its symbolic analysis, and the
//! wrapper skips `initialize_structure` (P3). Before, every reset after a flip
//! was a new pattern, and K_max carried a decoupled sentinel row for every
//! bounded variable: on the reporter's collocation step QP ~49 000 idle rows
//! around ~900 active bounds.
//!
//! What is asserted is the pattern each factorization is handed, recorded by a
//! pass-through backend, because that is what the saving rests on; the time is
//! FERAL's to deliver. The answers are held to the refactor path's, which
//! builds no K_max at all.
//!
//! Three branches, each reached on purpose: the toy QP of the issue (every
//! bound that ever enters is held from the start), a far bound that enters
//! (K_max grows at a reset and the new bound is admitted), and a backend that
//! will not factor a live row with an explicit zero diagonal (the stable
//! layout is given up and the compact one solves). The review's three more:
//! the zero-pivot re-check is on for the stable layout alone, a
//! rank-deficient working set does not give the stable layout up, and a
//! refusal carries into the next solve. The third review's: a stable K_max
//! over FERAL's byte budget falls back to the compact one, and the fill
//! check gives up a stable K_max whose factor is out of proportion and
//! keeps one whose factor is not.

use pounce_common::types::{Index, Number};
use pounce_feral::FeralSolverInterface;
use pounce_linalg::triplet::{GenTMatrix, GenTMatrixSpace, SymTMatrix, SymTMatrixSpace};
use pounce_linsol::{EMatrixFormat, ESymSolverStatus, SparseSymLinearSolverInterface};
use pounce_qp::{
    BoundStatus, ConsStatus, HessianInertia, ParametricActiveSetSolver, QpOptions, QpProblem,
    QpSolution, QpSolver, QpStatus, QpWarmStart, SOFT_DROP_MIN_DIM, WorkingSet,
};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// `(dim, irn, jcn)` of one factorization.
type Pattern = (Index, Vec<Index>, Vec<Index>);

/// FERAL, recording the pattern of every factorization. With
/// `refuse_zero_diag = Some(n)`, a factorization whose values put an explicit
/// zero on a diagonal past the `n` H rows reports `Singular`: the behaviour of
/// FERAL on gh#1083's square vertex, which only the stable layout can meet.
struct Recording {
    inner: FeralSolverInterface,
    current: Pattern,
    factored: Arc<Mutex<Vec<Pattern>>>,
    refuse_zero_diag: Option<usize>,
    /// The reused-scaling zero-pivot re-check as last set, and its value at
    /// each factorization, parallel to `factored`.
    recheck: bool,
    recheck_log: Arc<Mutex<Vec<bool>>>,
    /// Report no `nnz(L)`, as MA57 does.
    hide_nnz: bool,
    /// What a `refuse_zero_diag` refusal reports: `Singular`, or
    /// `WrongInertia` as gh#1083's fixture did at every inertia shift.
    refuse_as: ESymSolverStatus,
    /// Factorizations (by index, counted from 0) reported `WrongInertia`
    /// whatever the matrix: a reset that no shift on either layout repairs.
    fail_window: Option<std::ops::Range<usize>>,
    /// Each factorization's values, bitwise, when set (gh#1360).
    values: Option<Log<Vec<u64>>>,
}

impl SparseSymLinearSolverInterface for Recording {
    fn initialize_structure(
        &mut self,
        dim: Index,
        nonzeros: Index,
        ia: &[Index],
        ja: &[Index],
    ) -> ESymSolverStatus {
        self.current = (dim, ia.to_vec(), ja.to_vec());
        self.inner.initialize_structure(dim, nonzeros, ia, ja)
    }
    fn values_array_mut(&mut self) -> &mut [Number] {
        self.inner.values_array_mut()
    }
    fn multi_solve(
        &mut self,
        new_matrix: bool,
        ia: &[Index],
        ja: &[Index],
        nrhs: Index,
        rhs_vals: &mut [Number],
        check_neg_evals: bool,
        number_of_neg_evals: Index,
    ) -> ESymSolverStatus {
        if new_matrix {
            let k = self.factored.lock().unwrap().len();
            self.factored.lock().unwrap().push(self.current.clone());
            if let Some(values) = &self.values {
                let bits = self.inner.values_array_mut().iter().map(|v| v.to_bits());
                values.lock().unwrap().push(bits.collect());
            }
            if self.fail_window.as_ref().is_some_and(|w| w.contains(&k)) {
                self.recheck_log.lock().unwrap().push(self.recheck);
                return ESymSolverStatus::WrongInertia;
            }
            self.recheck_log.lock().unwrap().push(self.recheck);
            if let Some(n) = self.refuse_zero_diag {
                let (_, irn, jcn) = &self.current;
                let vals = self.inner.values_array_mut();
                let zero_diag = (0..irn.len())
                    .any(|k| irn[k] == jcn[k] && irn[k] as usize > n && vals[k] == 0.0);
                if zero_diag {
                    return self.refuse_as;
                }
            }
        }
        self.inner.multi_solve(
            new_matrix,
            ia,
            ja,
            nrhs,
            rhs_vals,
            check_neg_evals,
            number_of_neg_evals,
        )
    }
    fn number_of_neg_evals(&self) -> Index {
        self.inner.number_of_neg_evals()
    }
    fn increase_quality(&mut self) -> bool {
        self.inner.increase_quality()
    }
    fn provides_inertia(&self) -> bool {
        self.inner.provides_inertia()
    }
    fn matrix_format(&self) -> EMatrixFormat {
        EMatrixFormat::TripletFormat
    }
    fn set_reused_scaling_zero_pivot_recheck(&mut self, on: bool) {
        self.recheck = on;
        self.inner.set_reused_scaling_zero_pivot_recheck(on);
    }
    fn factor_nnz(&self) -> Option<usize> {
        if self.hide_nnz {
            None
        } else {
            self.inner.factor_nnz()
        }
    }
    fn reports_factor_nnz(&self) -> bool {
        !self.hide_nnz && self.inner.reports_factor_nnz()
    }
    fn provides_degeneracy_detection(&self) -> bool {
        self.inner.provides_degeneracy_detection()
    }
    fn determine_dependent_rows(
        &mut self,
        n_rows: Index,
        n_cols: Index,
        irn: &[Index],
        jcn: &[Index],
        vals: &[Number],
        c_deps: &mut Vec<Index>,
    ) -> ESymSolverStatus {
        self.inner
            .determine_dependent_rows(n_rows, n_cols, irn, jcn, vals, c_deps)
    }
}

fn recording(
    refuse_zero_diag: Option<usize>,
) -> (ParametricActiveSetSolver, Arc<Mutex<Vec<Pattern>>>) {
    let (solver, factored, _) = recording_with_recheck(refuse_zero_diag);
    (solver, factored)
}

type Log<T> = Arc<Mutex<Vec<T>>>;

fn recording_with_recheck(
    refuse_zero_diag: Option<usize>,
) -> (ParametricActiveSetSolver, Log<Pattern>, Log<bool>) {
    recording_full(refuse_zero_diag, ESymSolverStatus::Singular, false)
}

fn recording_full(
    refuse_zero_diag: Option<usize>,
    refuse_as: ESymSolverStatus,
    hide_nnz: bool,
) -> (ParametricActiveSetSolver, Log<Pattern>, Log<bool>) {
    let factored = Arc::new(Mutex::new(Vec::new()));
    let recheck_log = Arc::new(Mutex::new(Vec::new()));
    let backend = Recording {
        inner: FeralSolverInterface::new(),
        current: (0, Vec::new(), Vec::new()),
        factored: Arc::clone(&factored),
        refuse_zero_diag,
        recheck: false,
        recheck_log: Arc::clone(&recheck_log),
        hide_nnz,
        refuse_as,
        fail_window: None,
        values: None,
    };
    (
        ParametricActiveSetSolver::new(Box::new(backend)),
        factored,
        recheck_log,
    )
}

/// Whether `p` is a stable-layout K_max over `n` primals: a diagonal entry
/// on every saddle row. The compact layout has none on an active row, and
/// a compact active-set KKT (`n + |W|`) none at all.
fn is_stable_k_max(p: &Pattern, n: usize) -> bool {
    p.1.iter()
        .zip(&p.2)
        .filter(|&(&i, &j)| i == j && i as usize > n)
        .count()
        == p.0 as usize - n
}

/// The issue's toy QP: `min Σ x_j² + gᵀx` over a full-rank banded `A x = 0`
/// (`n = 4000`, `m = 2000`), every variable boxed in `[xl_j, 10]`. Thirty
/// lower bounds sit at 0 (the first twenty start active and are wrong, so
/// each drops), the other 3 970 at −10, far from `x₀ = 0`.
struct Toy {
    n: usize,
    m: usize,
    h: SymTMatrix,
    a: GenTMatrix,
    g: Vec<Number>,
    bl: Vec<Number>,
    bu: Vec<Number>,
    xl: Vec<Number>,
    xu: Vec<Number>,
}

impl Toy {
    fn new() -> Self {
        Self::with_rows(false)
    }

    /// With `duplicate_row`, a copy of row 0 is appended as one more
    /// equality: the warm working set is then rank-deficient in either
    /// layout, the case the active-set loop repairs (gh#1076).
    fn with_rows(duplicate_row: bool) -> Self {
        Self::build(duplicate_row, 0, 0)
    }

    /// With `dense` rows appended: `sum x_j <= 0.05` over `j >= 1000`, each
    /// row the same. They are near-active at `x = 0` and stay inactive (the
    /// optimum leaves those `x_j` at zero), so the stable K_max carries their
    /// full rows, with zero values, and the compact one does not.
    fn with_dense_rows(dense: usize) -> Self {
        Self::build(false, dense, 0)
    }

    /// With `entering` more rows `x_{2j} <= 0.5`, `j < entering`: the
    /// objective pushes those `x_{2j}` towards 5, so the rows activate one or
    /// a few at a time across resets, and the stable layout's held rows grow
    /// at nearly every reset.
    fn with_entering_rows(dense: usize, entering: usize) -> Self {
        Self::build(false, dense, entering)
    }

    fn build(duplicate_row: bool, dense: usize, entering: usize) -> Self {
        Self::build_full(duplicate_row, dense, entering, false)
    }

    /// With `dense` rows that start active and drop: row `r` is
    /// `Σ_{j >= 1000} c_rj x_j <= 0`, with distinct coefficients so the rows
    /// are independent, active at `x₀ = 0`, and `g_j = 1` for `j >= 1000`
    /// pulls those `x_j` to `-0.5`, where every one of them is inactive. The
    /// warm start puts them at their upper bound, and the solver drops them
    /// a few per reset.
    fn with_dropping_dense_rows(dense: usize) -> Self {
        Self::build_full(false, dense, 0, true)
    }

    fn build_full(duplicate_row: bool, dense: usize, entering: usize, dense_active: bool) -> Self {
        let (n, m0) = (4000usize, 2000usize);
        let m_eq = m0 + usize::from(duplicate_row);
        let m = m_eq + dense + entering;
        assert!(n + m >= SOFT_DROP_MIN_DIM);
        let h_space = SymTMatrixSpace::new(
            n as Index,
            (1..=n as Index).collect(),
            (1..=n as Index).collect(),
        );
        let mut h = SymTMatrix::new(Rc::clone(&h_space));
        h.set_values(&vec![2.0; n]);
        let mut g = vec![0.0; n];
        for j in 0..20 {
            g[2 * j] = -10.0;
        }
        if dense_active {
            for gj in &mut g[1000..] {
                *gj = 1.0;
            }
        }
        let (mut ai, mut aj, mut av) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..entering {
            ai.push((m_eq + dense + j + 1) as Index);
            aj.push((2 * j + 1) as Index);
            av.push(1.0);
        }
        for r in m_eq..m_eq + dense {
            for c in 1000..n {
                ai.push((r + 1) as Index);
                aj.push((c + 1) as Index);
                av.push(if dense_active {
                    1.0 + ((r * 7919 + c * 104_729 + r * c * 31) % 997) as Number / 997.0
                } else {
                    1.0
                });
            }
        }
        for r in 0..m_eq {
            let k = if r == m0 { 0 } else { r };
            let (c0, c1, c2) = (2 * k, 2 * k + 1, (2 * k + 2) % n);
            for (c, v) in [(c0, 1.0), (c1, 1.0), (c2, 0.1)] {
                ai.push((r + 1) as Index);
                aj.push((c + 1) as Index);
                av.push(v);
            }
        }
        let a_space = GenTMatrixSpace::new(m as Index, n as Index, ai, aj);
        let mut a = GenTMatrix::new(Rc::clone(&a_space));
        a.set_values(&av);
        let mut xl = vec![-10.0; n];
        for j in 0..30 {
            xl[2 * j] = 0.0;
        }
        Toy {
            n,
            m,
            h,
            a,
            g,
            bl: (0..m).map(|r| if r < m_eq { 0.0 } else { -1e20 }).collect(),
            bu: (0..m)
                .map(|r| {
                    if r < m_eq {
                        0.0
                    } else if r < m_eq + dense {
                        if dense_active { 0.0 } else { 0.05 }
                    } else {
                        0.5
                    }
                })
                .collect(),
            xl,
            xu: vec![10.0; n],
        }
    }

    fn qp(&self) -> QpProblem<'_> {
        QpProblem {
            n: self.n,
            m: self.m,
            h: &self.h,
            g: &self.g,
            a: &self.a,
            bl: &self.bl,
            bu: &self.bu,
            xl: &self.xl,
            xu: &self.xu,
            hessian_inertia: HessianInertia::Psd,
        }
    }

    fn warm_start(&self) -> QpWarmStart {
        let mut bounds = vec![BoundStatus::Inactive; self.n];
        for j in 0..20 {
            bounds[2 * j] = BoundStatus::AtLower;
        }
        QpWarmStart {
            x: vec![0.0; self.n],
            lambda_g: vec![0.0; self.m],
            lambda_x: vec![0.0; self.n],
            working: WorkingSet {
                bounds,
                constraints: (0..self.m)
                    .map(|r| {
                        if self.bl[r] == self.bu[r] {
                            ConsStatus::Equality
                        } else if self.bu[r] == 0.0 {
                            ConsStatus::AtUpper
                        } else {
                            ConsStatus::Inactive
                        }
                    })
                    .collect(),
            },
        }
    }
}

fn schur_opts() -> QpOptions {
    QpOptions {
        use_schur_updates: true,
        // A reset every two rank-2 updates: the issue's 12 cap-resets.
        max_schur_updates_before_refactor: 4,
        schur_lean_backsolves: true,
        // Room for the ~800 working-set changes of the many-far-bounds case.
        max_iter: 5000,
        ..QpOptions::sqp_subproblem()
    }
}

fn reference(qp: &QpProblem, ws: &QpWarmStart) -> QpSolution {
    let opts = QpOptions {
        use_schur_updates: false,
        max_iter: 5000,
        ..QpOptions::sqp_subproblem()
    };
    let mut s = ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::new()));
    let sol = s.solve(qp, Some(ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    sol
}

fn assert_same_point(got: &QpSolution, want: &QpSolution, what: &str) {
    for (j, (&a, &b)) in got.x.iter().zip(want.x.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-8 * (1.0 + b.abs()),
            "{what}: x[{j}] = {a}, refactor path {b}"
        );
    }
}

/// The issue's reproduction: every reset of the Schur pass factors one
/// pattern, of `dim = n + m + 30` — the thirty near-active bounds, not the
/// 4 000 bounded variables — and a second solve on the same solver factors it
/// again.
#[test]
fn toy_resets_reuse_one_compact_pattern() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let opts = schur_opts();

    let sol1 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol1.status, QpStatus::Optimal);
    assert_same_point(&sol1, &reference(&qp, &ws), "solve 1");
    assert_eq!(solver.rank_guard_calls(), 0);

    let pats = factored.lock().unwrap().clone();
    assert!(
        pats.len() >= 10,
        "{} factorizations; expected the cap-resets",
        pats.len()
    );
    let want_dim = (toy.n + toy.m + 30) as Index;
    for (k, p) in pats.iter().enumerate() {
        assert_eq!(p.0, want_dim, "factorization {k}: K_max dim");
        assert!(p == &pats[0], "factorization {k} changed the pattern");
    }
    // Every factorization after the first reused the structure.
    assert_eq!(solver.structure_reuses(), pats.len() as u64 - 1);

    // A second solve on the same solver, perturbed gradient: same pattern.
    let mut g2 = toy.g.clone();
    g2[0] = -10.5;
    let qp2 = QpProblem { g: &g2, ..qp };
    let ws2 = QpWarmStart {
        x: sol1.x.clone(),
        lambda_g: sol1.lambda_g.clone(),
        lambda_x: sol1.lambda_x.clone(),
        working: sol1.working.clone(),
    };
    let before = factored.lock().unwrap().len();
    let sol2 = solver.solve(&qp2, Some(&ws2), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    assert_same_point(&sol2, &reference(&qp2, &ws2), "solve 2");
    // The layout solve 1 ended with is kept (P3), though the near-active set
    // at solve 2's warm start is only ten bounds: still one pattern.
    let pats = factored.lock().unwrap().clone();
    assert!(pats.len() > before);
    assert!(pats[before..].iter().all(|p| p == &pats[0]));
}

/// A bound far from the warm start that the optimum makes active: K_max has
/// no slot for it, so the add resets instead of updating, the reset admits
/// it, and the pass goes on from the grown pattern to the refactor path's
/// answer.
#[test]
fn a_far_bound_that_enters_grows_k_max() {
    let mut toy = Toy::new();
    // `x[3001]` starts at 0, 10 above its lower bound of −10 (margin 2); the
    // gradient pushes it to the bound.
    toy.g[3001] = 100.0;
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(sol.working.bounds[3001], BoundStatus::AtLower);
    assert_same_point(&sol, &reference(&qp, &ws), "far bound");

    // K_max's factorizations only: the pass also factors the compact
    // active-set KKT (`dim = n + |W|`) outside the Schur loop.
    let base = (toy.n + toy.m + 30) as Index;
    let pats: Vec<Pattern> = factored
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.0 >= base)
        .cloned()
        .collect();
    assert_eq!(pats[0].0, base);
    let grown = pats
        .iter()
        .position(|p| p.0 > base)
        .expect("K_max never grew");
    // Grown once, and stable after.
    assert!(pats[grown..].iter().all(|p| p == &pats[grown]));
}

/// The review case: an interior start whose optimum puts many bounds that
/// were far at `x₀` on their bound. Each such bound forces a reset, and a
/// reset on a grown layout is a fresh pattern. Growth comes in batches
/// (everything near-active at the current point) and, after
/// `MAX_GROWTHS`, admits every bounded variable, so the pass factors at most
/// `MAX_GROWTHS + 2` distinct K_max patterns however many bounds enter.
#[test]
fn many_far_bounds_entering_grow_k_max_a_bounded_number_of_times() {
    let mut toy = Toy::new();
    // 400 variables, 10 above their lower bound at `x₀ = 0` (margin 2),
    // pushed onto it.
    let pushed: Vec<usize> = (0..400).map(|i| 1001 + 2 * i).collect();
    for &j in &pushed {
        toy.g[j] = 100.0;
    }
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(
        pushed
            .iter()
            .all(|&j| sol.working.bounds[j] == BoundStatus::AtLower)
    );
    assert_same_point(&sol, &reference(&qp, &ws), "many far bounds");

    // The stable K_max's factorizations: a diagonal on every saddle row. The
    // pass also factors compact active-set KKTs (`n + |W|`), which have none
    // on an active row.
    let n = toy.n;
    let stable_k_max = |p: &Pattern| {
        p.1.iter()
            .zip(&p.2)
            .filter(|&(&i, &j)| i == j && i as usize > n)
            .count()
            == p.0 as usize - n
    };
    let mut dims: Vec<Index> = factored
        .lock()
        .unwrap()
        .iter()
        .filter(|p| stable_k_max(p))
        .map(|p| p.0)
        .collect();
    dims.dedup();
    assert_eq!(dims[0], (toy.n + toy.m + 30) as Index);
    let max = pounce_qp::schur::MAX_GROWTHS as usize + 2;
    assert!(dims.len() <= max, "K_max layouts in order: {dims:?}");
    assert!(
        dims.windows(2).all(|w| w[0] < w[1]),
        "K_max shrank: {dims:?}"
    );
}

/// A backend that will not factor a live row carrying an explicit zero
/// diagonal (FERAL's behaviour on gh#1083's square vertex): the stable layout
/// is given up at the first reset and the compact one solves, to the same
/// answer.
#[test]
fn a_backend_refusing_the_stable_layout_falls_back_to_the_compact_one() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(Some(toy.n));
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "fallback");
    let pats = factored.lock().unwrap().clone();
    // The refused stable attempt, then compact factorizations only.
    assert!(
        is_stable_k_max(&pats[0], toy.n),
        "first factorization was not the stable layout"
    );
    assert!(pats[1..].iter().all(|p| !is_stable_k_max(p, toy.n)));
}

/// gh#1345 review: the stable layout's unshifted factorization runs with
/// FERAL's reused-scaling zero-pivot re-check on, and every other one with
/// it off, as the active-set wrapper has had it since gh#1076. Both branches:
/// the toy factors only the stable layout, the refusing backend the stable
/// layout once and then the compact one.
#[test]
fn the_zero_pivot_recheck_is_on_for_the_stable_layout_alone() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();

    let (mut solver, factored, recheck) = recording_with_recheck(None);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    let (pats, on) = (
        factored.lock().unwrap().clone(),
        recheck.lock().unwrap().clone(),
    );
    assert_eq!(pats.len(), on.len());
    assert!(pats.iter().all(|p| is_stable_k_max(p, toy.n)));
    assert!(
        on.iter().all(|&b| b),
        "stable factorization without re-check"
    );

    let (mut solver, factored, recheck) = recording_with_recheck(Some(toy.n));
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    let (pats, on) = (
        factored.lock().unwrap().clone(),
        recheck.lock().unwrap().clone(),
    );
    assert!(pats.len() > 1);
    for (p, &b) in pats.iter().zip(&on) {
        assert_eq!(b, is_stable_k_max(p, toy.n), "re-check {b} on dim {}", p.0);
    }
}

/// gh#1345 review: a rank-deficient working set fails the stable layout and
/// the compact one alike. That is the working set's fault, not the layout's,
/// so the stable layout is kept: after the rank repair the pass factors the
/// stable K_max again. Before, the first failure gave it up for the pass.
#[test]
fn a_rank_deficient_working_set_does_not_give_up_the_stable_layout() {
    let toy = Toy::with_rows(true);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "duplicated row");

    let pats = factored.lock().unwrap().clone();
    let stable: Vec<bool> = pats.iter().map(|p| is_stable_k_max(p, toy.n)).collect();
    // The failed pair: stable, then compact.
    let failed = stable
        .windows(2)
        .position(|w| w[0] && !w[1])
        .expect("no stable attempt fell back to the compact layout");
    assert!(
        stable[failed + 2..].iter().any(|&b| b),
        "the stable layout was given up after a rank-deficient reset: {stable:?}"
    );
}

/// gh#1345 review: once the compact layout factored where the stable one
/// failed, the next solve on the same solver starts compact, instead of
/// paying for the failed stable attempt again.
#[test]
fn a_refusal_of_the_stable_layout_carries_into_the_next_solve() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(Some(toy.n));
    let opts = schur_opts();
    let sol1 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol1.status, QpStatus::Optimal);
    let first = factored.lock().unwrap().len();
    assert!(is_stable_k_max(&factored.lock().unwrap()[0], toy.n));

    let sol2 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    assert_same_point(&sol2, &sol1, "solve 2");
    let pats = factored.lock().unwrap().clone();
    assert!(pats.len() > first);
    assert!(
        pats[first..].iter().all(|p| !is_stable_k_max(p, toy.n)),
        "solve 2 tried the refused stable layout again"
    );
}

/// gh#1345 third review: with `max_factor_bytes` set, a stable K_max over
/// the budget used to latch FERAL's refusal and end the solve in a hard
/// error, where the compact layout, under budget, solves. 100 dense
/// near-active rows put the stable layout's predicted peak at ~92 MB and the
/// compact one's at ~4.2 MB; the budget sits between.
#[test]
fn a_stable_k_max_over_the_byte_budget_falls_back_to_the_compact_one() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    pounce_feral::clear_budget_refusal();
    let cfg = pounce_feral::FeralConfig {
        max_factor_bytes: Some(16_000_000),
        ..Default::default()
    };
    let mut solver =
        ParametricActiveSetSolver::new(Box::new(FeralSolverInterface::with_config(cfg)));
    let sol = solver.solve(&qp, Some(&ws), &schur_opts());
    let refusal = pounce_feral::budget_refusal();
    pounce_feral::clear_budget_refusal();
    let sol = sol.expect("the compact layout is under budget");
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_eq!(
        refusal, None,
        "the stable attempt's refusal was left latched"
    );
    assert_same_point(&sol, &reference(&qp, &ws), "budget");
}

/// gh#1345 third review, found while measuring the budget case: the stable
/// layout carries every held inactive general row, with zero values, and
/// FERAL pays for their fill at every reset. With 100 dense near-active rows
/// its `nnz(L)` is ~11× the compact layout's and a solve was ~3× slower.
/// The fill check factors the compact layout once, compares, and gives the
/// stable one up: a compact probe, the stable attempt, then compact only,
/// in this solve and the next.
#[test]
fn a_stable_k_max_with_out_of_proportion_fill_is_given_up() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let opts = schur_opts();
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "fill refused");
    let pats = factored.lock().unwrap().clone();
    let stable: Vec<bool> = pats.iter().map(|p| is_stable_k_max(p, toy.n)).collect();
    assert!(stable.len() > 3);
    assert_eq!(
        &stable[..2],
        &[false, true],
        "probe, then the stable attempt"
    );
    assert!(
        stable[2..].iter().all(|&b| !b),
        "the stable layout was kept: {stable:?}"
    );

    let first = pats.len();
    let sol2 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    let pats = factored.lock().unwrap().clone();
    assert!(pats[first..].iter().all(|p| !is_stable_k_max(p, toy.n)));
}

/// The other branch of the fill check: one dense near-active row raises
/// `nnz(L)` ~1.1×, under `FILL_RATIO`, so the stable layout is kept after
/// the probe, and a second solve on the same solver, whose layout carries
/// the passed check, does not probe again.
#[test]
fn a_stable_k_max_with_modest_fill_is_kept_and_not_rechecked() {
    let toy = Toy::with_dense_rows(1);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let opts = schur_opts();
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "fill kept");
    let pats = factored.lock().unwrap().clone();
    assert!(!is_stable_k_max(&pats[0], toy.n), "no compact probe");
    assert!(
        pats[1..].iter().all(|p| is_stable_k_max(p, toy.n)),
        "the stable layout was given up"
    );

    let first = pats.len();
    let sol2 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    let pats = factored.lock().unwrap().clone();
    assert!(
        pats[first..].iter().all(|p| is_stable_k_max(p, toy.n)),
        "solve 2 probed the checked layout again"
    );
}

/// The branch review 4's change leaves to the compact layout: a stable K_max
/// whose inertia ladder is exhausted, gh#1083's explicit-zero hazard as it
/// showed (inertia control out to `δ = 1e14`). The backend reports
/// `WrongInertia` for an explicit-zero diagonal past `n` at every shift,
/// which no `H`-block shift removes. The reset falls back to the compact
/// layout after the ladder, gives the stable one up, and the solve, and the
/// next one on the same solver, finish compact.
#[test]
fn a_stable_k_max_whose_inertia_ladder_is_exhausted_falls_back_to_compact() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored, _) =
        recording_full(Some(toy.n), ESymSolverStatus::WrongInertia, false);
    let opts = schur_opts();
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "ladder exhausted");
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    let ladder = 1 + opts.inertia_max_shifts as usize;
    assert!(
        stable[..ladder].iter().all(|&b| b),
        "the ladder did not run on the stable layout: {stable:?}"
    );
    assert!(
        stable[ladder..].iter().all(|&b| !b),
        "the stable layout was not given up: {stable:?}"
    );

    let first = stable.len();
    solver.solve(&qp, Some(&ws), &opts).unwrap();
    let pats = factored.lock().unwrap().clone();
    assert!(pats[first..].iter().all(|p| !is_stable_k_max(p, toy.n)));
}

/// One solve's factorizations: how many, and how many symbolic analyses
/// they cost, counted as pattern switches (a factorization whose pattern
/// differs from the one before it, the first included). FERAL keeps one
/// symbolic analysis, so a switch is a fresh analysis.
fn count(pats: &[Pattern]) -> (usize, usize) {
    let switches = pats
        .iter()
        .enumerate()
        .filter(|&(i, p)| i == 0 || *p != pats[i - 1])
        .count();
    (pats.len(), switches)
}

fn solve_counted(qp: &QpProblem, ws: &QpWarmStart, hide_nnz: bool) -> (QpSolution, Vec<Pattern>) {
    let (mut solver, factored, _) = recording_full(None, ESymSolverStatus::Singular, hide_nnz);
    let sol = solver.solve(qp, Some(ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    let pats = factored.lock().unwrap().clone();
    (sol, pats)
}

/// gh#1345 review 5: factorizations and symbolic analyses per solve, this
/// branch against `main`'s layout, on each class a review round found a
/// cost in. `main`'s layout is the same solve on a backend that reports no
/// fill (`hide_nnz`): the stable layout is gated off there and the Schur
/// path builds `for_problem`'s K_max, `main`'s, through `main`'s reset
/// sequence. The bound: at most two factorizations and two symbolic
/// analyses more than `main` per solve (the fill check's compact probe and
/// the stable attempt, once; a refusal then leaves `main`'s sequence), where
/// a kept stable layout analyses once or twice against `main`'s once per
/// reset. The indefinite QP and the backend
/// without fill reports are gated off and must match `main` exactly.
#[test]
fn factorizations_per_solve_stay_within_two_of_mains_layout() {
    let mut indefinite = Toy::new();
    let mut hv = vec![2.0; indefinite.n];
    for r in 1500..1520 {
        hv[2 * r + 1] = -4.0;
    }
    indefinite.h.set_values(&hv);
    let cases: Vec<(&str, Toy, bool)> = vec![
        ("issue toy", Toy::new(), false),
        ("1 dense row", Toy::with_dense_rows(1), false),
        ("100 dense rows", Toy::with_dense_rows(100), false),
        ("rank-deficient", Toy::with_rows(true), false),
        ("rows entering", Toy::with_entering_rows(1, 20), false),
        ("rank-deficient, dense row", Toy::build(true, 1, 0), false),
        ("indefinite", indefinite, true),
    ];
    for (what, toy, gated_off) in &cases {
        let mut qp = toy.qp();
        if *gated_off {
            qp.hessian_inertia = HessianInertia::Indefinite;
        }
        let ws = toy.warm_start();
        let (sol_main, pats_main) = solve_counted(&qp, &ws, true);
        let (sol, pats) = solve_counted(&qp, &ws, false);
        assert_same_point(&sol, &sol_main, what);
        let (f_main, s_main) = count(&pats_main);
        let (f, s) = count(&pats);
        println!(
            "COUNT {what}: main layout {f_main} factorizations / {s_main} analyses, branch {f} / {s}"
        );
        if *gated_off {
            assert_eq!(pats, pats_main, "{what}: not main's layout");
        } else {
            assert!(
                f <= f_main + 2,
                "{what}: {f} factorizations, main's layout {f_main}"
            );
            assert!(
                s <= s_main + 2,
                "{what}: {s} symbolic analyses, main's layout {s_main}"
            );
        }
    }
    // A backend without fill reports, on the class that probes: gated off.
    let toy = Toy::with_dense_rows(1);
    let (qp, ws) = (toy.qp(), toy.warm_start());
    let (_, pats) = solve_counted(&qp, &ws, true);
    assert!(pats.iter().all(|p| !is_stable_k_max(p, toy.n)));
}

/// gh#1345 review 5: a reset that fails on both layouts — the stable ladder
/// exhausted, then the compact one — used to put the stable layout back for
/// the next reset, so every such reset paid two full ladders. The stable
/// layout is now given up for the rest of the pass. The working set has a
/// duplicated row, and the backend reports `WrongInertia` for the first
/// reset's two ladders, as a rank-deficient set can instead of `Singular`;
/// the caller's rank repair prunes the row and resets again, and that reset
/// and every one after it are on the compact layout.
#[test]
fn a_reset_failing_on_both_layouts_gives_the_stable_layout_up_for_the_pass() {
    let toy = Toy::with_rows(true);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let opts = schur_opts();
    let ladder = 1 + opts.inertia_max_shifts as usize;
    let window = 0..2 * ladder;
    let factored = Arc::new(Mutex::new(Vec::new()));
    let backend = Recording {
        inner: FeralSolverInterface::new(),
        current: (0, Vec::new(), Vec::new()),
        factored: Arc::clone(&factored),
        refuse_zero_diag: None,
        recheck: false,
        recheck_log: Arc::new(Mutex::new(Vec::new())),
        hide_nnz: false,
        refuse_as: ESymSolverStatus::Singular,
        fail_window: Some(window.clone()),
        values: None,
    };
    let mut solver = ParametricActiveSetSolver::new(Box::new(backend));
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "both layouts failed");
    // K_max factorizations only: the prune's rank probe factors its own
    // matrices. K_max grows to every bound slot once the stable layout is
    // given up (`main`'s layout, review 10), hence `>=`.
    let k_max_dim = (toy.n + toy.m + 30) as Index;
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.0 >= k_max_dim)
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    assert!(stable.len() > window.end, "{stable:?}");
    assert!(stable[..ladder].iter().all(|&b| b));
    assert!(
        stable[ladder..].iter().all(|&b| !b),
        "the stable layout came back after a reset failed on both: {stable:?}"
    );
}

/// A FERAL `Recording` that reports `WrongInertia` for the factorizations in
/// `window`, with its pattern and re-check logs.
fn recording_window(
    window: std::ops::Range<usize>,
) -> (ParametricActiveSetSolver, Log<Pattern>, Log<bool>) {
    let factored = Arc::new(Mutex::new(Vec::new()));
    let recheck_log = Arc::new(Mutex::new(Vec::new()));
    let backend = Recording {
        inner: FeralSolverInterface::new(),
        current: (0, Vec::new(), Vec::new()),
        factored: Arc::clone(&factored),
        refuse_zero_diag: None,
        recheck: false,
        recheck_log: Arc::clone(&recheck_log),
        hide_nnz: false,
        refuse_as: ESymSolverStatus::Singular,
        fail_window: Some(window),
        values: None,
    };
    (
        ParametricActiveSetSolver::new(Box::new(backend)),
        factored,
        recheck_log,
    )
}

/// gh#1345 review 6: the zero-pivot re-check covers the stable layout's
/// inertia-ladder rungs as well as its unshifted factorization. The rungs
/// refactor the same stable pattern under a cached scaling, so a spurious
/// zero pivot there is gh#1076's artefact as much as on the unshifted one.
/// The first factorization fails on inertia, so the first reset climbs the
/// ladder on the stable layout.
#[test]
fn the_zero_pivot_recheck_covers_the_stable_layouts_ladder_rungs() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored, recheck) = recording_window(0..1);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "ladder rung");
    let (pats, on) = (
        factored.lock().unwrap().clone(),
        recheck.lock().unwrap().clone(),
    );
    assert!(
        is_stable_k_max(&pats[0], toy.n) && is_stable_k_max(&pats[1], toy.n),
        "the first reset's ladder did not run on the stable layout"
    );
    for (k, (p, &b)) in pats.iter().zip(&on).enumerate() {
        assert_eq!(
            b,
            is_stable_k_max(p, toy.n),
            "factorization {k}: re-check {b}"
        );
    }
}

/// gh#1345 review 6: a fill refusal whose compact refactor fails (here its
/// whole ladder, by the backend) keeps the stable factor the reset already
/// reached instead of failing the reset: the probe is factorization 0, the
/// stable attempt 1, the compact ladder the window, and the stable layout is
/// refactored right after it. The refusal stands, so the next reset is
/// compact.
#[test]
fn a_fill_refusal_whose_compact_refactor_fails_keeps_the_stable_factor() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let opts = schur_opts();
    let ladder = 1 + opts.inertia_max_shifts as usize;
    let window = 2..2 + ladder;
    let (mut solver, factored, _) = recording_window(window.clone());
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "compact refactor failed");
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    assert!(stable.len() > window.end + 1, "{stable:?}");
    assert_eq!(
        &stable[..2],
        &[false, true],
        "probe, then the stable attempt"
    );
    assert!(stable[window.clone()].iter().all(|&b| !b), "{stable:?}");
    assert!(
        stable[window.end],
        "the stable factor was not kept: {stable:?}"
    );
    assert!(
        stable[window.end + 1..].iter().all(|&b| !b),
        "the refusal did not stand for later resets: {stable:?}"
    );
}

/// gh#1345 review 6: the layout a solver carries into its next solve is
/// matched on the QP's sparsity pattern, not its shape. A refusal on one QP
/// does not keep a same-shape QP with a different `A` pattern off the stable
/// layout.
#[test]
fn a_refusal_does_not_carry_to_a_same_shape_qp_with_another_pattern() {
    let first_toy = Toy::with_entering_rows(0, 1);
    let other_toy = Toy::with_dense_rows(1);
    assert_eq!(
        (first_toy.n, first_toy.m),
        (other_toy.n, other_toy.m),
        "the two QPs must share their shape"
    );
    let (mut solver, factored) = recording(Some(first_toy.n));
    let opts = schur_opts();

    let qp = first_toy.qp();
    let sol = solver
        .solve(&qp, Some(&first_toy.warm_start()), &opts)
        .unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    let pats = factored.lock().unwrap().clone();
    assert!(is_stable_k_max(&pats[0], first_toy.n), "no stable attempt");
    assert!(
        pats[1..].iter().all(|p| !is_stable_k_max(p, first_toy.n)),
        "the stable layout was not refused on the first QP"
    );
    let first = pats.len();

    let qp = other_toy.qp();
    let ws = other_toy.warm_start();
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "other pattern");
    let pats = factored.lock().unwrap().clone();
    assert!(
        pats[first..]
            .iter()
            .any(|p| is_stable_k_max(p, other_toy.n)),
        "the first QP's refusal kept the second off the stable layout"
    );
}

/// gh#1345 review 7: a stable K_max over the byte budget is refused for good
/// even when the compact retry's unshifted factorization fails and its
/// ladder has to factor it. Being over budget is the layout's property, not
/// the working set's, so neither a later reset of the pass nor the next
/// solve analyses the stable pattern again. The probe is factorization 0,
/// the over-budget stable attempt 1, and the backend fails the compact
/// retry at 2.
#[test]
fn an_over_budget_refusal_stands_when_the_compact_retry_needs_the_ladder() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    pounce_feral::clear_budget_refusal();
    let cfg = pounce_feral::FeralConfig {
        max_factor_bytes: Some(16_000_000),
        ..Default::default()
    };
    let factored = Arc::new(Mutex::new(Vec::new()));
    let backend = Recording {
        inner: FeralSolverInterface::with_config(cfg),
        current: (0, Vec::new(), Vec::new()),
        factored: Arc::clone(&factored),
        refuse_zero_diag: None,
        recheck: false,
        recheck_log: Arc::new(Mutex::new(Vec::new())),
        hide_nnz: false,
        refuse_as: ESymSolverStatus::Singular,
        fail_window: Some(2..3),
        values: None,
    };
    let mut solver = ParametricActiveSetSolver::new(Box::new(backend));
    let opts = schur_opts();
    let sol1 = solver.solve(&qp, Some(&ws), &opts);
    let sol2 = solver.solve(&qp, Some(&ws), &opts);
    let refusal = pounce_feral::budget_refusal();
    pounce_feral::clear_budget_refusal();
    let (sol1, sol2) = (sol1.unwrap(), sol2.unwrap());
    assert_eq!(refusal, None);
    assert_eq!(sol1.status, QpStatus::Optimal);
    assert_eq!(sol2.status, QpStatus::Optimal);
    assert_same_point(&sol1, &reference(&qp, &ws), "budget, ladder");
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    assert_eq!(&stable[..3], &[false, true, false], "{stable:?}");
    assert!(
        stable[2..].iter().all(|&b| !b),
        "the over-budget stable layout was tried again: {stable:?}"
    );
}

/// gh#1345 review 7: a reset that fails on both layouts ends the Schur pass
/// (a full-rank set, so the rank repair has nothing to prune), and its
/// refusal of the stable layout is saved all the same, though the layout
/// used to be saved only after a reset that succeeded. The next solve on
/// the solver starts compact instead of paying both ladders again.
#[test]
fn a_refusal_made_by_a_failing_reset_carries_into_the_next_solve() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let opts = schur_opts();
    let ladder = 1 + opts.inertia_max_shifts as usize;
    let (mut solver, factored, _) = recording_window(0..2 * ladder);
    // Whatever the first solve ends in (the backend's failures leave its
    // inertia unreadable, and the solve can end in that error), the reset
    // that failed refused the stable layout.
    let _ = solver.solve(&qp, Some(&ws), &opts);
    let first = factored.lock().unwrap().len();
    assert!(
        is_stable_k_max(&factored.lock().unwrap()[0], toy.n),
        "no stable attempt"
    );

    let sol2 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    assert_same_point(&sol2, &reference(&qp, &ws), "after a failed reset");
    let pats = factored.lock().unwrap().clone();
    assert!(pats.len() > first);
    assert!(
        pats[first..].iter().all(|p| !is_stable_k_max(p, toy.n)),
        "the next solve tried the stable layout again"
    );
}

/// gh#1345 review 8: the fill check's re-probe counts held rows that are
/// *inactive*, since active rows are in the compact layout too. Here 100
/// dense rows start active and drop a few per reset. The first check sees
/// one or a few inactive and passes; keyed on all held rows (100 from the
/// start) it never ran again, and the stable K_max carried every dropped
/// dense row to the end. Keyed on the inactive ones it re-probes as they
/// double, and gives the stable layout up.
#[test]
fn the_fill_check_reprobes_as_held_rows_go_inactive() {
    let toy = Toy::with_dropping_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let sol = solver.solve(&qp, Some(&ws), &schur_opts()).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "dropping dense rows");
    let k_max_dim = (toy.n + toy.m + 30) as Index;
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.0 >= k_max_dim)
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    assert!(stable.iter().any(|&b| b), "never stable: {stable:?}");
    assert!(
        !stable.last().unwrap(),
        "the stable layout kept the dropped dense rows to the end: {stable:?}"
    );
}

/// gh#1345 review 10: a refused stable layout means `main`'s layout. With
/// the stable layout refused at the first reset (a backend that will not
/// factor its explicit-zero diagonals), 400 far bounds then enter. Left
/// trimmed and growing, the refused layout paid a reset on a grown pattern
/// at each growth where `main` makes rank-2 updates. Now the reset after the
/// refusal lays out every bounded variable, and the next solve on the solver
/// starts from `main`'s layout: its factorizations and symbolic analyses are
/// `main`'s exactly, and the refusing solve's are within two of them.
#[test]
fn a_refused_layout_is_mains_when_far_bounds_enter() {
    let mut toy = Toy::new();
    // Solve 1: six waves of five far bounds, each wave's gradient half the
    // last, so the waves reach their bounds at separate steps (wave `k` at
    // step length `20 / g`) and none is near-active when the one before
    // enters: a trimmed, growing layout grows at each wave until its cap.
    for k in 0..6 {
        for i in 0..5 {
            toy.g[1001 + 2 * (5 * k + i)] = 1000.0 / f64::powi(2.0, k as i32);
        }
    }
    // Solve 2 pushes another 40 far bounds onto theirs, ones solve 1 never
    // touched: the gradient is not in the pattern fingerprint, so solve 2
    // starts from the layout solve 1 ended with.
    let mut g2 = toy.g.clone();
    for i in 0..30 {
        g2[1001 + 2 * i] = 0.0;
    }
    for i in 0..40 {
        g2[2001 + 2 * i] = 100.0;
    }
    let qp = toy.qp();
    let qp2 = QpProblem { g: &g2, ..toy.qp() };
    let ws = toy.warm_start();
    // Resets only every 200 updates, so a reset for growth is one that
    // would not have happened anyway.
    let opts = QpOptions {
        max_schur_updates_before_refactor: 200,
        ..schur_opts()
    };
    let per_solve = |hide_nnz: bool| {
        let (mut solver, factored, _) =
            recording_full(Some(toy.n), ESymSolverStatus::Singular, hide_nnz);
        let sol1 = solver.solve(&qp, Some(&ws), &opts).unwrap();
        let first = factored.lock().unwrap().len();
        let sol2 = solver.solve(&qp2, Some(&ws), &opts).unwrap();
        let pats = factored.lock().unwrap().clone();
        assert_eq!(sol1.status, QpStatus::Optimal);
        assert_eq!(sol2.status, QpStatus::Optimal);
        assert_same_point(&sol2, &reference(&qp2, &ws), "solve 2");
        (
            count(&pats[..first]),
            count(&pats[first..]),
            pats[0].clone(),
        )
    };
    let (main1, main2, _) = per_solve(true);
    let (got1, got2, p0) = per_solve(false);
    assert!(is_stable_k_max(&p0, toy.n), "no stable attempt to refuse");
    assert_eq!(got2, main2, "after a refusal the next solve is not main's");
    assert!(
        got1.0 <= main1.0 + 2 && got1.1 <= main1.1 + 2,
        "refusing solve {got1:?} against main's {main1:?}"
    );
}

/// gh#1345 review 12: the other branch of the fill fallback. The compact
/// refactor fails (the window over its ladder) and the stable refactor of
/// the matrix that just factored fails too (one factorization more in the
/// window). The reset ends with the compact ladder's error and the stable
/// layout off. The backend's failures leave its inertia unreadable, so the
/// solve may end in that error; the refusal stands either way, and the next
/// solve on the solver factors no stable K_max and reaches the reference
/// point. (The `stable` flag the fix clears is also cleared by the next
/// reset's refusal check, so this pins the outcome, not the flag.)
#[test]
fn a_fill_fallback_whose_stable_refactor_fails_too_leaves_the_layout_off() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let opts = schur_opts();
    let ladder = 1 + opts.inertia_max_shifts as usize;
    let window = 2..3 + ladder;
    let (mut solver, factored, _) = recording_window(window.clone());
    let _ = solver.solve(&qp, Some(&ws), &opts);
    let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol.status, QpStatus::Optimal);
    assert_same_point(&sol, &reference(&qp, &ws), "after both refactors failed");
    let stable: Vec<bool> = factored
        .lock()
        .unwrap()
        .iter()
        .map(|p| is_stable_k_max(p, toy.n))
        .collect();
    assert!(stable.len() > window.end, "{stable:?}");
    assert_eq!(
        &stable[..2],
        &[false, true],
        "probe, then the stable attempt"
    );
    assert!(stable[window.end - 1], "no stable refactor: {stable:?}");
    assert!(
        stable[window.end..].iter().all(|&b| !b),
        "the stable layout came back after the refusal: {stable:?}"
    );
}

/// gh#1345 review 13: a pass that turns the stable layout off without
/// refusing it (here the fill probe fails: the backend fails factorization
/// 0) moves to `main`'s layout, every bound slot, from its next reset. The
/// layout it hands on keeps the trimmed bound slots it had before that, so
/// the next solve starts stable over the 30 near-active bounds, not over
/// all 4000.
#[test]
fn a_pass_with_the_stable_layout_off_hands_on_the_trimmed_bound_slots() {
    let toy = Toy::with_dense_rows(100);
    let qp = toy.qp();
    let ws = toy.warm_start();
    let opts = schur_opts();
    let (mut solver, factored, _) = recording_window(0..1);
    let sol1 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol1.status, QpStatus::Optimal);
    let first = factored.lock().unwrap().len();
    let trimmed = (toy.n + toy.m + 30) as Index;
    assert!(
        factored.lock().unwrap()[1..first]
            .iter()
            .any(|p| p.0 > trimmed),
        "solve 1 never switched to main's layout"
    );

    let sol2 = solver.solve(&qp, Some(&ws), &opts).unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    assert_same_point(&sol2, &reference(&qp, &ws), "solve 2");
    let pats = factored.lock().unwrap().clone();
    let k_max: Vec<&Pattern> = pats[first..].iter().filter(|p| p.0 >= trimmed).collect();
    assert_eq!(
        k_max[0].0, trimmed,
        "solve 2 did not start from the trimmed bound slots"
    );
}

/// gh#1354: `QpOptions::schur_stable_indefinite` lifts the PSD gate. On the
/// indefinite toy of `factorizations_per_solve_stay_within_two_of_mains_layout`
/// — the case review 5 gated off — the option off must still be `main`'s
/// layout exactly, and on it must reach the same point on the stable layout
/// with fewer symbolic analyses than `main`'s, which is what the option is
/// for: under a METIS ordering each analysis is most of a factorization.
/// Measured: `main`'s layout 67 factorizations / 21 analyses, option on
/// 75 / 3 — the eight extra factorizations review 5 gated it off for.
#[test]
fn the_indefinite_opt_in_keeps_the_stable_layout_and_saves_analyses() {
    let mut toy = Toy::new();
    let mut hv = vec![2.0; toy.n];
    for r in 1500..1520 {
        hv[2 * r + 1] = -4.0;
    }
    toy.h.set_values(&hv);
    let mut qp = toy.qp();
    qp.hessian_inertia = HessianInertia::Indefinite;
    let ws = toy.warm_start();

    let solve = |hide_nnz: bool, allow: bool| {
        let (mut solver, factored, _) = recording_full(None, ESymSolverStatus::Singular, hide_nnz);
        let opts = QpOptions {
            schur_stable_indefinite: allow,
            ..schur_opts()
        };
        let sol = solver.solve(&qp, Some(&ws), &opts).unwrap();
        assert_eq!(sol.status, QpStatus::Optimal);
        let pats = factored.lock().unwrap().clone();
        (sol, pats)
    };

    let (sol_main, pats_main) = solve(true, false);
    let (sol_off, pats_off) = solve(false, false);
    let (sol_on, pats_on) = solve(false, true);

    // Off by default: the gate holds, `main`'s layout factorization for
    // factorization.
    assert!(!QpOptions::default().schur_stable_indefinite);
    assert_eq!(pats_off, pats_main, "option off: not main's layout");
    assert_same_point(&sol_off, &sol_main, "option off");

    // On: the stable layout, the same answer, fewer analyses.
    assert_same_point(&sol_on, &sol_main, "option on");
    assert_same_point(&sol_on, &reference(&qp, &ws), "option on vs refactor path");
    assert!(
        pats_on.iter().any(|p| is_stable_k_max(p, toy.n)),
        "option on never factored the stable layout"
    );
    let (f_main, s_main) = count(&pats_main);
    let (f_on, s_on) = count(&pats_on);
    println!(
        "COUNT indefinite opt-in: main layout {f_main} factorizations / {s_main} analyses, \
         option on {f_on} / {s_on}"
    );
    assert!(
        s_on < s_main,
        "option on: {s_on} symbolic analyses, main's layout {s_main}"
    );

    // A backend that cannot report fill stays on `main`'s layout either way.
    let (_, pats_hidden) = solve(true, true);
    assert_eq!(pats_hidden, pats_main, "no fill reports: not main's layout");
}

/// gh#1360: a warm start from a working set pins its point on the stable
/// K_max the Schur pass is about to factor, when the solver kept a layout of
/// this QP's shape from an earlier pass. The pin used to factor the compact
/// active-set KKT, so every such solve alternated two patterns, and FERAL,
/// keeping one analysis, re-analysed at each: on crossover's step 4 under
/// METIS, most of the cost of a large step QP. The first solve has no layout
/// to pin on and pins compact as before.
#[test]
fn a_warm_pin_shares_the_stable_layouts_pattern() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored) = recording(None);
    let opts = schur_opts();

    let sol1 = solver
        .solve_with_working_set(&qp, &ws.working, &opts)
        .unwrap();
    assert_eq!(sol1.status, QpStatus::Optimal);
    assert_same_point(&sol1, &reference(&qp, &ws), "solve 1");
    let first = factored.lock().unwrap().len();
    let k_max = factored.lock().unwrap()[first - 1].clone();
    assert!(
        is_stable_k_max(&k_max, toy.n),
        "solve 1 ended off the stable layout"
    );

    // Solve 2: a perturbed gradient, warm-started from solve 1's working set.
    let mut g2 = toy.g.clone();
    g2[0] = -10.5;
    let qp2 = QpProblem { g: &g2, ..qp };
    let sol2 = solver
        .solve_with_working_set(&qp2, &sol1.working, &opts)
        .unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    let ws2 = QpWarmStart {
        x: sol1.x.clone(),
        lambda_g: sol1.lambda_g.clone(),
        lambda_x: sol1.lambda_x.clone(),
        working: sol1.working.clone(),
    };
    assert_same_point(&sol2, &reference(&qp2, &ws2), "solve 2");

    let pats = factored.lock().unwrap().clone();
    assert!(pats.len() > first, "solve 2 factored nothing");
    for (k, p) in pats[first..].iter().enumerate() {
        assert!(
            p == &k_max,
            "solve 2, factorization {k}: not solve 1's stable K_max (dim {} vs {}), \
             so the pin and the pass analysed two patterns",
            p.0,
            k_max.0
        );
    }
}

/// A [`recording`] backend that also logs each factorization's values.
fn recording_values() -> (ParametricActiveSetSolver, Log<Pattern>, Log<Vec<u64>>) {
    let factored = Arc::new(Mutex::new(Vec::new()));
    let values = Arc::new(Mutex::new(Vec::new()));
    let backend = Recording {
        inner: FeralSolverInterface::new(),
        current: (0, Vec::new(), Vec::new()),
        factored: Arc::clone(&factored),
        refuse_zero_diag: None,
        recheck: false,
        recheck_log: Arc::new(Mutex::new(Vec::new())),
        hide_nnz: false,
        refuse_as: ESymSolverStatus::Singular,
        fail_window: None,
        values: Some(Arc::clone(&values)),
    };
    (
        ParametricActiveSetSolver::new(Box::new(backend)),
        factored,
        values,
    )
}

/// gh#1360: a warm start pinned on the stable K_max leaves that factor in
/// the linear solver, and the Schur pass's first reset factors the same
/// matrix when the pin kept its working set. That reset reuses the pin's
/// factor instead of computing it again, so no two consecutive
/// factorizations of the warm solve are of the same matrix, and the answer
/// is the reference's.
#[test]
fn the_first_reset_reuses_the_pins_factor() {
    let toy = Toy::new();
    let qp = toy.qp();
    let ws = toy.warm_start();
    let (mut solver, factored, values) = recording_values();
    let opts = schur_opts();

    let sol1 = solver
        .solve_with_working_set(&qp, &ws.working, &opts)
        .unwrap();
    assert_eq!(sol1.status, QpStatus::Optimal);
    let first = factored.lock().unwrap().len();

    let mut g2 = toy.g.clone();
    g2[0] = -10.5;
    let qp2 = QpProblem { g: &g2, ..qp };
    let sol2 = solver
        .solve_with_working_set(&qp2, &sol1.working, &opts)
        .unwrap();
    assert_eq!(sol2.status, QpStatus::Optimal);
    let ws2 = QpWarmStart {
        x: sol1.x.clone(),
        lambda_g: sol1.lambda_g.clone(),
        lambda_x: sol1.lambda_x.clone(),
        working: sol1.working.clone(),
    };
    assert_same_point(&sol2, &reference(&qp2, &ws2), "solve 2");

    let pats = factored.lock().unwrap().clone();
    let vals = values.lock().unwrap().clone();
    assert_eq!(pats.len(), vals.len());
    assert!(pats.len() > first, "solve 2 factored nothing");
    for k in first + 1..pats.len() {
        assert!(
            !(pats[k] == pats[k - 1] && vals[k] == vals[k - 1]),
            "solve 2 factored the same matrix twice in a row (factorizations {} and {})",
            k - 1 - first,
            k - first
        );
    }
}
