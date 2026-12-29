//! The QP solver one SQP run or crossover attempt solves its step QPs on.

use pounce_qp::{
    ParametricActiveSetSolver, QpError, QpOptions, QpProblem, QpReduction, QpSolution, QpSolver,
    QpSolverDiagnostics, QpWarmStart, WorkingSet,
};

use crate::sqp::qp_presolve::{PresolvePlan, QpPresolve};

/// A [`QpSolver`], POUNCE's own or a provider's
/// ([`crate::linear_solver_provider::LinearSolverProvider::qp_solver`]), and
/// the presolve plan that goes with the QPs it has solved.
///
/// The SQP indexes a returned solution with the QP's dimensions, so every
/// solve checks them here: a provider's mistake is a [`QpError`], not a panic.
pub(crate) struct StepQpSolver {
    solver: Box<dyn QpSolver>,
    /// The `sqp_qp_presolve` elimination plan of the last reduction whose
    /// solve was kept (gh#1345 P5). Consecutive step QPs, solved on one
    /// solver, replay it and so reduce to the same variables and rows.
    plan: Option<PresolvePlan>,
    /// Not POUNCE's own solver. Crossover does not accept an attempt in which
    /// such a solver solved nothing.
    supplied: bool,
}

/// A solver from outside: a provider's, or an embedder's.
impl From<Box<dyn QpSolver>> for StepQpSolver {
    fn from(solver: Box<dyn QpSolver>) -> Self {
        Self {
            solver,
            plan: None,
            supplied: true,
        }
    }
}

impl From<ParametricActiveSetSolver> for StepQpSolver {
    fn from(solver: ParametricActiveSetSolver) -> Self {
        Self {
            solver: Box::new(solver),
            plan: None,
            supplied: false,
        }
    }
}

impl StepQpSolver {
    pub(crate) fn solve(
        &mut self,
        qp: &QpProblem,
        ws: Option<&QpWarmStart>,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.solver
            .solve(qp, ws, opts)
            .and_then(|s| fits(qp, &s).map(|()| s))
    }

    pub(crate) fn solve_with_working_set(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Result<QpSolution, QpError> {
        self.solver
            .solve_with_working_set(qp, working, opts)
            .and_then(|s| fits(qp, &s).map(|()| s))
    }

    pub(crate) fn solve_with_working_set_if_feasible(
        &mut self,
        qp: &QpProblem,
        working: &WorkingSet,
        opts: &QpOptions,
    ) -> Result<Option<QpSolution>, QpError> {
        let sol = self
            .solver
            .solve_with_working_set_if_feasible(qp, working, opts)?;
        if let Some(s) = &sol {
            fits(qp, s)?;
        }
        Ok(sol)
    }

    /// Whether this is someone else's solver rather than POUNCE's own.
    pub(crate) fn is_supplied(&self) -> bool {
        self.supplied
    }

    pub(crate) fn handles_cold_start(&self) -> bool {
        self.solver.handles_cold_start()
    }

    pub(crate) fn diagnostics(&self) -> QpSolverDiagnostics {
        self.solver.diagnostics()
    }

    pub(crate) fn forget_matrices(&mut self) {
        self.solver.forget_matrices();
    }

    /// Offer the solver the reduction `pre`; see [`QpSolver::begin_presolved`].
    pub(crate) fn begin_presolved(&mut self, pre: &QpPresolve) -> bool {
        let var_map = pre.var_map();
        let taken = self.solver.begin_presolved(&QpReduction::new(
            &var_map,
            pre.survivors(),
            pre.kept_rows(),
            pre.n_rows(),
        ));
        if !taken {
            tracing::debug!(target: "pounce::sqp::qp",
                "the QP solver declined the presolved QP; solving it unreduced");
        }
        taken
    }

    pub(crate) fn end_presolved(&mut self) {
        self.solver.end_presolved();
    }

    pub(crate) fn presolve_plan(&self) -> Option<&PresolvePlan> {
        self.plan.as_ref()
    }

    pub(crate) fn set_presolve_plan(&mut self, plan: Option<PresolvePlan>) {
        self.plan = plan;
    }
}

/// Whether `sol` has the dimensions of `qp`.
fn fits(qp: &QpProblem, sol: &QpSolution) -> Result<(), QpError> {
    let (n, m) = (qp.n, qp.m);
    if sol.x.len() != n
        || sol.lambda_x.len() != n
        || sol.lambda_g.len() != m
        || sol.unbounded_ray.as_ref().is_some_and(|d| d.len() != n)
    {
        return Err(QpError::DimensionMismatch(format!(
            "the QP solver returned x, lambda_x and lambda_g of length {}, {} and {} for a QP \
             with n = {n} and m = {m}",
            sol.x.len(),
            sol.lambda_x.len(),
            sol.lambda_g.len(),
        )));
    }
    sol.working.validate_dims(n, m).map_err(|e| {
        QpError::DimensionMismatch(format!("the QP solver returned a working set: {e}"))
    })
}
