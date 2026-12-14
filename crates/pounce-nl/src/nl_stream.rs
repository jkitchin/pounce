//! [`NlTnlpBuilder`]: build an [`NlTnlp`] from expression rows a chunk at a
//! time, taping each chunk as it arrives so its trees can be freed at once
//! (gh#1261; design in `dev-notes/streaming-taping-design.md`).
//!
//! A child module of `nl_reader`, so it fills the same private parts
//! [`NlTnlp::build`] does and hands them to the same [`NlTnlp::assemble`].

use super::*;
use crate::nl_lowered::{LoweredSummands, Replay};

/// Builds the [`NlTnlp`] that [`NlProblem::from_expressions`] (with every
/// row's linear part set and `frontend_dag` on, as `pounce-py` builds it),
/// [`NlTnlp::try_new`] and then [`NlTnlp::drop_expression_trees`] would,
/// without ever holding every row's tree.
///
/// Each [`Self::add_rows`] checks its chunk in full, then recognizes its
/// quadratic and folded-linear rows, lowers the rest into the tree-free form
/// of `crate::nl_lowered`, takes their Jacobian columns and Hessian pairs,
/// and replaces each tree by its [`NlBody::Taped`] summary. The caller's rows
/// are consumed and freed before it returns. [`Self::finish`] adds the
/// objective, decides the shared-CSE hybrid tape's promotion and gates over
/// the whole model, and lays out the flat tapes.
///
/// Every tape, table and evaluated number is the one-call build's, bit for
/// bit, wherever the chunks fall, with one exception: a quadratic form's
/// *id* (its place in the store). The one-call build pushes the objective's
/// form first, and this builder pushes it last, because the objective comes
/// last. Forms are evaluated by role, never by id, so nothing computed moves.
///
/// Like `keep_expressions=False`, the result holds no tree: `con_expr` /
/// `obj_expr` panic, and rebuilding an `NlTnlp` from its problem is refused.
///
/// Lowering recurses as deep as a row's tree, as taping does: a caller with
/// deep rows runs it on a stack sized for them (pounce#472).
pub struct NlTnlpBuilder {
    n: usize,
    x_l: Vec<Number>,
    x_u: Vec<Number>,
    x0: Vec<Number>,
    var_names: Vec<String>,
    g_l: Vec<Number>,
    g_u: Vec<Number>,
    /// `None` until the first non-empty chunk says whether it has names.
    with_names: Option<bool>,
    con_names: Vec<String>,
    con_linear: Vec<Vec<(usize, Number)>>,
    /// Every row's body, its tree already replaced by its summary.
    con_nonlinear: Vec<NlBody>,
    use_quadratic: bool,
    hybrid: HybridPolicy,
    quad: QuadraticStructure,
    /// One entry per row; handed on empty when no row was folded, as
    /// `NlTnlp::build` leaves it.
    lin_folded: Vec<bool>,
    any_folded: bool,
    low: LoweredSummands,
    /// Summand range of each row, `m + 1` entries.
    row_start: Vec<usize>,
    tape_pairs: Vec<(usize, usize)>,
    pairs_deduped: usize,
    max_tape_n: usize,
    flat_ops: usize,
    jac_cols: JacCols,
    jac_nnz: usize,
    /// Scratch kept across chunks, never handed on (gh#1356). `rp` holds two
    /// `u32` per body *in the whole model*, not in the chunk: made afresh
    /// per chunk, it was allocated, zeroed and freed once per `add_rows`, an
    /// `O(bodies)` cost per chunk, and past 32768 bodies a large block
    /// allocated and freed per chunk
    /// (`tests/issue1356_builder_large_frees.rs`).
    rp: Replay,
    scratch: Vec<TapeOp>,
    cols: Vec<usize>,
}

impl NlTnlpBuilder {
    /// A builder over `n` variables with the given bounds and start, each of
    /// length `n` (`±1e19` or `±inf` for "unbounded"). `var_names` is empty
    /// or of length `n`.
    pub fn new(
        x_l: Vec<Number>,
        x_u: Vec<Number>,
        x0: Vec<Number>,
        var_names: Vec<String>,
    ) -> Result<Self, String> {
        Self::with_policy(
            x_l,
            x_u,
            x0,
            var_names,
            std::env::var("POUNCE_DBG_NO_QUAD").is_err(),
            HybridPolicy::WhenUsed,
        )
    }

    /// [`Self::new`] with the knobs `NlTnlp::build` takes as arguments.
    pub(super) fn with_policy(
        x_l: Vec<Number>,
        x_u: Vec<Number>,
        x0: Vec<Number>,
        var_names: Vec<String>,
        use_quadratic: bool,
        hybrid: HybridPolicy,
    ) -> Result<Self, String> {
        let n = x_l.len();
        let check = |name: &str, got: usize| -> Result<(), String> {
            if got == n {
                Ok(())
            } else {
                Err(format!(
                    "NlTnlpBuilder: {name} has length {got}, expected {n}"
                ))
            }
        };
        check("x_u", x_u.len())?;
        check("x0", x0.len())?;
        if !var_names.is_empty() {
            check("var_names", var_names.len())?;
        }
        // The screen `from_expressions` applies (gh #847).
        let (mut x_l, mut x_u) = (x_l, x_u);
        for (i, v) in x_l.iter_mut().enumerate() {
            *v = finite_bound_or_err(&format!("x_l[{i}]"), *v, true)
                .map_err(|e| format!("NlTnlpBuilder: {e}"))?;
        }
        for (i, v) in x_u.iter_mut().enumerate() {
            *v = finite_bound_or_err(&format!("x_u[{i}]"), *v, false)
                .map_err(|e| format!("NlTnlpBuilder: {e}"))?;
        }
        for (i, v) in x0.iter().enumerate() {
            finite_or_err(&format!("x0[{i}]"), *v).map_err(|e| format!("NlTnlpBuilder: {e}"))?;
        }
        Ok(NlTnlpBuilder {
            n,
            x_l,
            x_u,
            x0,
            var_names,
            g_l: Vec::new(),
            g_u: Vec::new(),
            with_names: None,
            con_names: Vec::new(),
            con_linear: Vec::new(),
            con_nonlinear: Vec::new(),
            use_quadratic,
            hybrid,
            quad: QuadraticStructure::new(0),
            lin_folded: Vec::new(),
            any_folded: false,
            low: LoweredSummands::default(),
            row_start: vec![0],
            tape_pairs: Vec::new(),
            pairs_deduped: 0,
            max_tape_n: 0,
            flat_ops: 0,
            jac_cols: JacCols::default(),
            jac_nnz: 0,
            rp: Replay::default(),
            scratch: Vec::new(),
            cols: Vec::new(),
        })
    }

    /// Rows added so far.
    pub fn m(&self) -> usize {
        self.g_l.len()
    }

    /// Check a chunk as [`Self::add_rows`] would, without adding it: the
    /// lengths, every linear index and coefficient, the names rule, the
    /// bounds, and every row's variable indices.
    pub fn check_rows(
        &self,
        rows: &[Expr],
        g_l: &[Number],
        g_u: &[Number],
        con_linear: Option<&[Vec<(usize, Number)>]>,
        con_names: Option<&[String]>,
    ) -> Result<(), String> {
        let k = rows.len();
        let first = self.m();
        let ctx = "NlTnlpBuilder::add_rows";
        let check = |name: &str, got: usize| -> Result<(), String> {
            if got == k {
                Ok(())
            } else {
                Err(format!("{ctx}: {name} has length {got}, expected {k}"))
            }
        };
        check("g_l", g_l.len())?;
        check("g_u", g_u.len())?;
        if let Some(lin) = con_linear {
            check("con_linear", lin.len())?;
            for (i, row) in lin.iter().enumerate() {
                for &(j, c) in row {
                    if j >= self.n {
                        return Err(format!(
                            "{ctx}: con_linear of constraint {} uses variable {j}, \
                             but n = {}",
                            first + i,
                            self.n
                        ));
                    }
                    finite_or_err(&format!("con_linear[{}] coefficient", first + i), c)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
            }
        }
        if let Some(names) = con_names {
            check("con_names", names.len())?;
        }
        if k == 0 {
            return Ok(());
        }
        if self.with_names.is_some_and(|w| w != con_names.is_some()) {
            return Err(format!(
                "{ctx}: con_names must be given for every chunk or for none"
            ));
        }
        for (i, v) in g_l.iter().enumerate() {
            finite_bound_or_err(&format!("g_l[{}]", first + i), *v, true)
                .map_err(|e| format!("{ctx}: {e}"))?;
        }
        for (i, v) in g_u.iter().enumerate() {
            finite_bound_or_err(&format!("g_u[{}]", first + i), *v, false)
                .map_err(|e| format!("{ctx}: {e}"))?;
        }
        let mut seen: std::collections::HashSet<*const Expr> = std::collections::HashSet::new();
        for (i, row) in rows.iter().enumerate() {
            validate_expr(row, self.n, &mut seen)
                .map_err(|e| format!("{ctx}: constraint {} {e}", first + i))?;
        }
        Ok(())
    }

    /// Append a chunk of rows: row `i` is `g_l[i] <= rows[i](x) +
    /// sum(c * x[j] for (j, c) in con_linear[i]) <= g_u[i]`. `con_linear`,
    /// if given, has one entry per row; `con_names` must be given for every
    /// chunk or for none.
    ///
    /// The chunk is checked in full before anything is stored, so a refused
    /// chunk leaves the builder as it was. On success the rows are taped and
    /// their trees freed before this returns.
    pub fn add_rows(
        &mut self,
        rows: Vec<Expr>,
        g_l: Vec<Number>,
        g_u: Vec<Number>,
        con_linear: Option<Vec<Vec<(usize, Number)>>>,
        con_names: Option<Vec<String>>,
    ) -> Result<(), String> {
        self.check_rows(
            &rows,
            &g_l,
            &g_u,
            con_linear.as_deref(),
            con_names.as_deref(),
        )?;
        let k = rows.len();
        if k == 0 {
            return Ok(());
        }
        let first = self.m();

        // Checked: from here nothing fails.
        let bound = |v: Number, lower: bool| {
            finite_bound_or_err("", v, lower).expect("checked by check_rows")
        };
        let g_l = g_l.into_iter().map(|v| bound(v, true));
        let g_u = g_u.into_iter().map(|v| bound(v, false));
        self.with_names = Some(con_names.is_some());
        self.con_names.extend(con_names.unwrap_or_default());
        self.g_l.extend(g_l);
        self.g_u.extend(g_u);
        let linear = con_linear.unwrap_or_else(|| vec![Vec::new(); k]);
        let mut bodies: Vec<NlBody> = rows.into_iter().map(NlBody::Tree).collect();

        // Constant-structure forms first, row by row, as `NlTnlp::build`.
        self.quad.add_rows(k);
        self.lin_folded.resize(first + k, false);
        if self.use_quadratic {
            for (i, body) in bodies.iter().enumerate() {
                let r = first + i;
                if let Some(f) = fold_frontend_linear_row(&mut self.quad, true, body, &linear[i]) {
                    self.quad.assign_row(r, f);
                    self.lin_folded[r] = true;
                    self.any_folded = true;
                } else if let Some(f) = push_body_form(&mut self.quad, body) {
                    self.quad.assign_row(r, f);
                }
            }
        }

        // Every other row's summands, lowered. `split_body` with the
        // frontend split, as `assemble_problem` sets `frontend_dag`.
        let mut roots: Vec<ScaledExpr<'_>> = Vec::new();
        let mut starts: Vec<usize> = Vec::with_capacity(k + 1);
        for (i, body) in bodies.iter().enumerate() {
            starts.push(roots.len());
            if self.quad.row_form(first + i).is_none() {
                let tree = body.tree().expect("a body added here is a tree");
                split_body(tree, true, &mut roots);
            }
        }
        starts.push(roots.len());
        let base = self.low.n_summands();
        self.low.add_chunk(&roots);
        drop(roots);

        // Each row's Jacobian columns and every summand's Hessian pairs, off
        // its flat tape, as `NlTnlp::build`'s row loop takes them.
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut rp = std::mem::take(&mut self.rp);
        let mut cols = std::mem::take(&mut self.cols);
        for i in 0..k {
            let r = first + i;
            cols.clear();
            for si in base + starts[i]..base + starts[i + 1] {
                self.low.flat_tape_into(si, &mut scratch, &mut rp);
                let t = TapeRef { ops: &scratch };
                self.flat_ops += t.ops.len();
                self.max_tape_n = self.max_tape_n.max(t.ops.len());
                push_pairs(
                    &mut self.tape_pairs,
                    &mut self.pairs_deduped,
                    t.hessian_sparsity(),
                );
                cols.extend(t.variables());
            }
            if let Some(f) = self.quad.row_form(r) {
                cols.extend(self.quad.gradient_support(f).iter().map(|&v| v as usize));
            }
            if !self.lin_folded[r] {
                cols.extend(linear[i].iter().map(|(v, _)| *v));
            }
            cols.sort_unstable();
            cols.dedup();
            self.jac_nnz += cols.len();
            self.jac_cols.push_row(&cols);
            self.row_start.push(base + starts[i + 1]);
        }
        (self.scratch, self.rp, self.cols) = (scratch, rp, cols);

        // The trees go now, each replaced by what the evaluator still asks
        // of it, as `drop_expression_trees` does after a one-call build.
        for body in &mut bodies {
            drop(body.forget_tree());
        }
        self.con_nonlinear.extend(bodies);
        self.con_linear.extend(linear);
        Ok(())
    }

    /// Check an objective and constant before [`Self::finish`] consumes the
    /// builder, so a bad one can be fixed and retried.
    pub fn check_objective(&self, objective: &Expr, obj_constant: Number) -> Result<(), String> {
        finite_or_err("obj_constant", obj_constant)
            .map_err(|e| format!("NlTnlpBuilder::finish: {e}"))?;
        validate_expr(objective, self.n, &mut std::collections::HashSet::new())
            .map_err(|e| format!("NlTnlpBuilder::finish: objective {e}"))
    }

    /// Add the objective and build. `minimize = false` maximizes, as
    /// [`NlProblemParts::minimize`].
    pub fn finish(
        self,
        objective: Expr,
        minimize: bool,
        obj_constant: Number,
    ) -> Result<NlTnlp, String> {
        self.check_objective(&objective, obj_constant)?;
        let NlTnlpBuilder {
            n,
            x_l,
            x_u,
            x0,
            var_names,
            g_l,
            g_u,
            with_names: _,
            con_names,
            con_linear,
            con_nonlinear,
            use_quadratic,
            hybrid,
            mut quad,
            lin_folded,
            any_folded,
            low,
            row_start,
            mut tape_pairs,
            mut pairs_deduped,
            mut max_tape_n,
            flat_ops,
            mut jac_cols,
            jac_nnz,
            rp: _,
            scratch: _,
            cols: _,
        } = self;
        let m = g_l.len();
        // Grown a chunk at a time, so up to twice their length; the one-call
        // build collects each at its exact size, and the problem keeps them.
        let (mut g_l, mut g_u, mut con_names) = (g_l, g_u, con_names);
        let (mut con_linear, mut con_nonlinear) = (con_linear, con_nonlinear);
        let (mut row_start, mut lin_folded) = (row_start, lin_folded);
        g_l.shrink_to_fit();
        g_u.shrink_to_fit();
        con_names.shrink_to_fit();
        con_linear.shrink_to_fit();
        con_nonlinear.shrink_to_fit();
        row_start.shrink_to_fit();
        lin_folded.shrink_to_fit();

        let mut obj_body = NlBody::Tree(objective);
        if use_quadratic {
            if let Some(f) = push_body_form(&mut quad, &obj_body) {
                quad.assign_objective(f);
            }
        }
        let obj_tapes: Vec<Tape> = if quad.objective_form().is_some() {
            Vec::new()
        } else {
            let tree = obj_body.tree().expect("the objective is a tree");
            let mut summands = Vec::new();
            split_body(tree, true, &mut summands);
            let resolver = super::super::nl_external::ExternalResolver::default();
            summands
                .into_iter()
                .map(|s| Tape::build_scaled(s, &resolver))
                .collect()
        };
        for t in &obj_tapes {
            push_pairs(&mut tape_pairs, &mut pairs_deduped, t.hessian_sparsity());
            max_tape_n = max_tape_n.max(t.ops.len());
        }
        drop(obj_body.forget_tree());

        // The hybrid tape's promotion and gates, over every row: what
        // `NlTnlp::build` decides from the trees, decided from the form.
        let promoted = low.promoted();
        let hybrid_counts = if hybrid == HybridPolicy::Off
            || std::env::var("POUNCE_DBG_NO_HYBRID").is_ok()
            || !low.hybrid_supported()
        {
            None
        } else {
            Some(low.op_counts(&promoted)).filter(|c| c.prelude > 0)
        };
        if let Some(counts) = hybrid_counts {
            debug_assert_eq!(
                counts.flat, flat_ops,
                "the lowered form's op counts disagree with the flat tapes it built"
            );
        }
        let shared_ops = hybrid_counts.map_or(0, |c| c.prelude + c.local);
        let force_hess = std::env::var("POUNCE_DBG_FORCE_HYBRID_HESS").is_ok();
        let jac_gate =
            |flat: usize| flat as f64 >= HYBRID_JAC_MIN_OP_RATIO * shared_ops.max(1) as f64;
        let hess_gate = |flat: usize| {
            force_hess || flat as f64 >= HYBRID_HESS_MIN_OP_RATIO * shared_ops.max(1) as f64
        };
        let (use_for_jac, use_for_hess) =
            hybrid_counts.map_or((false, false), |c| (jac_gate(c.flat), hess_gate(c.flat)));
        let dropped_hybrid = hybrid_counts
            .filter(|_| hybrid == HybridPolicy::WhenUsed && !use_for_jac && !use_for_hess);
        let hybrid_tape = match hybrid_counts {
            Some(counts) if dropped_hybrid.is_none() => {
                let tape = low.hybrid_tape(&promoted);
                debug_assert_eq!(
                    (
                        tape.flat_op_count(),
                        tape.n_prelude_ops(),
                        tape.total_local_ops()
                    ),
                    (counts.flat, counts.prelude, counts.local),
                    "the lowered form's op counts disagree with the hybrid tape"
                );
                Some(tape)
            }
            _ => None,
        };
        drop(promoted);
        let con_flat = !(hybrid_tape.is_some() && use_for_jac && use_for_hess);
        let n_con_summands = low.n_summands();
        let con_tapes = if con_flat {
            low.into_flat_tapes(&row_start)
        } else {
            drop(low);
            let mut empty = TapeSet::default();
            (0..m).for_each(|_| empty.end_row());
            empty
        };
        jac_cols.shrink_to_fit();

        let prob = NlProblem {
            n,
            m,
            num_obj: 1,
            minimize,
            obj_nonlinear: obj_body,
            obj_linear: Vec::new(),
            obj_constant,
            con_nonlinear,
            con_linear,
            x_l,
            x_u,
            g_l,
            g_u,
            x0,
            lambda0: vec![0.0; m],
            suffixes: NlSuffixes::default(),
            imported_funcs: Vec::new(),
            ampl_options: Vec::new(),
            nl_counts: None,
            n_discrete: None,
            var_names,
            con_names,
            src: None,
            cse_bodies: Vec::new(),
            complementarity: Vec::new(),
            frontend_dag: true,
        };
        Ok(NlTnlp::assemble(TapedParts {
            prob,
            obj_tapes,
            con_tapes,
            con_flat,
            hybrid_tape,
            use_for_jac,
            use_for_hess,
            row_start,
            quad,
            lin_folded: if any_folded { lin_folded } else { Vec::new() },
            tape_pairs,
            jac_cols,
            jac_nnz,
            max_tape_n,
            flat_ops,
            n_con_summands,
            dropped_hybrid,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nl_lowered::tests::{Lcg, bin, c, copy_dag, cse, random_expr, random_rows, v};
    use std::collections::HashMap;
    use std::path::Path;

    /// A model as a frontend hands it over: rows with their linear parts.
    #[derive(Clone)]
    struct Model {
        x_l: Vec<Number>,
        x_u: Vec<Number>,
        x0: Vec<Number>,
        var_names: Vec<String>,
        rows: Vec<Expr>,
        lin: Vec<Vec<(usize, Number)>>,
        g_l: Vec<Number>,
        g_u: Vec<Number>,
        con_names: Vec<String>,
        objective: Expr,
        minimize: bool,
        obj_constant: Number,
    }

    impl Model {
        fn m(&self) -> usize {
            self.rows.len()
        }
    }

    /// The one-call build, as `pounce-py` makes it with
    /// `keep_expressions=False`: `from_expressions`, the linear parts and
    /// `frontend_dag` set, `build`, then the trees dropped.
    fn one_call(md: &Model, use_quadratic: bool, hybrid: HybridPolicy) -> NlTnlp {
        let mut prob = NlProblem::from_expressions(NlProblemParts {
            minimize: md.minimize,
            objective: md.objective.clone(),
            obj_constant: md.obj_constant,
            constraints: md.rows.clone(),
            x_l: md.x_l.clone(),
            x_u: md.x_u.clone(),
            x0: md.x0.clone(),
            g_l: md.g_l.clone(),
            g_u: md.g_u.clone(),
            var_names: md.var_names.clone(),
            con_names: md.con_names.clone(),
        })
        .expect("from_expressions");
        prob.frontend_dag = true;
        prob.con_linear = md.lin.clone();
        let mut t = NlTnlp::build(prob, use_quadratic, hybrid).expect("build");
        drop(t.drop_expression_trees());
        t
    }

    /// The same model streamed in chunks of the given sizes (the last chunk
    /// takes the rest). Every row is first deep-copied into a DAG of its
    /// own, so nothing is shared with the one-call build's trees, and each
    /// chunk is handed over by value: a body reached only by earlier chunks
    /// is freed before the later ones arrive.
    fn streamed(md: &Model, use_quadratic: bool, hybrid: HybridPolicy, sizes: &[usize]) -> NlTnlp {
        let mut copies = HashMap::new();
        let mut rows: std::collections::VecDeque<Expr> =
            md.rows.iter().map(|e| copy_dag(e, &mut copies)).collect();
        let objective = copy_dag(&md.objective, &mut copies);
        drop(copies);
        let mut b = NlTnlpBuilder::with_policy(
            md.x_l.clone(),
            md.x_u.clone(),
            md.x0.clone(),
            md.var_names.clone(),
            use_quadratic,
            hybrid,
        )
        .expect("builder");
        let named = !md.con_names.is_empty();
        let mut at = 0;
        let mut sizes = sizes.iter().copied();
        while at < md.m() || at == 0 {
            let k = sizes.next().unwrap_or(md.m() - at).min(md.m() - at);
            let chunk: Vec<Expr> = rows.drain(..k).collect();
            b.add_rows(
                chunk,
                md.g_l[at..at + k].to_vec(),
                md.g_u[at..at + k].to_vec(),
                Some(md.lin[at..at + k].to_vec()),
                named.then(|| md.con_names[at..at + k].to_vec()),
            )
            .expect("add_rows");
            at += k;
            if md.m() == 0 {
                break;
            }
        }
        assert_eq!(b.m(), md.m());
        b.finish(objective, md.minimize, md.obj_constant)
            .expect("finish")
    }

    fn bits(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    /// Everything the two builds hold, and everything they evaluate, equal
    /// bit for bit -- except the quadratic forms' ids, compared by role.
    fn assert_same(mut a: NlTnlp, mut b: NlTnlp, what: &str) {
        // The forms by role: which row (or the objective) has one, and what
        // it is, including the Hessian slots it was bound to.
        let n = a.prob.n;
        let m = a.prob.m;
        let x: Vec<f64> = (0..n).map(|i| 0.6 + 0.07 * i as f64).collect();
        let roles: Vec<(Option<u32>, Option<u32>)> = (0..m)
            .map(|r| (a.quad.row_form(r), b.quad.row_form(r)))
            .chain(std::iter::once((
                a.quad.objective_form(),
                b.quad.objective_form(),
            )))
            .collect();
        let nh = a.h_irow.len();
        for (role, &(fa, fb)) in roles.iter().enumerate() {
            assert_eq!(fa.is_some(), fb.is_some(), "{what}: form of role {role}");
            let (Some(fa), Some(fb)) = (fa, fb) else {
                continue;
            };
            let form = |q: &QuadraticStructure, f: u32| {
                let mut g = vec![0.0; n];
                q.add_gradient(f, &x, 1.5, &mut g);
                let mut h = vec![0.0; nh];
                q.accumulate_hessian(f, 0.75, &mut h);
                let mut hv = vec![0.0; n];
                q.add_hessian_vector(f, &x, 1.25, &mut hv);
                format!(
                    "{:?} {:?} {:?} {:?} {:?} {:?}",
                    q.gradient_support(f),
                    q.lower_triangle(f).collect::<Vec<_>>(),
                    q.value(f, &x).to_bits(),
                    bits(&g),
                    bits(&h),
                    bits(&hv),
                )
            };
            assert_eq!(
                form(&a.quad, fa),
                form(&b.quad, fb),
                "{what}: form of role {role}"
            );
        }
        assert_eq!(a.quad.len(), b.quad.len(), "{what}: form count");
        assert_eq!(
            a.quad.stored_entries(),
            b.quad.stored_entries(),
            "{what}: form entries"
        );
        let qa = std::mem::take(&mut a.quad);
        let qb = std::mem::take(&mut b.quad);
        if qa.len() <= 1 {
            assert_eq!(qa, qb, "{what}: one form or none, so even the ids agree");
        }

        // Every other table, through `Debug`. `{:?}` of an `f64` is its
        // shortest round-trip text, so this is bit for bit too.
        let (da, db) = (format!("{a:#?}"), format!("{b:#?}"));
        if da != db {
            let line = da
                .lines()
                .zip(db.lines())
                .position(|(p, q)| p != q)
                .unwrap_or(0);
            let ctx = |d: &str| {
                d.lines()
                    .skip(line.saturating_sub(8))
                    .take(16)
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            panic!(
                "{what}: the builds differ at line {line}\n--- one call\n{}\n--- streamed\n{}",
                ctx(&da),
                ctx(&db)
            );
        }
        a.quad = qa;
        b.quad = qb;

        // And what they evaluate, at two points (the second reuses the
        // caches the first left).
        let info = a.get_nlp_info().expect("info");
        assert_eq!(
            format!("{info:?}"),
            format!("{:?}", b.get_nlp_info().expect("info"))
        );
        let (nj, nh) = (info.nnz_jac_g as usize, info.nnz_h_lag as usize);
        let lambda: Vec<f64> = (0..m).map(|i| 1.0 - 0.3 * i as f64).collect();
        let structure = |t: &mut NlTnlp| {
            let (mut ir, mut jc) = (vec![0; nj], vec![0; nj]);
            assert!(t.eval_jac_g(
                None,
                false,
                SparsityRequest::Structure {
                    irow: &mut ir,
                    jcol: &mut jc
                }
            ));
            let (mut hr, mut hc) = (vec![0; nh], vec![0; nh]);
            assert!(t.eval_h(
                None,
                false,
                1.0,
                None,
                false,
                SparsityRequest::Structure {
                    irow: &mut hr,
                    jcol: &mut hc
                }
            ));
            (ir, jc, hr, hc)
        };
        assert_eq!(structure(&mut a), structure(&mut b), "{what}: structures");
        for (k, x) in [x.clone(), x.iter().map(|v| 1.9 - v).collect()]
            .iter()
            .enumerate()
        {
            let eval = |t: &mut NlTnlp| {
                let f = t.eval_f(x, true).map(f64::to_bits);
                let mut g = vec![0.0; n];
                let gok = t.eval_grad_f(x, false, &mut g);
                let mut c = vec![0.0; m];
                let cok = t.eval_g(x, false, &mut c);
                let mut j = vec![0.0; nj];
                let jok = t.eval_jac_g(Some(x), false, SparsityRequest::Values { values: &mut j });
                let mut h = vec![0.0; nh];
                let hok = t.eval_h(
                    Some(x),
                    false,
                    0.5,
                    Some(&lambda),
                    true,
                    SparsityRequest::Values { values: &mut h },
                );
                let dirs: Vec<f64> = (0..2 * n).map(|i| (i % 5) as f64 - 1.5).collect();
                let mut hv = vec![0.0; 2 * n];
                let hvok = t
                    .hessian_vector_products(x, &dirs, 2, 0.5, Some(&lambda), &mut hv)
                    .is_ok();
                (
                    f,
                    gok,
                    bits(&g),
                    cok,
                    bits(&c),
                    jok,
                    bits(&j),
                    hok,
                    bits(&h),
                    hvok,
                    bits(&hv),
                )
            };
            assert_eq!(
                eval(&mut a),
                eval(&mut b),
                "{what}: evaluations at point {k}"
            );
        }
    }

    /// The chunkings every model is streamed in: one chunk, one row at a
    /// time, thirds, and an empty chunk between two halves.
    fn chunkings(m: usize) -> Vec<Vec<usize>> {
        let t = m.div_ceil(3).max(1);
        vec![
            vec![m],
            vec![1; m],
            vec![t, t, t],
            vec![m / 2, 0, m - m / 2],
        ]
    }

    fn check_model(md: &Model, what: &str) {
        for use_quadratic in [true, false] {
            for hybrid in [
                HybridPolicy::WhenUsed,
                HybridPolicy::Always,
                HybridPolicy::Off,
            ] {
                for sizes in chunkings(md.m()) {
                    let tag = format!("{what} quad={use_quadratic} {hybrid:?} chunks={sizes:?}");
                    assert_same(
                        one_call(md, use_quadratic, hybrid),
                        streamed(md, use_quadratic, hybrid, &sizes),
                        &tag,
                    );
                }
            }
        }
    }

    fn base_model(n: usize, rows: Vec<Expr>, objective: Expr) -> Model {
        let m = rows.len();
        Model {
            x_l: vec![-1e19; n],
            x_u: (0..n)
                .map(|i| if i % 3 == 0 { 4.0 } else { 1e19 })
                .collect(),
            x0: (0..n).map(|i| 0.5 + 0.1 * i as f64).collect(),
            var_names: Vec::new(),
            rows,
            lin: vec![Vec::new(); m],
            g_l: (0..m).map(|i| -(i as f64)).collect(),
            g_u: (0..m)
                .map(|i| if i % 2 == 0 { -(i as f64) } else { 1e19 })
                .collect(),
            con_names: Vec::new(),
            objective,
            minimize: true,
            obj_constant: 0.0,
        }
    }

    /// Random shared-body rows, mixed with rows the constant-structure path
    /// takes (quadratic rows, and a constant body whose linear part is
    /// folded into a form) and with linear parts on the nonlinear rows.
    fn random_model(seed: u64) -> Model {
        let n = 12;
        let mut r = Lcg(seed.wrapping_mul(0xD1B54A32D192ED03) | 1);
        let mut rows: Vec<Expr> = Vec::new();
        let mut lin: Vec<Vec<(usize, Number)>> = Vec::new();
        let random = random_rows(seed);
        let quadratic = |r: &mut Lcg| {
            let (i, j, k) = (r.below(12), r.below(12), r.below(12));
            Expr::Sum(vec![
                bin(
                    BinOp::Mul,
                    c(r.below(5) as f64 - 2.0),
                    bin(BinOp::Mul, v(i), v(j)),
                ),
                bin(BinOp::Mul, c(1.5), v(k)),
                c(r.below(3) as f64),
            ])
        };
        let linear = |r: &mut Lcg| -> Vec<(usize, Number)> {
            (0..r.below(3))
                .map(|_| (r.below(12), r.below(7) as f64 - 3.0))
                .collect()
        };
        for e in random {
            rows.push(e);
            lin.push(linear(&mut r));
            match r.below(4) {
                0 => {
                    rows.push(quadratic(&mut r));
                    lin.push(linear(&mut r));
                }
                1 => {
                    rows.push(c(r.below(3) as f64 - 1.0));
                    let mut l = linear(&mut r);
                    l.push((r.below(12), 2.0));
                    lin.push(l);
                }
                _ => {}
            }
        }
        let objective = if r.below(2) == 0 {
            quadratic(&mut r)
        } else {
            let pool: Vec<Expr> = Vec::new();
            random_expr(&mut r, &pool, 3)
        };
        let mut md = base_model(n, rows, objective);
        md.lin = lin;
        md.minimize = r.below(3) != 0;
        md.obj_constant = r.below(5) as f64 - 2.0;
        if r.below(2) == 0 {
            md.var_names = (0..n).map(|i| format!("x{i}")).collect();
            md.con_names = (0..md.m()).map(|i| format!("c{i}")).collect();
        }
        md
    }

    #[test]
    fn streams_random_models_to_the_one_call_build() {
        // Which branches the seeds reach, so a green run says something
        // about each: a folded row, a quadratic objective ordered after row
        // forms (the one place form ids differ), a promoted body, and a
        // hybrid tape that `WhenUsed` keeps for a gate.
        let (mut folded, mut obj_after_rows, mut hybrid, mut kept) = (0, 0, 0, 0);
        for seed in 0..60 {
            let md = random_model(seed);
            let t = one_call(&md, true, HybridPolicy::Always);
            folded += usize::from(t.lin_folded.iter().any(|&f| f));
            obj_after_rows += usize::from(t.quad.objective_form().is_some() && t.quad.len() >= 2);
            hybrid += usize::from(t.con_hybrid.is_some());
            kept += usize::from(
                one_call(&md, true, HybridPolicy::WhenUsed)
                    .con_hybrid
                    .is_some(),
            );
            check_model(&md, &format!("seed {seed}"));
        }
        eprintln!(
            "[stream] folded={folded} obj_after_rows={obj_after_rows} hybrid={hybrid} kept={kept}"
        );
        assert!(folded >= 10 && obj_after_rows >= 5 && hybrid >= 20 && kept >= 1);
    }

    /// One heavy shared body in every row: the hybrid tape clears both
    /// gates, so the flat tapes are never laid out (`con_flat` off) -- and
    /// the same model with light rows, where `WhenUsed` drops it.
    #[test]
    fn streams_both_sides_of_the_hybrid_gates() {
        let n = 6;
        let mut heavy = v(0);
        for i in 0..40 {
            heavy = Expr::Unary(
                UnaryOp::Exp,
                Box::new(bin(BinOp::Mul, c(0.01), bin(BinOp::Add, heavy, v(i % n)))),
            );
        }
        let heavy = cse(heavy);
        let rows: Vec<Expr> = (0..24)
            .map(|i| bin(BinOp::Mul, heavy.clone(), v(i % n)))
            .collect();
        let md = base_model(n, rows, bin(BinOp::Mul, heavy.clone(), v(1)));
        let t = one_call(&md, true, HybridPolicy::WhenUsed);
        let h = t
            .con_hybrid
            .as_ref()
            .expect("the heavy model keeps the hybrid");
        assert!(h.use_for_jac && h.use_for_hess && !t.con_flat);
        check_model(&md, "heavy shared body");

        let light = cse(bin(BinOp::Mul, v(0), v(1)));
        let rows: Vec<Expr> = (0..8)
            .map(|i| {
                Expr::Sum(vec![
                    bin(BinOp::Mul, light.clone(), v(i % n)),
                    Expr::Unary(UnaryOp::Exp, Box::new(v(i % n))),
                ])
            })
            .collect();
        let md = base_model(n, rows, v(2));
        let t = one_call(&md, true, HybridPolicy::WhenUsed);
        assert!(t.con_hybrid.is_none() && t.con_flat);
        assert!(
            one_call(&md, true, HybridPolicy::Always)
                .con_hybrid
                .is_some()
        );
        check_model(&md, "light shared body");
    }

    /// No constraints at all, and constraints that are all constant-structure
    /// (no tape anywhere).
    #[test]
    fn streams_the_degenerate_shapes() {
        check_model(
            &base_model(3, Vec::new(), bin(BinOp::Mul, v(0), v(1))),
            "m = 0",
        );
        let rows = vec![bin(BinOp::Mul, v(0), v(2)), c(1.0), c(0.0)];
        let mut md = base_model(3, rows, Expr::Unary(UnaryOp::Exp, Box::new(v(1))));
        md.lin = vec![vec![(1, 2.0)], vec![(0, 1.0), (0, -3.0)], vec![(2, 1.0)]];
        check_model(&md, "every row a form");
    }

    /// A refused chunk is refused whole, and the builder carries on as if
    /// it had never been offered.
    #[test]
    fn a_refused_chunk_leaves_the_builder_as_it_was() {
        let md = base_model(
            3,
            vec![
                bin(BinOp::Mul, v(0), v(1)),
                Expr::Unary(UnaryOp::Exp, Box::new(v(2))),
            ],
            v(0),
        );
        let new = || {
            NlTnlpBuilder::with_policy(
                md.x_l.clone(),
                md.x_u.clone(),
                md.x0.clone(),
                Vec::new(),
                true,
                HybridPolicy::WhenUsed,
            )
            .unwrap()
        };
        let mut b = new();
        let bad: Vec<(
            Vec<Expr>,
            Vec<f64>,
            Option<Vec<Vec<(usize, f64)>>>,
            Option<Vec<String>>,
            &str,
        )> = vec![
            (vec![v(3)], vec![0.0], None, None, "Var(3)"),
            (vec![v(0)], vec![f64::NAN], None, None, "g_l[0]"),
            (
                vec![v(0)],
                vec![0.0],
                Some(vec![vec![(5, 1.0)]]),
                None,
                "uses variable 5",
            ),
            (
                vec![v(0)],
                vec![0.0],
                Some(vec![vec![(0, f64::INFINITY)]]),
                None,
                "coefficient",
            ),
            (vec![v(0), v(1)], vec![0.0], None, None, "g_l has length 1"),
        ];
        for (rows, g_l, lin, names, want) in bad {
            let g_u = g_l.iter().map(|_| 1.0).collect();
            let e = b.add_rows(rows, g_l, g_u, lin, names).unwrap_err();
            assert!(e.contains(want), "{e:?} lacks {want:?}");
            assert_eq!(b.m(), 0);
        }
        b.add_rows(md.rows.clone(), md.g_l.clone(), md.g_u.clone(), None, None)
            .unwrap();
        let e = b
            .add_rows(
                vec![v(0)],
                vec![0.0],
                vec![1.0],
                None,
                Some(vec!["c".into()]),
            )
            .unwrap_err();
        assert!(e.contains("every chunk or for none"), "{e}");
        assert!(b.check_objective(&v(7), 0.0).is_err());
        assert!(b.check_objective(&v(0), f64::NAN).is_err());
        assert_same(
            one_call(&md, true, HybridPolicy::WhenUsed),
            b.finish(md.objective.clone(), true, 0.0).unwrap(),
            "after refusals",
        );
        assert!(NlTnlpBuilder::new(vec![0.0], vec![1.0, 2.0], vec![0.0], Vec::new()).is_err());
        assert!(NlTnlpBuilder::new(vec![f64::NAN], vec![1.0], vec![0.0], Vec::new()).is_err());
    }

    /// Every `.nl` fixture's trees, handed over as a frontend would: the
    /// rows with their linear parts and the objective with its linear part
    /// added back into the tree.
    #[test]
    fn streams_every_fixture_to_the_one_call_build() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../pounce-cli/tests/fixtures");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .expect("fixture dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "nl"))
            .collect();
        files.sort();
        let mut checked = 0;
        for path in &files {
            let Ok(prob) = read_nl_file(path) else {
                continue;
            };
            let rows: Vec<Expr> = (0..prob.m).map(|k| prob.con_expr(k).into_owned()).collect();
            let mut obj = vec![prob.obj_expr().into_owned()];
            obj.extend(
                prob.obj_linear
                    .iter()
                    .map(|&(j, a)| bin(BinOp::Mul, c(a), v(j))),
            );
            let has_funcall = rows.iter().chain(&obj).any(|b| {
                let mut ids = std::collections::BTreeSet::new();
                crate::nl_external::collect_funcall_ids(b, &mut ids);
                !ids.is_empty()
            });
            if has_funcall {
                continue;
            }
            let md = Model {
                x_l: prob.x_l.clone(),
                x_u: prob.x_u.clone(),
                x0: prob.x0.clone(),
                var_names: Vec::new(),
                rows,
                lin: prob.con_linear.clone(),
                g_l: prob.g_l.clone(),
                g_u: prob.g_u.clone(),
                con_names: Vec::new(),
                objective: Expr::Sum(obj),
                minimize: prob.minimize,
                obj_constant: prob.obj_constant,
            };
            let what = path.file_name().unwrap().to_string_lossy().into_owned();
            for hybrid in [HybridPolicy::WhenUsed, HybridPolicy::Always] {
                for sizes in [vec![md.m()], vec![md.m().div_ceil(3).max(1); 3]] {
                    assert_same(
                        one_call(&md, true, hybrid),
                        streamed(&md, true, hybrid, &sizes),
                        &format!("{what} {hybrid:?} chunks={sizes:?}"),
                    );
                }
            }
            checked += 1;
        }
        eprintln!("[stream] fixtures checked={checked}");
        assert!(checked >= 50, "only {checked} fixtures reached the check");
    }
}
