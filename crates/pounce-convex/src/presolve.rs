//! Presolve for convex QP and LP (Phase 3.5).
//!
//! Reduces a [`QpProblem`] before the interior-point solve and maps the
//! reduced solution back to the original problem space, recovering both
//! the primal `x` and the duals `(y, z)`. The contract is correctness of
//! the recovered KKT point: a presolved-then-postsolved solve yields a
//! valid primal–dual solution of the *original* problem (see
//! `tests/presolve_roundtrip.rs` and `tests/presolve_reductions.rs`).
//!
//! This is the architectural seam the dev note calls the "missing
//! piece": a **transaction stack** of [`Reduction`]s, each carrying the
//! data needed to undo itself (primal *and* dual). Postsolve replays the
//! stack in reverse. The catalog is small but the postsolve is complete,
//! so richer reductions can be added without reworking the recovery path.
//!
//! Reductions implemented:
//! - **Empty rows** (equality / inequality with no nonzeros): a
//!   feasibility check, then drop. Their dual is zero. Detects trivial
//!   primal infeasibility (`0 = b≠0` or `0 ≤ h<0`). A row emptied by
//!   *substitution* is judged against the rounding error of the terms
//!   that cancelled, not against exact zero — otherwise two equalities
//!   that agree to all but the last bit read as contradictory (gh#496).
//! - **Fixed-variable elimination** from a singleton equality row
//!   (`a·x_k = b ⇒ x_k = b/a`): substitute `x_k` out of `P`, `c`, `A`,
//!   `G` (adjusting the objective constant and the row right-hand
//!   sides), and recover the fixing row's multiplier from stationarity
//!   at the postsolved point. The QP-aware reduction (the Hessian
//!   coupling moves into the linear term and the dual must be recovered
//!   consistently with `P`).
//! - **Empty/free-column elimination**: a variable absent from `P`, `A`,
//!   and `G` is free and unconstrained, so its only objective effect is
//!   `c_k x_k`. If `c_k = 0` the variable is irrelevant (set to 0, drop);
//!   if `c_k ≠ 0` the problem is unbounded below **provided it is feasible**
//!   (detected as [`PresolveOutcome::Unbounded`]; [`confirm_unbounded`]
//!   settles the proviso).
//! - **Parallel-row removal** (equality / inequality): rows that are
//!   **scalar multiples** of one another (after substitution) — exact
//!   duplicates being the unit-scale case — are redundant or expose
//!   infeasibility. Detection normalizes each row by a canonical pivot and
//!   uses rayon-parallel per-row hashing (PaPILO's hashing-based pairing),
//!   confirming candidates with a tolerance so a wrong merge is
//!   impossible (a quantization split only ever *misses* a pair).
//!   Parallel equalities with inconsistent (scaled) right-hand sides ⇒
//!   infeasible; parallel inequalities (positive multiples — same
//!   direction) keep the most restrictive row. Dual recovery stays
//!   trivial because the *kept* row is an original one in its own frame
//!   and every dropped row's multiplier is zero — a valid KKT point.
//! - **Free column singleton substitution**: an unbounded variable,
//!   absent from `P` and `G`, that appears in exactly one (multi-entry)
//!   equality row is substituted out via `x_col = (b_r − Σ_{j≠col} a_j
//!   x_j) / a_col`, eliminating both the variable *and* the row. The
//!   substitution shifts cost onto the surviving variables; the consumed
//!   row's multiplier is the unique value `y_r = −c_col / a_col`. This is
//!   a clean PaPILO reduction (uniquely determined dual), unlike forcing
//!   constraints / bound tightening.
//! - **Activity-bound reductions** (need the variable box): for each
//!   inequality `g·x ≤ h`, compute the activity range `[min, max]` over
//!   the box. If `max ≤ h` the row is always satisfied → **redundant**,
//!   drop it (dual 0). If `min > h` the row can never hold →
//!   **infeasible**. For each equality `a·x = b`, infeasible when `b`
//!   lies outside `[min, max]`.
//! - **Dominated columns**: a variable absent from `P` and the equalities
//!   that appears in inequalities `Gx ≤ h` with sign-definite coefficients
//!   matching its cost sign is optimal at a bound (pushing it there raises
//!   neither the objective nor any row's activity), so it is fixed and
//!   dropped. Its bound multiplier is its reduced cost `c_k + Σᵢ aᵢₖ zᵢ`,
//!   which the sign conditions make nonnegative — a valid dual by
//!   construction. (PaPILO's dominated-column reduction, restricted to the
//!   clean sign-guaranteed case.)
//! - **Forcing constraints**: when a row's activity range *touches* its
//!   right-hand side it can hold only at one vertex of the box, pinning
//!   every involved variable to a bound (inequality `g·x ≤ h` with
//!   `min = h`; equality `a·x = b` with `min = b` or `max = b`). The row
//!   is dropped and each variable fixed. The dual recovery — the reason
//!   this was the hard PaPILO postsolve — is exact: the forcing row's
//!   multiplier is the tightest value making every pinned variable's bound
//!   multiplier correctly signed (`max`/`min` over `−gradⱼ/coefⱼ`, clamped
//!   `≥ 0` for inequalities), and each pinned variable's bound multiplier
//!   is then its full reduced cost. The multiplier is generally *not
//!   unique* (it ranges over an interval), so postsolve emits a valid
//!   representative; correctness is checked as KKT validity, not dual
//!   equality (`tests/presolve_forcing.rs`). Forcing rows are required to
//!   have disjoint column sets so the recovery stays independent.
//!
//! # Why the catalog survives a nonconvex `P`
//!
//! The header says "convex QP and LP" because that is the population this was
//! written for, and it is still the only one `auto` sends here. Since gh #786
//! an explicit `solver_selection=qp-active-set` can route a **nonconvex QP**
//! through this same driver, so it is worth saying why none of the above
//! depends on `P ⪰ 0`:
//!
//! - every reduction that *reasons about the objective* first requires the
//!   column to be **absent from `P`** (empty/free columns, dominated columns,
//!   free column singletons), which makes the objective linear in it — the
//!   sign argument is then exact whatever the rest of `P` looks like;
//! - the reductions that touch `P` at all (fixed-variable elimination, and
//!   [`crate::aggregate`]'s doubleton substitution `P' = MᵀPM`) are exact
//!   changes of variable, not relaxations. A congruence preserves convexity —
//!   which is what `aggregate`'s header claims — but it does not *require* it;
//! - everything else (empty, parallel and forcing rows, activity-based
//!   redundancy, bound tightening) reasons about the **feasible set** alone.
//!
//! And the contract is a correct KKT point of the original problem, which is
//! exactly the guarantee a nonconvex QP solve makes in the first place. What
//! does **not** carry over is any claim about *global* optimality — the
//! reductions preserve the KKT point the engine reaches, not the fact that
//! there is only one.
//!
//! # Relationship to PaPILO
//!
//! [PaPILO](https://github.com/scipopt/papilo) (Gleixner, Gottwald &
//! Hoen; the presolving library SCIP uses) is the reference architecture
//! for this module. It is C++ and Apache-2.0, so POUNCE does **not** wrap
//! it — that would break the pure-Rust guarantee — but ports its ideas:
//!
//! - the **transaction/reduction-stack** model with reversible postsolve
//!   (the [`Reduction`] enum + `stack` + [`Presolve::postsolve`]);
//! - **hashing-based pairing** for duplicate detection, parallelized
//!   (PaPILO uses Intel TBB; we use rayon).
//!
//! PaPILO is the catalog to mine for the next reductions — singleton /
//! doubleton rows, dominated columns, coefficient strengthening, probing
//! — and, importantly, for each one's *postsolve transform*, since the
//! dual recovery is the hard part.
//!
//! Implemented from that catalog so far: the transaction stack, fixed /
//! free / free-singleton columns, empty + duplicate rows, activity-based
//! redundancy/feasibility, and **forcing constraints** (above) — which
//! capture the dual-safe slice of activity/bound reasoning, since a
//! forcing row is exactly a model-changing bound deduction whose dual
//! re-attributes to the source row.
//!
//! - **Bound tightening** (domain propagation): each live row implies
//!   bounds on its variables (`a_k x_k ≤ h − amin_{−k}`, etc.); where one
//!   is strictly tighter than the declared box, the box is shrunk in the
//!   reduced problem (the variable is *kept*). The subtle dual — when a
//!   tightened bound is active at the optimum while the original bound is
//!   slack, its multiplier is not a real bound multiplier but belongs to
//!   the row that implied it — is handled in postsolve by **global bound
//!   recovery**: every row multiplier is recovered first (re-attributing
//!   each active tightened bound to its source row), then every variable's
//!   bound multipliers are read off the complete reduced cost by
//!   complementarity. To keep the re-attributions independent, tightening
//!   sources are restricted to column-disjoint rows untouched by other
//!   reductions (the same conservative rule as forcing). A single pass
//!   (not iterated to a fixpoint), validated by randomized KKT roundtrips
//!   (`tests/presolve_bound_tightening.rs`).
//!
//! The full deferred catalog — forcing constraints, parallel rows,
//! dominated columns, and bound tightening — is implemented, each with a
//! dual recovery proven correct (and KKT-validated in tests).
//!
//! [`presolve`] iterates the single-pass catalog ([`presolve_once`]) to a
//! **fixpoint**, so deductions cascade across rounds (a fixing exposes a
//! new singleton; a tightened bound makes a row forcing). Because each pass
//! is a correct solution-space transform, the iterate is their composition
//! and reuses every pass's proven dual recovery — no new dual math.
//!
//! This is also how the disjoint-source restriction on forcing / tightening
//! is *lifted*. Within one round, overlapping forcing / tightening sources
//! must stay column-disjoint so their dual re-attributions don't couple.
//! But the fixpoint resolves the overlap across rounds: a source claims its
//! columns only when it actually fires, so the round after it reaches its
//! own fixpoint it stops blocking its neighbours, which then fire — and the
//! *composed* postsolve recovers the shared variable's bound multiplier
//! with **both** rows' contributions present (each layer's global bound
//! recovery sees the inner layers' row multipliers mapped through). The
//! effect is a coupled re-attribution, achieved by composition rather than
//! a within-round coupled solve, and validated by randomized KKT roundtrips
//! over *overlapping* constraint chains
//! (`tests/presolve_bound_tightening.rs`).
//!
//! # What makes the fixpoint a fixpoint (gh #527)
//!
//! Resolving the overlap across rounds is also what makes the iteration able
//! to run away. Every reduction but one *consumes* what it acts on — a fixed
//! or substituted column and a dropped or aggregated row are gone from the
//! next round's problem — so those can fire at most `n + m` times in total
//! however many rounds there are. Bound tightening consumes nothing: the
//! column stays, the row stays, and only the box moves. Two equality rows
//! that mutually imply ever-tighter bounds on the same nonnegative variables
//! therefore converge *geometrically* toward a limit they never reach, and
//! every round finds a strictly tighter box, reports progress, and asks for
//! another one.
//!
//! Netlib `bore3d` does exactly that. Before #527 the loop exited on its
//! layer cap on every solve at every cap tried (32, 64, 200) and never once
//! on the fixpoint the module documents, which meant an arbitrary defensive
//! constant — not the algorithm — was choosing which of two different reduced
//! problems the solver was handed, with nothing anywhere to say so.
//!
//! Two things close that:
//!
//! - [`MAX_BOX_REFINEMENTS`] bounds how many times the iteration may refine
//!   the *same* box, so the one non-consuming reduction becomes finite like
//!   the rest and termination follows from the algorithm rather than from the
//!   cap. It is a count, never a magnitude, so no scale-dependent tolerance
//!   enters (which is what makes it safe where a minimum-improvement
//!   threshold is not: on this cascade the relative improvement is ~96% every
//!   round, so a relative test passes forever, and an absolute floor is
//!   exactly the sort of constant gh #523 came out of).
//! - [`FixpointExit`], recorded on [`PresolveStats::exit`], says which of the
//!   two exits happened. A reduction that came out of a truncated loop is no
//!   longer indistinguishable from one that came out of a fixpoint.
//!
//! With the budget in place and the cap lifted, `bore3d` reaches
//! `FixpointExit::Fixpoint` for the first time, in 238 layers.
//!
//! ## What that leaves, and why the cap still binds on `bore3d`
//!
//! 238 is not 32, and at the shipped cap that model still stops on the cap.
//! The reason is a *second*, independent mechanism, and it is worth naming so
//! the next person does not go looking for more cascade. Bound propagation is
//! **serialized**: a source row may claim a `(column, side)` only if no other
//! row already claimed it this pass, because that disjointness is what keeps
//! the dual re-attributions independent (see above). One round therefore
//! advances the propagation graph by roughly one edge per column — on
//! `bore3d`, about three tightenings per layer — and traversing it takes
//! hundreds of rounds no matter how well behaved each individual box is.
//! Variables are still receiving their *first* finite bound at layer 320.
//!
//! Measured, that extra depth buys nothing on this model: 32 layers and 330
//! layers reduce `bore3d` to the same 128 variables and 77 rows, with the
//! same 61 fixings, 17 forcing rows and 64 aggregations. Only the boxes
//! differ. So the cap is not currently costing a reduction here — but that it
//! *isn't* is now a measurement rather than an assumption, and the exit
//! reason says which case a given solve was in.

use crate::cones::ConeSpec;
use crate::ipm::QpOptions;
use crate::qp::{BOUND_INF, CROSSED_BOX_TOL, QpProblem, QpSolution, QpStatus, Triplet};
use crate::units::{Units, without_rows_left_over};
use rayon::prelude::*;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Outcome of presolve.
// `Reduced` carries the full reduced problem and is by far the common case;
// boxing it to shrink the two rare unit variants would just add an
// allocation + deref on the hot path and ripple through every caller's match.
#[allow(clippy::large_enum_variant)]
pub enum PresolveOutcome {
    /// Problem reduced; solve `reduced`, then call [`Presolve::postsolve`].
    Reduced(Presolve),
    /// Presolve proved the problem primal-infeasible (e.g. an empty row
    /// `0 = b` with `b ≠ 0`, contradictory fixed bounds, or duplicate
    /// equality rows with different right-hand sides). Carries the screen
    /// that fired and what it tripped on — see [`InfeasibleTrigger`].
    Infeasible(InfeasibleTrigger),
    /// A column in no row and not in `P` can improve the objective without
    /// limit, so the problem is unbounded below **if it is feasible at all**.
    /// Presolve stops here without having examined the remaining rows
    /// (gh#1410): pass this outcome through [`confirm_unbounded`] before
    /// reporting `DualInfeasible`.
    Unbounded,
}

/// Which screen concluded that the problem is primal-infeasible, and what it
/// tripped on.
///
/// A presolve infeasibility comes back in milliseconds with no iteration
/// behind it, so when it is wrong it is the most expensive failure the solver
/// has: a confident wrong answer with no trace. Carrying the trigger makes
/// the claim auditable — the CLI prints it, and a bug report names a row, a
/// column and the numbers that were compared instead of `iters=0` (gh #523).
#[derive(Debug, Clone, PartialEq)]
pub struct InfeasibleTrigger {
    /// The screen that fired, e.g. `"empty equality row"`.
    pub screen: &'static str,
    /// The row / column / bound it tripped on, with the compared values.
    pub detail: String,
}

impl std::fmt::Display for InfeasibleTrigger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.screen, self.detail)
    }
}

/// Build a [`PresolveOutcome::Infeasible`] with its trigger recorded.
fn infeasible(screen: &'static str, detail: String) -> PresolveOutcome {
    PresolveOutcome::Infeasible(InfeasibleTrigger { screen, detail })
}

/// The declared box of a problem presolve was handed, judged as the engines
/// judge it ([`crate::screen_variable_box`]): `lb > ub` by more than
/// `CROSSED_BOX_TOL` admits no point.
///
/// Asked once, of the input. Presolve can remove the column (an unused one is
/// fixed at a bound, a pivot is substituted out), and the engine's own screen
/// then sees a reduced problem with nothing wrong. Not asked again between
/// passes, where a crossing may be the rounding of a derived bound.
fn reversed_box(prob: &QpProblem) -> Option<PresolveOutcome> {
    let k = (0..prob.n).find(|&k| prob.lb_of(k) > prob.ub_of(k) + CROSSED_BOX_TOL)?;
    Some(infeasible(
        "reversed variable box",
        format!(
            "column {k} has lb={:e}, ub={:e}",
            prob.lb_of(k),
            prob.ub_of(k)
        ),
    ))
}

/// Why the fixpoint iteration stopped (gh #527).
///
/// Recorded because the two answers mean very different things and the loop
/// could not previously tell them apart. [`Self::Fixpoint`] is the documented
/// contract: no reduction in the catalog fires any more, and the reduced
/// problem is the one presolve actually converges to. [`Self::RoundCap`] is a
/// *truncation* — more reductions were still firing when the layer cap cut
/// them off, so the reduced problem handed to the solver is whatever the cap
/// happened to leave, and a different cap would have produced a different one.
///
/// That distinction went unseen through three releases on netlib `bore3d`,
/// where every solve exited on the cap at every cap and the constant was
/// silently choosing between two different reduced problems. Surfaced on
/// [`PresolveStats::exit`] so it is reportable rather than invisible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FixpointExit {
    /// A round found nothing left to reduce — the real fixpoint.
    #[default]
    Fixpoint,
    /// The `MAX_ROUNDS` layer cap stopped a loop that was still reducing.
    RoundCap,
    /// The caller's deadline ([`presolve_until`]) passed between two layers,
    /// so the loop stopped where it stood (gh#1182). The layers already taken
    /// are each a complete reduction, so this is a sound, less-reduced
    /// problem — exactly what `RoundCap` hands back, for a different reason.
    Deadline,
    /// The layers already taken retain as much memory as the chain is allowed
    /// ([`chain_memory_budget`]), so the loop stopped where it stood
    /// (gh#1246). Sound and less reduced, like `RoundCap`.
    MemoryCap,
}

impl std::fmt::Display for FixpointExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FixpointExit::Fixpoint => f.write_str("fixpoint"),
            FixpointExit::RoundCap => f.write_str("round cap"),
            FixpointExit::Deadline => f.write_str("deadline"),
            FixpointExit::MemoryCap => f.write_str("memory cap"),
        }
    }
}

/// How many times the fixpoint may refine the *same* variable box before it
/// stops chasing that box (gh #527).
///
/// Bound propagation is the one reduction whose output can feed itself
/// forever. Two rows that mutually imply ever-tighter bounds on the same
/// nonnegative variables converge geometrically to a limit they never reach,
/// so every round finds a strictly tighter box, reports progress, and the
/// loop runs until something else stops it. On `bore3d` that something else
/// was `MAX_ROUNDS`, at every cap tried — the "fixpoint" was never reached
/// and the cap, not the algorithm, set how much reduction the solver got.
///
/// The budget is a **count, not a magnitude**: it never asks whether an
/// improvement is "big enough", so it introduces no scale-dependent constant
/// of the kind gh #523 came out of. A box that is genuinely being narrowed by
/// distinct deductions settles in a handful of refinements — the `bore3d`
/// cascade that triggered #523 needed seven — while a box being chased toward
/// an unreachable limit needs unboundedly many, and that is exactly what runs
/// out of budget.
///
/// Exhausting it costs at most a *tighter box*, never a wrong one: the bounds
/// already derived stay, and the variable is still handed to the solver with
/// every deduction made so far.
///
/// # Why twelve
///
/// Swept on `bore3d` with the layer cap lifted, so the budget is the only
/// thing ending the loop. `vars/rows` is the reduced problem it converges to;
/// unlimited refinement converges to `128/77` in 330 layers.
///
/// | budget | layers | vars/rows |
/// |---|---|---|
/// | 2 | — | 136/83 |
/// | 6 | — | 136/83 |
/// | **8** | 184 | **128/77** |
/// | 12 | 238 | 128/77 |
/// | 16 | 274 | 128/77 |
/// | 24 | 979 tightenings | 128/77 |
///
/// Eight is where the full reduction appears — the deepest box that unlocks a
/// structural reduction on this model is refined seven times before it does.
/// Twelve leaves a margin over that without buying anything past it, and the
/// cost of the margin is bounded: a box that has stopped yielding deductions
/// stops being refined on its own, long before the budget is reached.
const MAX_BOX_REFINEMENTS: u8 = 12;

/// Remaining [`MAX_BOX_REFINEMENTS`] per variable box side, carried across
/// fixpoint rounds.
///
/// Bound tightening is the only reduction that needs cross-round state. Every
/// other one consumes itself — a fixed column is gone, a dropped row is gone —
/// so a round that reruns the catalog cannot repeat it. Refining a box leaves
/// the column in place and the row live, so nothing but this stops the pair
/// from firing again next round.
struct BoxRefinements {
    ub: Vec<u8>,
    lb: Vec<u8>,
}

impl BoxRefinements {
    fn new(n: usize) -> Self {
        BoxRefinements {
            ub: vec![MAX_BOX_REFINEMENTS; n],
            lb: vec![MAX_BOX_REFINEMENTS; n],
        }
    }

    /// A budget that never runs out, for the single-pass callers ([`presolve_conic`])
    /// that do not iterate and so cannot cascade.
    fn unlimited(n: usize) -> Self {
        BoxRefinements {
            ub: vec![u8::MAX; n],
            lb: vec![u8::MAX; n],
        }
    }

    /// Columns this budget is sized for. A mismatch against the problem
    /// would make [`Self::allows`] answer `false` for the missing tail and
    /// silently switch bound tightening off — a constant deciding the
    /// reduction with nothing to say so, which is the failure class gh #527
    /// exists to remove. Asserted at each [`presolve_once`] entry.
    fn len(&self) -> usize {
        debug_assert_eq!(self.ub.len(), self.lb.len(), "budget sides diverged");
        self.ub.len()
    }

    /// May this pass still refine `col`'s upper (`is_upper`) or lower bound?
    fn allows(&self, col: usize, is_upper: bool) -> bool {
        let side = if is_upper { &self.ub } else { &self.lb };
        side.get(col).is_some_and(|&r| r > 0)
    }

    /// Charge `layer`'s bound tightenings against the budget. A layer records
    /// at most one [`Tightening`] per `(column, side)`, so
    /// this is one decrement per box side actually refined.
    fn charge(&mut self, layer: &Presolve) {
        for t in &layer.tightened {
            let side = if t.is_upper() {
                &mut self.ub
            } else {
                &mut self.lb
            };
            if let Some(r) = side.get_mut(t.col()) {
                *r = r.saturating_sub(1);
            }
        }
    }

    /// Renumber onto a layer's surviving columns (`kept_cols[new] = old`), so
    /// a box's remaining budget follows it across the eliminations that
    /// renumber the problem between rounds.
    fn remap(&mut self, kept_cols: &[usize]) {
        self.ub = kept_cols.iter().map(|&c| self.ub[c]).collect();
        self.lb = kept_cols.iter().map(|&c| self.lb[c]).collect();
    }
}

/// A **tightened bound**: row `row` implies a bound on `col` strictly
/// inside its declared box, so the box is shrunk in the reduced problem
/// (the variable is *kept*, not removed). Postsolve handles the dual:
/// if the tightened bound is active at the optimum while the original
/// bound is slack, its multiplier is re-attributed to the source row
/// (the multiplier on a non-real bound belongs to the constraint that
/// implied it). See [`Presolve::postsolve`]'s global bound recovery.
///
/// Kept beside a layer's [`Reduction`] stack rather than in it (gh#1246). A
/// chain retains every layer's records until postsolve, and on a model whose
/// bounds propagate along long chains most of them are tightenings: often a
/// share of the whole box per round, for 32 rounds. As a `Reduction` variant
/// each one cost the enum's 40 bytes; here it is 16. The records keep the
/// order they were derived in, which is the order postsolve adds their
/// re-attributed multipliers to the source rows.
#[derive(Clone, Copy)]
struct Tightening {
    col: u32,
    /// The source row, with [`Tightening::UPPER`] and [`Tightening::EQUALITY`]
    /// in its two high bits.
    row_flags: u32,
    /// Source-row coefficient `a_{row,col}`.
    coef: f64,
}

impl Tightening {
    /// Tightened the upper bound (else the lower).
    const UPPER: u32 = 1 << 31;
    /// The source row is an equality (else an inequality).
    const EQUALITY: u32 = 1 << 30;

    fn new(col: usize, row: usize, is_equality: bool, coef: f64, is_upper: bool) -> Self {
        let (col, row) = (
            u32::try_from(col).expect("column index exceeds u32"),
            u32::try_from(row).expect("row index exceeds u32"),
        );
        assert!(row < Self::EQUALITY, "row index exceeds 2^30");
        let mut row_flags = row;
        if is_upper {
            row_flags |= Self::UPPER;
        }
        if is_equality {
            row_flags |= Self::EQUALITY;
        }
        Tightening {
            col,
            row_flags,
            coef,
        }
    }
    fn col(&self) -> usize {
        self.col as usize
    }
    fn row(&self) -> usize {
        (self.row_flags & !(Self::UPPER | Self::EQUALITY)) as usize
    }
    fn is_upper(&self) -> bool {
        self.row_flags & Self::UPPER != 0
    }
    fn is_equality(&self) -> bool {
        self.row_flags & Self::EQUALITY != 0
    }
}

/// A reversible presolve transaction. Each variant stores exactly what
/// postsolve needs to reconstruct the eliminated primal and dual.
///
/// Dropped *rows* (empty rows, duplicate rows) need no stack entry: they
/// are simply absent from the kept-row maps, so postsolve leaves their
/// dual at the zero initialization, which is the correct multiplier.
#[derive(Clone)]
enum Reduction {
    /// Variable `col` was fixed to `value` by the singleton equality row
    /// `eq_row` (coefficient `a_coef`). Postsolve restores `x[col] =
    /// value` and computes the row's multiplier from stationarity.
    FixedVar {
        col: usize,
        value: f64,
        eq_row: usize,
        a_coef: f64,
    },
    /// A column absent from `P`, `A`, `G` (linear-only) was fixed at
    /// `value` — its optimal box position given the sign of `c_col` —
    /// and dropped. Its reduced cost equals `c_col` (carried by the
    /// active variable bound).
    FreeColumnFixed { col: usize, value: f64 },
    /// A *free column singleton*: variable `col` is unbounded, absent
    /// from `P` and `G`, and appears in exactly one equality row
    /// `eq_row` (coefficient `a_coef`). It is substituted out via
    /// `x_col = (b_r − Σ_{j≠col} a_j x_j) / a_coef`, consuming the row.
    /// Postsolve recovers `x_col` from that expression and sets the
    /// consumed row's multiplier to the unique value `y_r = −c_col / a_coef`.
    FreeColSingleton {
        col: usize,
        eq_row: usize,
        a_coef: f64,
        /// `c_col`, used to recover `y_eq_row = −c_col / a_coef`.
        c_col: f64,
    },
    /// A **forcing constraint**: a row whose activity range touches its
    /// right-hand side, so the row can only hold at one vertex of the box,
    /// pinning every involved variable to a bound. The row is dropped and
    /// each variable fixed; postsolve recovers the row's multiplier and the
    /// pinned variables' bound multipliers (see [`Presolve::postsolve`]).
    ForcingRow {
        /// Original row index.
        row: usize,
        /// Equality row? (else inequality.)
        is_equality: bool,
        /// The forced-to vertex is the *max*-activity one (only possible
        /// for equalities); else the min-activity vertex.
        at_max: bool,
        /// Each pinned variable: `(col, coef, value, at_upper)`.
        cols: Vec<(usize, f64, f64, bool)>,
    },
    /// A **dominated column**: a variable absent from `P` and the
    /// equalities, appearing in inequalities `Gx ≤ h` with sign-definite
    /// coefficients that match the sign of its cost, so pushing it to one
    /// bound never hurts the objective *or* feasibility — it is optimal
    /// there. Fixed and dropped; its bound multiplier is its reduced cost,
    /// which the sign conditions make valid by construction (recovered in
    /// the global bound pass from where the variable lands).
    DominatedColumn { col: usize, value: f64 },
    /// **Doubleton-equality aggregation** (gh #494): a batch of two-variable
    /// equality rows `a₁·x + a₂·y = b`, each folding one of its columns onto
    /// the other as `x = α·y + β` with no anchoring requirement, iterated to
    /// a fixed point so alias chains collapse. Planned by
    /// [`pounce_presolve::linear_eq_plan`] — shared with the general NLP
    /// path rather than restated — and applied to `P`, `c`, `A`, `G` by
    /// `crate::aggregate::reduce`.
    ///
    /// Unlike every other variant this one is a whole pass, not a single
    /// elimination: the plan's chains and its reverse-sweep dual recovery
    /// are only meaningful together. So an aggregation always forms a
    /// **layer of its own** in `Presolve::chain` whose stack is exactly
    /// this one entry, and `Presolve::postsolve_once` hands that layer
    /// straight to `crate::aggregate::postsolve`.
    Aggregate {
        plan: Box<pounce_presolve::linear_eq_plan::EliminationPlan>,
    },
    /// An **implied-free column substituted out** (gh#1246): `col` appears in
    /// the equality row `eq_row` (coefficient `a_coef`), and that row, with
    /// the other columns' bounds, implies `col`'s own bounds, so the column is
    /// free in effect. It was replaced by `(b_r − Σ_{k≠col} a_rk x_k)/a_coef`
    /// in the objective and every other row, and the row consumed. Postsolve
    /// evaluates that expression and recovers the row's multiplier from the
    /// column's stationarity, exactly as for [`Reduction::FixedVar`]; the
    /// column's bound multipliers are then zero. See [`implied_free_once`].
    ImpliedFreeSub {
        col: usize,
        eq_row: usize,
        a_coef: f64,
    },
    /// A **convex-dominated column** (gh#1246): fixed at its finite lower
    /// bound `value` and dropped, because its column is a convex combination
    /// of two others that cost strictly less. See [`convex_dominance_once`].
    /// Like [`Reduction::DominatedColumn`], postsolve restores the value and
    /// the global bound recovery reads its multiplier off the reduced cost,
    /// which the strict margin makes nonnegative at every dual optimum.
    ConvexDominated { col: usize, value: f64 },
    /// An **LP fold** (gh#1246): the whole layer solves one LP over the
    /// classes of an equitable partition of the columns and rows, and lifts
    /// its answer back. A whole pass in one entry, like
    /// [`Reduction::Aggregate`], so it forms a layer of its own and
    /// `Presolve::postsolve_once` hands it to `crate::fold::postsolve`. See
    /// [`fold_once`].
    Fold { plan: Box<crate::fold::FoldPlan> },
    /// An **implied bound side removed** (gh#1246): the rows of the problem,
    /// with the box as it stood when this side was examined, already imply
    /// `col`'s upper (`is_upper`) or lower bound, so the reduced problem
    /// carries it as infinite. Only ever produced by [`relax_implied_bounds`],
    /// in a layer of its own whose stack holds nothing else. The column and
    /// every row are kept, so postsolve is the identity on `x`, `y`, `z`, and
    /// the global bound recovery re-derives the bound multipliers against the
    /// box with the side restored. The fields name the side for anyone
    /// inspecting a stack in a debugger; postsolve needs neither.
    #[allow(dead_code)]
    RedundantBound { col: usize, is_upper: bool },
}

/// What [`Presolve::project_warm`] did to a seed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConvexWarmReport {
    /// Seed dual mass on dropped equality rows (`Σ|y|`).
    pub dropped_eq_l1: f64,
    /// Seed dual mass on dropped inequality rows (`Σ|z|`).
    pub dropped_ineq_l1: f64,
    /// Seed primals clamped into the reduced box.
    pub x_clamped: usize,
    /// Chained layers folded through (1 for a single pass).
    pub layers: usize,
}

/// Hash of everything [`presolve`] decides on (dims plus every number).
/// Presolve is deterministic in its input, so a match means an identical
/// reduction and the recompute is skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvexPresolveFingerprint {
    hash: u64,
}

impl ConvexPresolveFingerprint {
    /// The combined hash, for logging.
    pub fn hash(&self) -> u64 {
        self.hash
    }
}

fn convex_mix(h: u64, v: u64) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    (h ^ v).wrapping_mul(PRIME)
}

fn convex_hash_f64(h: u64, v: f64) -> u64 {
    convex_mix(h, if v == 0.0 { 0u64 } else { v.to_bits() })
}

/// Fingerprint `prob` for presolve reuse.
pub fn convex_presolve_fingerprint(prob: &QpProblem) -> ConvexPresolveFingerprint {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = convex_mix(h, prob.n as u64);
    for v in prob
        .c
        .iter()
        .chain(prob.b.iter())
        .chain(prob.h.iter())
        .chain(prob.lb.iter())
        .chain(prob.ub.iter())
    {
        h = convex_hash_f64(h, *v);
    }
    for t in prob
        .p_lower
        .iter()
        .chain(prob.a.iter())
        .chain(prob.g.iter())
    {
        h = convex_mix(h, t.row as u64);
        h = convex_mix(h, t.col as u64);
        h = convex_hash_f64(h, t.val);
    }
    ConvexPresolveFingerprint { hash: h }
}

/// Captured presolve state: the reduced problem plus the transaction
/// stack and the index maps needed to expand a reduced solution back to
/// the original space.
#[derive(Clone)]
pub struct Presolve {
    /// The reduced problem to hand to the solver.
    pub reduced: QpProblem,
    /// Constant **this layer's** variable substitutions moved into the
    /// objective; the layer's reduced objective plus this equals the
    /// objective of the problem the layer was built from.
    ///
    /// For an iterated presolve the wrapper performs no substitution of its
    /// own — the offsets live one per layer in `chain` — so this is `0.0`
    /// there and reading it as the reduction's total is wrong (gh #697).
    /// [`Presolve::obj_offset`] is that total; keep this field private so
    /// nothing outside can confuse the two.
    layer_obj_offset: f64,
    /// Original problem dimensions.
    orig_n: usize,
    orig_m_eq: usize,
    orig_m_ineq: usize,
    /// `kept_cols[reduced_col] = orig_col`.
    kept_cols: Vec<usize>,
    /// `kept_eq[reduced_eq_row] = orig_eq_row`.
    kept_eq: Vec<usize>,
    /// `kept_ineq[reduced_ineq_row] = orig_ineq_row`.
    kept_ineq: Vec<usize>,
    /// The bounds this layer tightened, in the order it derived them
    /// ([`Tightening`]). Empty for every layer but a catalog pass.
    tightened: Vec<Tightening>,
    /// For a chain layer, what its round changed ([`Undo`]); the layer's
    /// input and its `kept_*` maps are rebuilt from it, and those maps are
    /// not stored. Read the maps through [`Self::kept`].
    undo: Option<Box<Undo>>,
    /// For a fixpoint wrapper, the view of `reduced`'s matrices: where the
    /// backward walk of [`Self::postsolve`] starts.
    tail: Option<View>,
    /// The problem this layer reduced, for its postsolve. Inside a fixpoint
    /// chain this is a view sharing its matrices and unchanged vectors with
    /// the neighbouring layers (gh#1246); see [`Orig`].
    orig: Orig,
    /// The reduced problem's dimensions, once `reduced` has been moved on to
    /// the next layer ([`Self::take_reduced`]). `None` while `reduced` itself
    /// is intact.
    red_shape: Option<RedShape>,
    stack: Vec<Reduction>,
    /// For an *iterated* presolve, the ordered single-pass layers
    /// (`L0, L1, …`) whose composition this object represents; empty for a
    /// single pass. `reduced` is then the final layer's reduced problem and
    /// `postsolve` folds the layers in reverse. The single-pass fields
    /// above are unused in that case.
    chain: Vec<Presolve>,
    /// An infeasibility claim the full catalog raised that the confirming
    /// re-derivation would not reproduce, so it was discarded and this
    /// reduction returned instead (gh #523). `None` on the normal path. Read
    /// it with [`Presolve::discarded_infeasibility`].
    discarded_infeasibility: Option<InfeasibleTrigger>,
    /// Why the fixpoint iteration stopped (gh #527). Read it with
    /// [`PresolveStats::exit`]; `Fixpoint` for a single pass, which by
    /// definition did not run out of anything.
    exit: FixpointExit,
    /// Postsolve a Farkas ray rather than an optimal point (gh#1181): set
    /// only on the objective-free copy [`Presolve::postsolve_farkas`] builds.
    /// Every bound-activity test postsolve makes against the lifted `x` is
    /// replaced by "the bound is finite", because a ray has no point to be
    /// active at — see that function.
    ray: bool,
}

/// What a layer keeps of the problem it reduced (gh#1246).
///
/// # Why a layer does not own a copy
///
/// Each fixpoint layer used to keep `orig: QpProblem`, a full clone of the
/// problem it reduced, and a chain runs to [`presolve_fixpoint`]'s 32 layers.
/// On a 4 M-nonzero LP whose bounds propagate along long chains that retained
/// 5.4 GB, about 55 times the model; the Mittelmann LPs `dlr1`, `dlr2`,
/// `thk_48` and `thk_63` ran out of memory inside presolve. A round usually
/// changes a few thousand entries of a problem with millions, so almost all
/// of each copy repeated the one before it.
///
/// A layer inside a chain therefore keeps an [`Undo`]: only what its round
/// changed. Postsolve walks the chain backward from the final reduced
/// problem, rebuilding each layer's input from the one after it
/// ([`Undo::backward`]), and materializes one layer's problem at a time.
#[derive(Clone)]
enum Orig {
    /// Not stored: a fixpoint wrapper, or a chain layer (see [`Undo`]).
    Unset,
    /// A standalone layer: a single pass, or a chain of one.
    Owned(QpProblem),
}

/// The triplets a run of layers restricts.
struct BaseMats {
    n: usize,
    m_eq: usize,
    m_ineq: usize,
    p_lower: Vec<Triplet>,
    a: Vec<Triplet>,
    g: Vec<Triplet>,
}

/// A layer's matrices as a restriction of `base`: its columns and rows are
/// the listed base indices, in order; `None` keeps every index of that kind.
///
/// The catalog's reductions hand on such a restriction of their own matrices:
/// fixing, substituting, dropping, merging and forcing remove rows and columns
/// but never rewrite a surviving coefficient (`dedup_rows` keeps one row of
/// each parallel group verbatim; `build_rows` only merges duplicates and moves
/// fixed columns into the right-hand side). Aggregation and implied-free
/// substitution do rewrite coefficients, of the rows that held an eliminated
/// column; those rows' new contents go in `patch`, which overrides the base
/// row. Debug builds check at every layer that the view reproduces the
/// layer's output ([`Track::adopt`]).
#[derive(Clone)]
struct View {
    base: Arc<BaseMats>,
    cols: Option<Arc<Vec<u32>>>,
    eq: Option<Arc<Vec<u32>>>,
    ineq: Option<Arc<Vec<u32>>>,
    patch: Option<Arc<Patch>>,
}

/// Rows a coefficient-rewriting layer changed, over its base's indices (rows
/// and columns alike), linked to the patch of the view it was applied to.
///
/// # Why not a new base (gh#1246)
///
/// A rewriting layer used to start a new base: a full copy of the matrices,
/// retained for the life of the chain. On `dlr1` (20 M nonzeros) that was
/// about 590 MB per aggregation or substitution layer, even for one that
/// eliminated 41 columns, and every other round has one. The chain hit its
/// memory budget after 4 of the 32 layers it otherwise takes, handing the
/// solver 1.24 M rows where the full chain reaches 0.89 M. A patch costs what
/// the layer rewrote.
///
/// `P` is patched the same way, by the row index of its triplets as stored
/// (an aggregation on a QP rewrites the Hessian rows of the columns it folds).
struct Patch {
    parent: Option<Arc<Patch>>,
    /// Indexed by [`Patch::EQ`], [`Patch::INEQ`], [`Patch::P`].
    rows: [HashMap<u32, Box<[(u32, f64)]>>; 3],
}

impl Patch {
    const EQ: usize = 0;
    const INEQ: usize = 1;
    const P: usize = 2;

    fn bytes(&self) -> usize {
        self.rows
            .iter()
            .flat_map(|m| m.values())
            .map(|r| 40 + 16 * r.len())
            .sum()
    }

    /// The newest content of every patched row of one `kind`, over the whole
    /// chain of patches.
    fn rows(this: &Option<Arc<Patch>>, kind: usize) -> HashMap<u32, &[(u32, f64)]> {
        let mut out: HashMap<u32, &[(u32, f64)]> = HashMap::new();
        let mut cur = this.as_deref();
        while let Some(p) = cur {
            for (&r, entries) in &p.rows[kind] {
                out.entry(r).or_insert(&entries[..]);
            }
            cur = p.parent.as_deref();
        }
        out
    }
}

/// A layer's dense data plus the view of its matrices: everything needed to
/// materialize the problem.
#[derive(Clone)]
struct State {
    c: Vec<f64>,
    b: Vec<f64>,
    h: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    view: View,
}

/// What a chain layer changed, so its input can be rebuilt from its output.
///
/// Indices in `gone_*` are in the layer's input space, ascending, with the
/// dropped entry's data and base index; `d_*` are the surviving entries whose
/// value changed, by reduced index, with the value before ([`Diffs`]).
/// `prev_view` is set when the layer rewrites coefficients (an aggregation or
/// a substitution), and is the input's view: the output's adds a [`Patch`].
#[derive(Clone, Default)]
struct Undo {
    gone_cols: Vec<u32>,
    gone_cols_base: Vec<u32>,
    gone_c: Vec<f64>,
    gone_lb: Vec<f64>,
    gone_ub: Vec<f64>,
    gone_eq: Vec<u32>,
    gone_eq_base: Vec<u32>,
    gone_b: Vec<f64>,
    gone_ineq: Vec<u32>,
    gone_ineq_base: Vec<u32>,
    gone_h: Vec<f64>,
    d_c: Diffs,
    d_lb: Diffs,
    d_ub: Diffs,
    d_b: Diffs,
    d_h: Diffs,
    prev_view: Option<View>,
}

/// The entries of one vector a layer changed: reduced index and the value
/// before the layer, as two arrays (12 bytes an entry).
///
/// The backward walk restores `before` and needs nothing else. These records
/// are most of what a chain retains on a model whose bounds propagate along
/// long chains — every round re-tightens a share of the box — so they once
/// also carried the `after` value, which nothing read, as a padded
/// `(u32, f64, f64)` of 24 bytes (gh#1246).
#[derive(Clone, Default)]
struct Diffs {
    idx: Vec<u32>,
    before: Vec<f64>,
}

impl Diffs {
    fn len(&self) -> usize {
        self.idx.len()
    }
    fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }
}

/// The reduced problem's dimensions, once the problem itself has moved on
/// ([`Presolve::take_reduced`]).
#[derive(Clone)]
struct RedShape {
    n: usize,
    m_eq: usize,
    m_ineq: usize,
}

/// `0..len` without the ascending indices in `gone`.
fn complement(len: usize, gone: &[u32]) -> Vec<usize> {
    let mut out = Vec::with_capacity(len - gone.len());
    let mut g = 0;
    for i in 0..len {
        if g < gone.len() && gone[g] as usize == i {
            g += 1;
        } else {
            out.push(i);
        }
    }
    out
}

impl View {
    fn of(prob: &QpProblem) -> Self {
        View {
            base: Arc::new(BaseMats {
                n: prob.n,
                m_eq: prob.m_eq(),
                m_ineq: prob.m_ineq(),
                p_lower: prob.p_lower.clone(),
                a: prob.a.clone(),
                g: prob.g.clone(),
            }),
            cols: None,
            eq: None,
            ineq: None,
            patch: None,
        }
    }

    /// The problem `st` describes. With `no_objective` the cost and `P` are
    /// dropped ([`Presolve::postsolve_farkas`]).
    fn materialize(st: &State, no_objective: bool) -> QpProblem {
        let v = &st.view;
        let inverse = |map: &Option<Arc<Vec<u32>>>, len: usize| -> Option<Vec<u32>> {
            map.as_ref().map(|m| {
                let mut inv = vec![u32::MAX; len];
                for (i, &b) in m.iter().enumerate() {
                    inv[b as usize] = i as u32;
                }
                inv
            })
        };
        let base = &*v.base;
        let col = inverse(&v.cols, base.n);
        let eq = inverse(&v.eq, base.m_eq);
        let ineq = inverse(&v.ineq, base.m_ineq);
        let at = |inv: &Option<Vec<u32>>, i: usize| -> Option<usize> {
            match inv {
                None => Some(i),
                Some(inv) => (inv[i] != u32::MAX).then_some(inv[i] as usize),
            }
        };
        let restrict = |ts: &[Triplet], rows: &Option<Vec<u32>>| -> Vec<Triplet> {
            ts.iter()
                .filter_map(|t| Some(Triplet::new(at(rows, t.row)?, at(&col, t.col)?, t.val)))
                .collect()
        };
        // A patched row replaces the base row of the same index: the base
        // row's triplets are skipped and the patch's appended, in row order.
        let restrict_patched = |ts: &[Triplet], rows: &Option<Vec<u32>>, kind: usize| {
            let patched = Patch::rows(&v.patch, kind);
            if patched.is_empty() {
                return restrict(ts, rows);
            }
            let mut out: Vec<Triplet> = ts
                .iter()
                .filter(|t| !patched.contains_key(&(t.row as u32)))
                .filter_map(|t| Some(Triplet::new(at(rows, t.row)?, at(&col, t.col)?, t.val)))
                .collect();
            let mut keys: Vec<u32> = patched.keys().copied().collect();
            keys.sort_unstable();
            for r in keys {
                let Some(row) = at(rows, r as usize) else {
                    continue;
                };
                for &(c, val) in patched[&r] {
                    if let Some(c) = at(&col, c as usize) {
                        out.push(Triplet::new(row, c, val));
                    }
                }
            }
            out
        };
        QpProblem {
            n: st.c.len(),
            p_lower: if no_objective {
                Vec::new()
            } else {
                restrict_patched(&base.p_lower, &col, Patch::P)
            },
            c: if no_objective {
                vec![0.0; st.c.len()]
            } else {
                st.c.clone()
            },
            a: restrict_patched(&base.a, &eq, Patch::EQ),
            b: st.b.clone(),
            g: restrict_patched(&base.g, &ineq, Patch::INEQ),
            h: st.h.clone(),
            lb: st.lb.clone(),
            ub: st.ub.clone(),
        }
    }
}

impl Undo {
    /// What a layer changed in going from `orig` (viewed as `view`) to
    /// `next`, given its `kept` maps; and the view of `next`.
    fn record(
        orig: &QpProblem,
        view: &View,
        next: &QpProblem,
        kept: [&[usize]; 3],
        rewrites: bool,
    ) -> (Undo, View) {
        let gone = |len: usize, kept: &[usize]| -> Vec<u32> {
            let mut out = Vec::with_capacity(len - kept.len());
            let mut k = 0;
            for i in 0..len {
                if k < kept.len() && kept[k] == i {
                    k += 1;
                } else {
                    out.push(i as u32);
                }
            }
            out
        };
        let base_of = |map: &Option<Arc<Vec<u32>>>, i: u32| -> u32 {
            match map {
                None => i,
                Some(m) => m[i as usize],
            }
        };
        let pick = |v: &[f64], idx: &[u32], dflt: f64| -> Vec<f64> {
            idx.iter()
                .map(|&i| v.get(i as usize).copied().unwrap_or(dflt))
                .collect()
        };
        let diff = |before: &[f64], after: &[f64], kept: &[usize], dflt_b: f64, dflt_a: f64| {
            let mut d = Diffs::default();
            for (i, &k) in kept.iter().enumerate() {
                let o = before.get(k).copied().unwrap_or(dflt_b);
                let n = after.get(i).copied().unwrap_or(dflt_a);
                if o.to_bits() != n.to_bits() {
                    d.idx.push(i as u32);
                    d.before.push(o);
                }
            }
            d.idx.shrink_to_fit();
            d.before.shrink_to_fit();
            d
        };
        let ninf = crate::qp::NEG_INF;
        let pinf = crate::qp::POS_INF;
        let gone_cols = gone(orig.n, kept[0]);
        let gone_eq = gone(orig.m_eq(), kept[1]);
        let gone_ineq = gone(orig.m_ineq(), kept[2]);
        let undo = Undo {
            gone_cols_base: gone_cols.iter().map(|&i| base_of(&view.cols, i)).collect(),
            gone_c: pick(&orig.c, &gone_cols, 0.0),
            gone_lb: pick(&orig.lb, &gone_cols, ninf),
            gone_ub: pick(&orig.ub, &gone_cols, pinf),
            gone_eq_base: gone_eq.iter().map(|&i| base_of(&view.eq, i)).collect(),
            gone_b: pick(&orig.b, &gone_eq, 0.0),
            gone_ineq_base: gone_ineq.iter().map(|&i| base_of(&view.ineq, i)).collect(),
            gone_h: pick(&orig.h, &gone_ineq, 0.0),
            d_c: diff(&orig.c, &next.c, kept[0], 0.0, 0.0),
            d_lb: diff(&orig.lb, &next.lb, kept[0], ninf, ninf),
            d_ub: diff(&orig.ub, &next.ub, kept[0], pinf, pinf),
            d_b: diff(&orig.b, &next.b, kept[1], 0.0, 0.0),
            d_h: diff(&orig.h, &next.h, kept[2], 0.0, 0.0),
            gone_cols,
            gone_eq,
            gone_ineq,
            prev_view: rewrites.then(|| view.clone()),
        };
        let compose = |map: &Option<Arc<Vec<u32>>>, kept: &[usize], len: usize| {
            if kept.len() == len {
                return map.clone();
            }
            Some(Arc::new(match map {
                None => kept.iter().map(|&k| k as u32).collect(),
                Some(m) => kept.iter().map(|&k| m[k]).collect(),
            }))
        };
        let patch = if rewrites {
            Self::patch_of(orig, view, next, kept)
        } else {
            view.patch.clone()
        };
        let next_view = View {
            base: Arc::clone(&view.base),
            cols: compose(&view.cols, kept[0], orig.n),
            eq: compose(&view.eq, kept[1], orig.m_eq()),
            ineq: compose(&view.ineq, kept[2], orig.m_ineq()),
            patch,
        };
        (undo, next_view)
    }

    /// The patch a coefficient-rewriting layer adds to `view`: every row of
    /// `next` that differs from its input row restricted to the kept columns
    /// (which is what the view would reproduce without it), and `P` when that
    /// differs. In base indices.
    fn patch_of(
        orig: &QpProblem,
        view: &View,
        next: &QpProblem,
        kept: [&[usize]; 3],
    ) -> Option<Arc<Patch>> {
        let mut col_new = vec![u32::MAX; orig.n];
        for (j, &c) in kept[0].iter().enumerate() {
            col_new[c] = j as u32;
        }
        let base_col = |j: usize| -> u32 {
            let c = kept[0][j];
            match &view.cols {
                None => c as u32,
                Some(m) => m[c],
            }
        };
        let canon = |mut v: Vec<(usize, f64)>| {
            let k = merge_sort_slice(&mut v);
            v.truncate(k);
            v
        };
        let rows_changed = |before: &[Triplet],
                            after: &[Triplet],
                            m_in: usize,
                            kept_rows: &[usize],
                            map: &Option<Arc<Vec<u32>>>|
         -> HashMap<u32, Box<[(u32, f64)]>> {
            let (b, a) = (
                RowLists::of(before, m_in),
                RowLists::of(after, kept_rows.len()),
            );
            let mut out = HashMap::new();
            for (r, &k) in kept_rows.iter().enumerate() {
                let was = canon(
                    b[k].iter()
                        .filter(|&&(c, _)| col_new[c] != u32::MAX)
                        .map(|&(c, v)| (col_new[c] as usize, v))
                        .collect(),
                );
                let now = canon(a[r].to_vec());
                let same = was.len() == now.len()
                    && was
                        .iter()
                        .zip(&now)
                        .all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits());
                if !same {
                    let base_row = match map {
                        None => k as u32,
                        Some(m) => m[k],
                    };
                    let entries: Box<[(u32, f64)]> =
                        a[r].iter().map(|&(c, v)| (base_col(c), v)).collect();
                    out.insert(base_row, entries);
                }
            }
            out
        };
        let eq = rows_changed(&orig.a, &next.a, orig.m_eq(), kept[1], &view.eq);
        let ineq = rows_changed(&orig.g, &next.g, orig.m_ineq(), kept[2], &view.ineq);
        // `P`'s rows are its columns: a row of `next`'s `P` comes from the
        // input row of the column it keeps, at that column's base index.
        let p = rows_changed(&orig.p_lower, &next.p_lower, orig.n, kept[0], &view.cols);
        if eq.is_empty() && ineq.is_empty() && p.is_empty() {
            return view.patch.clone();
        }
        Some(Arc::new(Patch {
            parent: view.patch.clone(),
            rows: [eq, ineq, p],
        }))
    }

    /// The layer's input, rebuilt from its output `st` (dimensions `dims` of
    /// the input).
    fn backward(&self, st: &State, dims: (usize, usize, usize)) -> State {
        let (n, m_eq, m_ineq) = dims;
        let box_present = !st.lb.is_empty()
            || !st.ub.is_empty()
            || !self.d_lb.is_empty()
            || !self.d_ub.is_empty()
            || self.gone_lb.iter().any(|&v| v > -BOUND_INF)
            || self.gone_ub.iter().any(|&v| v < BOUND_INF);
        let expand = |red: &[f64], gone: &[u32], vals: &[f64], len: usize, d: &Diffs, dflt: f64| {
            let mut out = Vec::with_capacity(len);
            let (mut g, mut r) = (0, 0);
            let mut pos = Vec::with_capacity(len - gone.len()); // reduced index → input index
            for i in 0..len {
                if g < gone.len() && gone[g] as usize == i {
                    out.push(vals[g]);
                    g += 1;
                } else {
                    out.push(red.get(r).copied().unwrap_or(dflt));
                    pos.push(i);
                    r += 1;
                }
            }
            for (&i, &before) in d.idx.iter().zip(&d.before) {
                out[pos[i as usize]] = before;
            }
            out
        };
        let expand_map =
            |map: &Option<Arc<Vec<u32>>>, gone: &[u32], gone_base: &[u32], len: usize| {
                if gone.is_empty() {
                    return map.clone();
                }
                let mut out = Vec::with_capacity(len);
                let (mut g, mut r) = (0, 0u32);
                for i in 0..len {
                    if g < gone.len() && gone[g] as usize == i {
                        out.push(gone_base[g]);
                        g += 1;
                    } else {
                        out.push(match map {
                            None => r,
                            Some(m) => m[r as usize],
                        });
                        r += 1;
                    }
                }
                Some(Arc::new(out))
            };
        let view = match &self.prev_view {
            Some(v) => v.clone(),
            None => View {
                base: Arc::clone(&st.view.base),
                cols: expand_map(&st.view.cols, &self.gone_cols, &self.gone_cols_base, n),
                eq: expand_map(&st.view.eq, &self.gone_eq, &self.gone_eq_base, m_eq),
                ineq: expand_map(&st.view.ineq, &self.gone_ineq, &self.gone_ineq_base, m_ineq),
                patch: st.view.patch.clone(),
            },
        };
        let (lb, ub) = if box_present {
            (
                expand(
                    &st.lb,
                    &self.gone_cols,
                    &self.gone_lb,
                    n,
                    &self.d_lb,
                    crate::qp::NEG_INF,
                ),
                expand(
                    &st.ub,
                    &self.gone_cols,
                    &self.gone_ub,
                    n,
                    &self.d_ub,
                    crate::qp::POS_INF,
                ),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        State {
            c: expand(&st.c, &self.gone_cols, &self.gone_c, n, &self.d_c, 0.0),
            b: expand(&st.b, &self.gone_eq, &self.gone_b, m_eq, &self.d_b, 0.0),
            h: expand(&st.h, &self.gone_ineq, &self.gone_h, m_ineq, &self.d_h, 0.0),
            lb,
            ub,
            view,
        }
    }

    fn bytes(&self) -> usize {
        4 * (self.gone_cols.len() * 2 + self.gone_eq.len() * 2 + self.gone_ineq.len() * 2)
            + 8 * (self.gone_cols.len() * 3 + self.gone_eq.len() + self.gone_ineq.len())
            + 12 * (self.d_c.len()
                + self.d_lb.len()
                + self.d_ub.len()
                + self.d_b.len()
                + self.d_h.len())
    }
}

/// How much memory a fixpoint chain may retain (gh#1246): three times the
/// input problem, and never less than 256 MiB. Past it the loop stops with
/// [`FixpointExit::MemoryCap`].
///
/// With [`Undo`] records and [`Patch`]es a layer retains only what its round
/// changed, so on every model measured the chain stays far below this; it is
/// a backstop against a model whose every round rewrites most of its rows.
fn chain_memory_budget(prob: &QpProblem) -> usize {
    (3 * problem_bytes(prob)).max(256 << 20)
}

fn problem_bytes(p: &QpProblem) -> usize {
    let t = std::mem::size_of::<Triplet>();
    (p.p_lower.len() + p.a.len() + p.g.len()) * t
        + (p.c.len() + p.b.len() + p.h.len() + p.lb.len() + p.ub.len()) * 8
}

/// Follows `current` through a fixpoint: the view of its matrices, and the
/// bytes the chain retains so far.
struct Track {
    view: View,
    retained: usize,
}

impl Track {
    fn of(prob: &QpProblem) -> Self {
        Track {
            view: View::of(prob),
            retained: problem_bytes(prob),
        }
    }

    /// Record what `layer` changed in reducing `orig` to `next`, drop the
    /// layer's index maps (the record rebuilds them), and move the track on
    /// to `next`. `rewrites` marks a layer that rewrites coefficients (an
    /// aggregation or a substitution), whose changed rows go in a [`Patch`].
    fn adopt(&mut self, layer: &mut Presolve, orig: &QpProblem, next: &QpProblem, rewrites: bool) {
        let (undo, next_view) = Undo::record(
            orig,
            &self.view,
            next,
            [&layer.kept_cols, &layer.kept_eq, &layer.kept_ineq],
            rewrites,
        );
        // The invariant everything here rests on, checked in debug builds on
        // every problem small enough to afford it, which is every test: the
        // record rebuilds the input exactly, and the view reproduces the
        // output.
        #[cfg(debug_assertions)]
        if orig.a.len() + orig.g.len() + orig.p_lower.len() < 200_000 {
            let out = State {
                c: next.c.clone(),
                b: next.b.clone(),
                h: next.h.clone(),
                lb: next.lb.clone(),
                ub: next.ub.clone(),
                view: next_view.clone(),
            };
            assert!(
                same_problem(&View::materialize(&out, false), next),
                "a presolve layer's view does not reproduce its reduced problem"
            );
            let back = undo.backward(&out, (orig.n, orig.m_eq(), orig.m_ineq()));
            assert!(
                same_problem(&View::materialize(&back, false), orig),
                "a presolve layer's undo record does not rebuild its input"
            );
        }
        self.retained += undo.bytes()
            + layer.stack.len() * std::mem::size_of::<Reduction>()
            + layer.tightened.len() * std::mem::size_of::<Tightening>();
        // A rewriting layer retains the rows it patched (gh#1246), not a copy.
        if rewrites
            && let Some(p) = &next_view.patch
            && !self.view.patch.as_ref().is_some_and(|q| Arc::ptr_eq(p, q))
        {
            self.retained += p.bytes();
        }
        layer.kept_cols = Vec::new();
        layer.kept_eq = Vec::new();
        layer.kept_ineq = Vec::new();
        // The stack is retained for the life of the chain, and a pass grows it
        // by doubling: without this a layer can hold up to twice its entries
        // (gh#1246).
        layer.stack.shrink_to_fit();
        layer.tightened.shrink_to_fit();
        layer.undo = Some(Box::new(undo));
        layer.red_shape = Some(RedShape {
            n: next.n,
            m_eq: next.m_eq(),
            m_ineq: next.m_ineq(),
        });
        self.view = next_view;
    }
}

/// Do `a` and `b` describe the same problem? Triplets are compared as the
/// operator they define: duplicates summed, exact zeros dropped, order free.
#[cfg(debug_assertions)]
fn same_problem(a: &QpProblem, b: &QpProblem) -> bool {
    fn canon(ts: &[Triplet]) -> Vec<(usize, usize, u64)> {
        let mut m: HashMap<(usize, usize), f64> = HashMap::new();
        for t in ts {
            *m.entry((t.row, t.col)).or_insert(0.0) += t.val;
        }
        let mut v: Vec<_> = m
            .into_iter()
            .filter(|&(_, x)| x != 0.0)
            .map(|((r, c), x)| (r, c, x.to_bits()))
            .collect();
        v.sort_unstable();
        v
    }
    let boxes = |p: &QpProblem| -> (Vec<u64>, Vec<u64>) {
        (
            (0..p.n).map(|i| p.lb_of(i).to_bits()).collect(),
            (0..p.n).map(|i| p.ub_of(i).to_bits()).collect(),
        )
    };
    a.n == b.n
        && a.c == b.c
        && a.b == b.b
        && a.h == b.h
        && boxes(a) == boxes(b)
        && canon(&a.p_lower) == canon(&b.p_lower)
        && canon(&a.a) == canon(&b.a)
        && canon(&a.g) == canon(&b.g)
}

/// Coefficients are treated as nonzero unless exactly 0.0.
const ZERO_TOL: f64 = 0.0;
/// Slack allowed when checking a fixed value against its variable box.
const BOUND_FEAS_TOL: f64 = 1e-9;
/// Slack allowed in activity-bound comparisons (redundancy / feasibility).
const ACTIVITY_TOL: f64 = 1e-9;
/// How far a **forcing** reduction may be wrong about where it pins a
/// variable before the pin stops counting as a deduction (gh #523).
///
/// A forcing row's vertex is only ever recognized to within [`ACTIVITY_TOL`],
/// so a residual gap of that size survives the test — and the row can still
/// spend it. Spent on one variable it moves that variable `gap / |coefⱼ|` off
/// the bound the pin claims it must sit at, which for a small coefficient is
/// orders of magnitude more than the gap that licensed the pin. Matching
/// [`BOUND_FEAS_TOL`] keeps a pinned value inside the same window presolve
/// judges every other fixed value's box feasibility by. See
/// [`forcing_pin_is_tight`].
const FORCING_PIN_TOL: f64 = BOUND_FEAS_TOL;
/// Relative slack allowed when a row emptied by substitution is checked for
/// feasibility (`0 = rhs` / `0 ≤ rhs`). Scaled by the size of the terms that
/// cancelled, because that is where the residual's rounding error lives —
/// judging it against exact zero declares a redundant equality inconsistent
/// at one ULP (gh#496). Matches [`ACTIVITY_TOL`], the same feasibility
/// question asked of a row that kept its coefficients, and sits far above
/// accumulated `f64` cancellation yet far below any real conflict.
pub(crate) const EMPTY_ROW_TOL: f64 = 1e-9;

/// Whether a row given without a variable in it is out by more than
/// [`EMPTY_ROW_TOL`], as the solve without presolve judges it. A combination of
/// rows less itself can leave `0 = 5.6e-17`.
fn empty_row_violated(by: f64) -> bool {
    by > EMPTY_ROW_TOL * (1.0 + by.abs())
}
/// How close `x_i` must be to a box bound to count it *active* when
/// recovering bound multipliers. Looser than [`BOUND_FEAS_TOL`] because an
/// interior-point solve only drives a variable to within ~1e-8 of a bound,
/// not to machine zero; interior variables sit far further away.
///
/// Applied **relative to the bound's magnitude** — see [`at_bound`]. The
/// "~1e-8" above is a relative statement, and reading it as an absolute
/// window silently loses the multiplier of any bound bigger than about `1e4`.
pub(crate) const ACTIVE_BOUND_TOL: f64 = 1e-6;

/// Is `x` sitting *on* the bound `b`?
///
/// The window scales with the bound: an interior-point solve stops a relative
/// ~1e-8 short of a bound, which is an absolute `5e-3` when the bound is
/// `5e5`. Judged against a fixed `1e-6` such a variable reads as interior, and
/// every rule keyed on this — the global bound-multiplier recovery below, and
/// the tightened-bound re-attribution that reads its output — concludes the
/// bound is slack and reports its multiplier as **zero**. That is a wrong dual
/// on an ordinary model, not an edge case: `min x² − 4u·x` boxed at `x ≤ u`
/// lost its bound multiplier for every `u ≳ 1e4` while still reporting
/// `Optimal`, and it reaches `.sol` as `ipopt_zL_out`/`ipopt_zU_out` and as
/// the dual of any constraint row that became a bound.
///
/// Widening is safe: a genuinely interior variable sits far outside even the
/// scaled window, and both callers additionally require the reduced cost to
/// have the sign that bound could produce, so a misread would have to carry a
/// correctly-signed nonzero gradient to do any harm.
pub(crate) fn at_bound(x: f64, b: f64) -> bool {
    (x - b).abs() <= ACTIVE_BOUND_TOL * (1.0 + b.abs())
}

/// Group nonzero entries by row index: `out[row] = [(col, val), …]`.
pub(crate) fn group_by_row(triplets: &[Triplet], m: usize) -> Vec<Vec<(usize, f64)>> {
    let mut out = vec![Vec::new(); m];
    for t in triplets {
        if t.val != ZERO_TOL {
            out[t.row].push((t.col, t.val));
        }
    }
    out
}

/// Nonzero entries grouped by row, stored flat (compressed sparse rows):
/// `rows[r]` is row `r`'s `(col, val)` list, in triplet order, exactly as
/// [`group_by_row`] returns it.
///
/// One allocation for the entries and one for the offsets, where
/// [`group_by_row`] makes one `Vec` per row, each with its own header,
/// allocator overhead and doubling slack. On short rows that overhead is as
/// large as the entries themselves, and [`presolve_once`] groups both `A` and
/// `G` every round (gh#1246, presolve memory on the large Mittelmann LPs).
pub(crate) struct RowLists {
    start: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl RowLists {
    pub(crate) fn of(triplets: &[Triplet], m: usize) -> Self {
        let mut start = vec![0usize; m + 1];
        for t in triplets {
            if t.val != ZERO_TOL {
                start[t.row + 1] += 1;
            }
        }
        for r in 0..m {
            start[r + 1] += start[r];
        }
        let mut fill = start.clone();
        let mut entries = vec![(0usize, 0.0f64); start[m]];
        for t in triplets {
            if t.val != ZERO_TOL {
                entries[fill[t.row]] = (t.col, t.val);
                fill[t.row] += 1;
            }
        }
        RowLists { start, entries }
    }
}

impl std::ops::Index<usize> for RowLists {
    type Output = [(usize, f64)];
    fn index(&self, r: usize) -> &[(usize, f64)] {
        &self.entries[self.start[r]..self.start[r + 1]]
    }
}

/// Minimum and maximum of `Σ a_j x_j` over the variable box, given each
/// variable's effective lower/upper bound. An infinite contribution
/// makes the corresponding extreme `±∞`.
fn activity<L, U>(row: &[(usize, f64)], lb: &L, ub: &U) -> (f64, f64)
where
    L: Fn(usize) -> f64,
    U: Fn(usize) -> f64,
{
    let mut amin = 0.0;
    let mut amax = 0.0;
    for &(c, a) in row {
        let (lo, hi) = (lb(c), ub(c));
        if a > 0.0 {
            amin += a * lo; // a>0: min at lower bound
            amax += a * hi;
        } else {
            amin += a * hi; // a<0: min at upper bound
            amax += a * lo;
        }
    }
    (amin, amax)
}

/// Does a row whose activity range *touches* its right-hand side to within
/// [`ACTIVITY_TOL`] really **force** its variables onto the touched vertex?
///
/// `gap` is the leftover activity at the vertex (`b − amin` for a row pinned
/// to its min vertex, `amax − b` for the max vertex, `h − amin` for a `≤`
/// row); the forcing test accepted the row because `|gap| ≤ ACTIVITY_TOL`.
/// A *genuine* forcing row has `gap == 0`: the vertex is the only point of
/// the box the row admits, so pinning every variable there is a deduction.
/// A merely-near-zero gap is not. The row can still spend that activity, and
/// spending all of it on variable `j` moves it `gap / |coefⱼ|` off the bound
/// the pin claims it must occupy — capped by `j`'s own box width, since it
/// cannot leave its box either way.
///
/// With a small coefficient, or a box that bound tightening has already
/// narrowed toward rounding-noise width, that displacement runs orders of
/// magnitude past the gap that licensed it. The pin is then not a deduction
/// but a guess: it fixes variables at values the feasible set does not
/// require, and the next row those variables appear in reads as
/// contradictory — a **false primal infeasibility** on a feasible problem.
///
/// That is exactly gh #523 (netlib `bore3d` / Maros-Mészáros `QBORE3D`),
/// where a gap of `6.3e-10` on a row with coefficients `−1.14e-1` and
/// `−5.7e-3` pinned two variables `4.8e-9` and `1.5e-8` away from their true
/// values, and a later row emptied by those fixings was declared inconsistent
/// by `2.0e-8`.
///
/// So a forcing row must clear a stronger bar than "the gap is small": the
/// gap must be small enough that **every** pinned variable lands within
/// [`FORCING_PIN_TOL`] of where the pin says it is.
fn forcing_pin_is_tight<L, U>(row: &[(usize, f64)], gap: f64, lb: &L, ub: &U) -> bool
where
    L: Fn(usize) -> f64,
    U: Fn(usize) -> f64,
{
    // A gap the wrong side of zero means the vertex slightly *violates* the
    // right-hand side (the activity screen tolerates that much before calling
    // the row infeasible); there is no leftover activity to spend, so the
    // displacement it licenses is zero, not negative.
    let gap = gap.max(0.0);
    row.iter().all(|&(c, coef)| {
        // Coefficients reaching here are nonzero (`group_by_row` drops exact
        // zeros), so the division is safe.
        let displacement = (gap / coef.abs()).min(ub(c) - lb(c));
        displacement <= FORCING_PIN_TOL
    })
}

/// A single constraint row in the reduced column space, tagged with its
/// original row index. Used for duplicate detection and final assembly.
struct Row {
    /// Where the row's `(reduced_col, value)` pairs sit in its
    /// [`RowSet::coeffs`]: `start..start + len`, sorted by column, duplicates
    /// merged.
    start: usize,
    len: usize,
    rhs: f64,
    orig: usize,
    /// Magnitude of the largest term that went into `rhs` — the original
    /// `|b|` and every substituted `|aⱼ vⱼ|`. This is the scale the
    /// subtraction's rounding error lives on, so it is what an emptied
    /// row's residual must be judged against (see [`build_rows`]); a row
    /// that keeps coefficients never consults it.
    scale: f64,
}

/// The reduced rows of one kind, their coefficients in one flat buffer.
///
/// A `Vec` per row cost a header, an allocation and growth slack per row, on
/// top of the coefficients themselves, and these rows are alive at the round's
/// memory peak, alongside the problem being reduced and the one being built
/// (gh#1246).
struct RowSet {
    coeffs: Vec<(usize, f64)>,
    rows: Vec<Row>,
}

impl RowSet {
    fn coeffs(&self, row: &Row) -> &[(usize, f64)] {
        &self.coeffs[row.start..row.start + row.len]
    }
}

/// Run presolve on `prob`, iterating the reduction passes to a **fixpoint**
/// so deductions cascade (a fixing exposes a new singleton, a tightened
/// bound makes a row forcing, …). Each pass is a correct solution-space
/// transform, so the iterate is the composition of the per-pass transforms
/// — postsolve folds them back in reverse — and inherits each pass's proven
/// dual recovery with no new dual math.
///
/// Each round is the single-pass catalog ([`presolve_once`]) followed by a
/// doubleton-equality aggregation ([`aggregate_once`], gh #494), which is
/// its own layer because its plan and dual recovery are only meaningful as
/// a unit. Both feed the same fixpoint: an aggregation can expose a
/// singleton the catalog then fixes, and a fixing can turn a three-term row
/// into a doubleton the next aggregation folds away.
///
/// # Infeasibility is re-derived before it is believed (gh #523)
///
/// A presolve infeasibility is the worst answer this solver can give when it
/// is wrong: `Infeasible_Problem_Detected` in five milliseconds, with no
/// iteration behind it, on a problem that has an optimum. And the catalog can
/// manufacture one. Two of its reductions — forcing constraints and dominated
/// columns — do not merely drop or rewrite constraints, they **fix a variable
/// at a value they chose from a tolerance judgment**. A fixing that is wrong
/// is substituted into every row the variable appears in, and the first row
/// that cannot absorb it reads as contradictory: a false infeasibility, in a
/// row nowhere near the reduction that caused it.
///
/// So an infeasibility verdict is not emitted on the strength of the pass
/// that raised it. It is **re-derived from the original problem with those
/// two reductions switched off** ([`Catalog::NoSpeculativeFixings`]), and
/// only a verdict the re-derivation reaches on its own is returned as
/// `Infeasible`. If the re-derivation instead reduces, the claim depended on
/// a fixing that was not forced, and the reduction it hands back is solved
/// normally — a misfiring reduction costs a few eliminations instead of the
/// answer. The discarded claim rides along on the returned handle
/// ([`Presolve::discarded_infeasibility`]) so the near-miss is reportable
/// rather than silent.
///
/// The re-derivation keeps everything else, including the screens that reason
/// through tolerances but only ever *report* — empty rows, activity ranges,
/// parallel rows, an emptied row's residual — so no infeasibility class the
/// catalog could detect before is lost.
///
/// # This entry point is orthant-only, and pointing it at a cone is a wrong
/// answer, not an error
///
/// Every inequality row here is taken to be an independent `gᵢx ≤ hᵢ`. A
/// problem carrying a second-order, exponential, power or PSD block must go
/// through [`presolve_conic`], which is handed the partition and protects it.
/// The failure mode is silent: on a conic problem this function returns a
/// perfectly well-formed reduced problem that encodes *different constraints*.
/// `crates/pounce-convex/tests/presolve_conic_quadratic_rows.rs` walks one —
/// a QCQP whose two quadratic rows share a linear part, which
/// `extract_socp_with_map` writes as byte-identical `G` rows in different
/// cones. The unprotected merge calls them duplicates, keeps one, and the
/// solve reports `Optimal` at an objective 67% off (gh #588 §7).
pub fn presolve(prob: &QpProblem) -> PresolveOutcome {
    presolve_until(prob, None)
}

/// [`presolve`], stopping between fixpoint layers once `deadline` has passed
/// (gh#1182).
///
/// The fixpoint takes up to `MAX_ROUNDS` layers, each a pass over every
/// nonzero plus a clone of the problem it reduced, and before this nothing in
/// it looked at the clock: the solver's deadline scope opens only after
/// presolve returns. On a synthetic 400 000-column banded LP with 2M nonzeros
/// presolve took 13.9 s against `max_wall_time = 5`, and the overrun grows with
/// the model. Checking at each layer boundary bounds it by one layer.
///
/// Stopping early never makes the reduction wrong: every layer is a complete
/// reduction with its own postsolve, so the result is the problem the layers
/// taken so far produce, reported with [`FixpointExit::Deadline`]. An
/// infeasibility claim is still re-derived before it is believed (see
/// [`presolve`]); a re-derivation that the deadline cuts short returns the
/// partial reduction, which is the conservative answer.
pub fn presolve_until(prob: &QpProblem, deadline: Option<std::time::Instant>) -> PresolveOutcome {
    presolve_until_with(prob, deadline, ImpliedBounds::Drop)
}

/// Whether presolve removes the bound sides the rows imply before handing
/// the problem to the solver (gh#1246). See [`relax_implied_bounds`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImpliedBounds {
    /// Remove them: the default, since every finite side is a barrier term
    /// and a KKT row the solver gains nothing from.
    Drop,
    /// Remove them, but not one that only a tiny coefficient implies
    /// ([`RELAX_MIN_COEF_RATIO`]), derived or declared. For the direct driver
    /// ([`presolve_for`]), which such a bound can keep from running off:
    /// without them it solves neither `HUES-MOD` nor `HUESTIS` of
    /// Maros-Meszaros. The default driver takes 25 iterations for 44 on
    /// `HUESTIS` when they are gone, and 35 for 49 on `BOYD1`.
    DropFirm,
    /// Hand the solver every bound side the fixpoint produced, and skip
    /// implied-free substitution ([`implied_free_once`]), which leans on the
    /// same implications.
    ///
    /// Also for the active-set engine. Both passes exist because every finite
    /// bound side costs an interior point a barrier term and a KKT row. To an
    /// active-set method a bound is cheap, and substitution rewrites the rows
    /// it pivots on. Measured: `convex_qp_qgfrdxpn` under
    /// `solver_selection=qp-active-set` went from optimal in 6 115 iterations
    /// to the iteration limit at 37 825 once 10 columns were substituted out.
    ///
    /// For a problem that has been widened by `bound_relax_factor`. The pass
    /// is exact there too (the proofs run on the widened rows), but it was
    /// measured on the declared model, and on the widened one it changed the
    /// trajectory for the worse. Fixture sweep at `bound_relax_factor=1e-8`:
    /// `convex_qp_qscfxm1` went from optimal in 136 iterations to the
    /// iteration limit, `convex_qp_qpilotno` from 50 to the iteration limit,
    /// and both fell through to the NLP arm on both legs. Implied-free
    /// substitution did the same kind of thing there: it moved
    /// `convex_qp_qforplan` from the NLP arm's `Solve_Succeeded` to the convex
    /// arm's `Solved_To_Acceptable_Level`. Widening is opt-in on the convex arm
    /// and documented as the slower and less accurate model, so it keeps the
    /// solver problem it had.
    Keep,
}

/// [`presolve_until`] with the implied-bound pass chosen by the caller.
///
/// A caller whose solve honours [`QpOptions::crossover`] wants
/// [`presolve_for`] instead: this one folds an LP whatever the solve does next.
pub fn presolve_until_with(
    prob: &QpProblem,
    deadline: Option<std::time::Instant>,
    implied: ImpliedBounds,
) -> PresolveOutcome {
    presolve_rederiving(prob, deadline, implied, true)
}

/// [`presolve_until_with`] for a solve of the reduced problem under `opts`.
///
/// It differs in two passes. For the direct driver a few more bounds stay
/// ([`ImpliedBounds::DropFirm`]). And with [`QpOptions::crossover`] set the LP is
/// not folded (gh#1395). Crossover runs on the reduced problem and promises a
/// vertex, and the fold's lift gives every member of a class the class value,
/// so a vertex of the folded LP comes back as a class average. The other
/// reductions fix a column at a bound, substitute one affinely, or drop a row
/// or bound the rest imply, and a vertex survives each of them.
pub fn presolve_for(
    prob: &QpProblem,
    deadline: Option<std::time::Instant>,
    implied: ImpliedBounds,
    opts: &QpOptions,
) -> PresolveOutcome {
    let implied = match implied {
        ImpliedBounds::Drop if !opts.use_hsde => ImpliedBounds::DropFirm,
        _ => implied,
    };
    presolve_rederiving(prob, deadline, implied, !opts.crossover)
}

/// The fixpoint, run again without the speculative fixings when it claims
/// infeasibility. `fold` allows the LP fold.
///
/// A row that is what rounding left of a cancelled one is cleared first, and
/// nothing is reduced where others may be. The reductions divide by their
/// coefficients: `5.6e-17·x = 3e-17` fixed `x`, and of 363 random models with
/// such a row 118 came back with another optimum, or infeasible.
fn presolve_rederiving(
    prob: &QpProblem,
    deadline: Option<std::time::Instant>,
    implied: ImpliedBounds,
    fold: bool,
) -> PresolveOutcome {
    if let Some(verdict) = reversed_box(prob) {
        return verdict;
    }
    let cleared = without_rows_left_over(prob, &[]);
    let prob = cleared.as_ref().unwrap_or(prob);
    if Units::has_doubtful_rows(prob) {
        return PresolveOutcome::Reduced(Presolve::of_nothing(prob));
    }
    match presolve_fixpoint(
        prob,
        Catalog::Full,
        DedupMemo::Enabled,
        deadline,
        implied,
        fold,
    ) {
        PresolveOutcome::Infeasible(trigger) => {
            match presolve_fixpoint(
                prob,
                Catalog::NoSpeculativeFixings,
                DedupMemo::Enabled,
                deadline,
                implied,
                fold,
            ) {
                // Confirmed without the speculative fixings: the problem
                // really is infeasible, and this is the trigger that shows it.
                confirmed @ PresolveOutcome::Infeasible(_) => confirmed,
                PresolveOutcome::Reduced(mut ps) => {
                    ps.discarded_infeasibility = Some(trigger);
                    PresolveOutcome::Reduced(ps)
                }
                unbounded => unbounded,
            }
        }
        other => other,
    }
}

/// Which reductions a presolve pass may apply.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Catalog {
    /// The whole catalog.
    Full,
    /// The catalog minus its **speculative fixings**: the two reductions that
    /// pick a *value* for a variable out of a tolerance judgment instead of
    /// deriving it — forcing constraints (pin every variable of a row whose
    /// activity range comes within [`ACTIVITY_TOL`] of touching its
    /// right-hand side) and dominated columns (fix a variable at a bound on
    /// sign conditions read off the rows the activity screen left live).
    ///
    /// Those two are singled out by *how* a wrong one fails. Every other
    /// reduction drops a constraint, narrows a box, or rewrites a row — being
    /// wrong loses a reduction. A wrong fixing instead substitutes a
    /// fabricated value into every row the variable appears in, and the first
    /// row that cannot absorb it reads as contradictory. That is the
    /// mechanism behind gh #523, and the one an infeasibility verdict is
    /// re-derived without; see [`presolve`].
    NoSpeculativeFixings,
}

impl Catalog {
    /// Whether the speculative fixings — forcing rows, dominated columns —
    /// may run.
    fn speculative_fixings(self) -> bool {
        self == Catalog::Full
    }
}

/// Whether the fixpoint may skip re-deriving a duplicate-row merge it has
/// already performed (gh #527).
///
/// [`DedupMemo::Disabled`] exists so a test can run the same problem both ways
/// and assert the reduced problems come out identical. The skip is the one
/// change in #527 that could alter a *reduction* rather than merely a box, and
/// its soundness was argued by reading; `dedup_memo_tests` makes it something
/// execution checks instead, so a reduction added later cannot quietly
/// invalidate the argument from elsewhere in the catalog.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DedupMemo {
    Enabled,
    /// Only ever constructed by `dedup_memo_tests` — that is the point of it,
    /// so a release build has nothing to warn about.
    #[cfg_attr(not(test), allow(dead_code))]
    Disabled,
}

/// The fixpoint iteration itself, over the reductions `catalog` permits.
///
/// # Why this terminates (gh #527)
///
/// Every reduction but one consumes what it acts on — a fixed or substituted
/// column leaves the problem, a dropped or aggregated row leaves the problem —
/// so those can fire at most `n + m` times in total across all rounds. Bound
/// tightening is the exception: it keeps the column and keeps the row, so the
/// same pair may fire every round forever, and on `bore3d` it did. A
/// [`BoxRefinements`] budget bounds that at `MAX_BOX_REFINEMENTS` per box
/// side, which caps bound-only rounds at `2n·MAX_BOX_REFINEMENTS`. With both
/// halves finite the loop reaches a genuine fixpoint on its own — `MAX_ROUNDS`
/// is a backstop against a bug, not the argument for why this stops.
///
/// It can still *bind* on a model whose propagation graph is deeper than the
/// cap, `bore3d` among them; what has changed is that the loop now says so
/// ([`FixpointExit`]) instead of leaving a truncated reduction and a fixpoint
/// looking identical.
fn presolve_fixpoint(
    prob: &QpProblem,
    catalog: Catalog,
    memo: DedupMemo,
    deadline: Option<std::time::Instant>,
    implied: ImpliedBounds,
    fold: bool,
) -> PresolveOutcome {
    let budget = chain_memory_budget(prob);
    presolve_fixpoint_within(prob, catalog, memo, deadline, implied, fold, budget)
}

/// [`presolve_fixpoint`] with the chain's memory budget given, so a test can
/// reach [`FixpointExit::MemoryCap`] on a model small enough to run.
fn presolve_fixpoint_within(
    prob: &QpProblem,
    catalog: Catalog,
    memo: DedupMemo,
    deadline: Option<std::time::Instant>,
    implied: ImpliedBounds,
    fold: bool,
    budget: usize,
) -> PresolveOutcome {
    // Cap layers defensively. A round can contribute two (the catalog pass
    // and an aggregation), so this is a bound on layers, not on rounds.
    //
    // Left at 32 deliberately (gh #527). It is no longer the termination
    // argument — that is `MAX_BOX_REFINEMENTS` — and it is no longer silent
    // when it binds, which is what made it dangerous. Raising it was measured
    // rather than assumed: with the structure-stable dedup skip below, 128
    // layers on `bore3d` cost ~16 ms against ~14 ms for 32 layers on `main`,
    // so it is affordable — but it reduced `bore3d` to exactly the same
    // problem (128 vars / 77 rows) that 32 layers reach, while multiplying
    // the chain's retained memory, since every layer holds a clone of its
    // input. A deeper search with no measured reduction to show for it and a
    // real memory cost is not a trade worth making blind.
    const MAX_ROUNDS: usize = 32;
    let mut chain: Vec<Presolve> = Vec::new();
    // Borrowed until the first layer replaces it: a clone here put a third
    // copy of the input (beside the caller's and the track's base) in memory
    // through the first round, which on a large model is the round with the
    // most to reduce (gh#1246).
    let mut current: std::borrow::Cow<'_, QpProblem> = std::borrow::Cow::Borrowed(prob);
    // What each layer keeps of its input, and what the chain retains, which
    // `budget` bounds (gh#1246).
    let mut track = Track::of(prob);
    // Per-box refinement allowance, carried across rounds and renumbered onto
    // each layer's surviving columns.
    let mut refinements = BoxRefinements::new(prob.n);
    // The passthrough layer from a first round that changed nothing, kept
    // so a no-op presolve still returns a usable handle.
    let mut passthrough: Option<Presolve> = None;
    // Whether the previous round left the coefficient structure alone (it
    // only narrowed boxes), which lets the next pass skip the duplicate-row
    // hashing. False on the first round: nothing has been deduped yet.
    let mut structure_stable = false;
    // Which finite bound sides of `current` the user declared, as opposed to
    // ones bound tightening derived (gh#1246). Only an ordering preference for
    // [`relax_implied_bounds`]: correctness of what it removes comes from its
    // own proof against the final problem, never from this record.
    let mut declared = DeclaredSides::of(prob);
    let mut exit;
    // Convex-dominance stages and implied-free substitution layers run so far
    // (gh#1246).
    let mut dominance_stages = 0usize;
    let mut substitution_layers = 0usize;
    // The box width under which the aggregation planner pins a column.
    let pin_tol = pounce_presolve::linear_eq_plan::PlanConfig::default().eq_tol;
    'stages: loop {
        // Whether the last aggregation attempt on `current` found nothing, with
        // nothing since that could change that but narrowed boxes. Each stage
        // starts from a problem convex dominance rewrote, so it starts unknown.
        let mut aggregation_idle = false;
        // Whether the last substitution attempt found no entry that could be a
        // pivot whatever the box, with nothing since but narrowed boxes.
        let mut substitution_idle = false;
        loop {
            let mut ps =
                match presolve_once(&*current, &[], catalog, &refinements, structure_stable) {
                    infeasible @ PresolveOutcome::Infeasible(_) => return infeasible,
                    PresolveOutcome::Unbounded => return PresolveOutcome::Unbounded,
                    PresolveOutcome::Reduced(ps) => ps,
                };
            let catalog_changed = ps.changed();
            // A round that only narrowed boxes leaves every row exactly as the
            // previous pass deduped it (gh #527).
            let bounds_only = ps.reduced.n == ps.orig_n
                && ps.reduced.m_eq() == ps.orig_m_eq
                && ps.reduced.m_ineq() == ps.orig_m_ineq
                && ps.stack.is_empty();
            // Whether this round can have changed the aggregation planner's
            // answer, given that its last attempt found nothing (see
            // `aggregation_idle`). A round that only narrowed boxes leaves the
            // equality rows and `b` the planner reads exactly as they were, and
            // the planner reads the box in one way that decides whether it
            // finds anything: it pins a column whose box has collapsed within
            // its `eq_tol`, which can turn a longer row into a doubleton. The
            // catalog never fixes a column for its box alone, so only a column
            // tightened this round can newly be pinned.
            let may_aggregate_anew = !aggregation_idle
                || !bounds_only
                || collapses_a_box(
                    &ps.reduced,
                    ps.tightened.iter().map(Tightening::col),
                    pin_tol,
                )
                || aggregation_skip_disabled();
            if catalog_changed {
                refinements.charge(&ps);
                refinements.remap(&ps.kept_cols);
                // A catalog layer makes a side finite only by tightening it, and a
                // tightened side is not declared: carry the flags, add nothing.
                declared.remap(&ps.kept_cols, None);
                let next = ps.take_reduced();
                track.adopt(&mut ps, &current, &next, false);
                current = std::borrow::Cow::Owned(next);
                chain.push(ps);
            } else if passthrough.is_none() {
                passthrough = Some(ps);
            }
            // Doubleton-equality aggregation (gh #494). It runs *after* the
            // catalog each round, so the cheap single-column reductions have
            // already shrunk the rows it plans over, and the round that follows
            // gets a crack at whatever the aggregation exposes.
            //
            // Skipped, exactly, when it cannot find anything new: its last
            // attempt came back empty and this round only narrowed boxes
            // without collapsing one (`may_aggregate_anew`). On Dual2_5000
            // (30 M equality rows, nothing to aggregate) every one of the 32
            // rounds only tightens bounds, and the planner's pass over every
            // row was the largest single cost of each 8 s round.
            let attempt = if may_aggregate_anew {
                aggregate_once(&*current)
            } else {
                note_aggregation_skipped();
                None
            };
            aggregation_idle = attempt.is_none();
            let aggregated = match attempt {
                Some(mut ps) => {
                    refinements.remap(&ps.kept_cols);
                    // An aggregation transfers an eliminated column's box onto the
                    // survivor it is folded into; a side that appears that way is
                    // treated as declared (it is kept in preference to a tightened
                    // one, and still removed if the rows imply it).
                    declared.remap(&ps.kept_cols, Some((&*current, &ps.reduced)));
                    let next = ps.take_reduced();
                    // An aggregation rewrites coefficients: its rows go in a patch.
                    track.adopt(&mut ps, &current, &next, true);
                    current = std::borrow::Cow::Owned(next);
                    chain.push(ps);
                    true
                }
                None => false,
            };
            structure_stable = memo == DedupMemo::Enabled && bounds_only && !aggregated;
            // Implied-free substitution (gh#1246), every round after the
            // aggregation. Waiting for a round in which nothing else fires
            // starves it: on PDS-06 bound tightening keeps finding work until
            // the layer cap, and the substitution ran twice (993 columns)
            // where running it each round removes 4 365.
            //
            // Skipped, exactly, while no entry can be a pivot: the tests that
            // say so read only the coefficients, `b` and `P`, which a round
            // that only narrowed boxes leaves alone. On a 200 x 250 000 LP
            // whose rows are thousands long, 30 such rounds each regrouped
            // every row and column to find that out again (gh#1407).
            let attempt = if implied == ImpliedBounds::Keep
                || substitution_layers >= MAX_SUBSTITUTION_LAYERS
            {
                ImpliedFree::NoneInThisBox
            } else if substitution_idle
                && bounds_only
                && !aggregated
                && !substitution_skip_disabled()
            {
                note_substitution_skipped();
                ImpliedFree::NoPivot
            } else {
                implied_free_once(&*current)
            };
            substitution_idle = matches!(attempt, ImpliedFree::NoPivot);
            let mut substituted = false;
            if let ImpliedFree::Layer(ps) = attempt {
                let mut ps = *ps;
                refinements.remap(&ps.kept_cols);
                declared.remap(&ps.kept_cols, None);
                let next = ps.take_reduced();
                track.adopt(&mut ps, &current, &next, true);
                current = std::borrow::Cow::Owned(next);
                chain.push(ps);
                substitution_layers += 1;
                structure_stable = false;
                substituted = true;
                // A substitution rewrites rows the planner has not seen.
                aggregation_idle = false;
            }
            if !catalog_changed && !aggregated && !substituted {
                exit = FixpointExit::Fixpoint; // nothing found anything
                break;
            }
            if chain.len() >= MAX_ROUNDS {
                exit = FixpointExit::RoundCap;
                break;
            }
            if track.retained >= budget {
                exit = FixpointExit::MemoryCap;
                break;
            }
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                exit = FixpointExit::Deadline;
                break;
            }
        }
        // Hand the solver only the bound sides the rows do not already imply
        // (gh#1246). Skipped once the deadline has passed, like any further layer.
        let out_of_time = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
        if implied != ImpliedBounds::Keep
            && !out_of_time()
            && let Some(mut relaxed) = relax_implied_bounds(&*current, &declared, implied)
        {
            let next = relaxed.take_reduced();
            track.adopt(&mut relaxed, &current, &next, false);
            current = std::borrow::Cow::Owned(next);
            chain.push(relaxed);
        }
        // Convex dominance (gh#1246) runs on the problem with its implied bounds
        // gone, because it needs columns unbounded above, and bound tightening
        // gives every column of a row-bounded model a finite upper side (OSA-60:
        // all 232 965). When it removes columns, the rows they leave can be
        // redundant, singleton or forcing, so the fixpoint runs again on what is
        // left. Only after a genuine fixpoint: a layer-capped or deadline-cut
        // reduction stops where it is.
        if exit != FixpointExit::Fixpoint
            || dominance_stages >= MAX_DOMINANCE_STAGES
            || out_of_time()
        {
            break 'stages;
        }
        match convex_dominance_once(&*current) {
            None => break 'stages,
            Some(mut dominated) => {
                let next = dominated.take_reduced();
                track.adopt(&mut dominated, &current, &next, false);
                current = std::borrow::Cow::Owned(next);
                chain.push(dominated);
                dominance_stages += 1;
                refinements = BoxRefinements::new(current.n);
                // The box of the problem the next stage starts from is what the
                // user's model now is; a side tightened from here on is derived.
                declared = DeclaredSides::of(&*current);
                structure_stable = false;
            }
        }
    }
    // LP folding (gh#1246, finding 3), once, on what the rest of presolve
    // leaves: a fold merges interchangeable columns and rows, and the fewer
    // of them there are the cheaper its refinement, so it goes last. Only on
    // the interior-point route (see `crate::fold`), not for a solve that ends
    // in crossover (gh#1395, see `presolve_for`), and not past the deadline.
    if fold
        && implied != ImpliedBounds::Keep
        && !deadline.is_some_and(|d| std::time::Instant::now() >= d)
        && let Some(mut folded) = fold_once(&current, deadline)
    {
        let next = folded.take_reduced();
        // A fold rewrites the coefficients of the rows it keeps.
        track.adopt(&mut folded, &current, &next, true);
        current = std::borrow::Cow::Owned(next);
        chain.push(folded);
    }
    // An empty chain means the first round found nothing, and that breaks as
    // `Fixpoint` before the layer cap or the deadline is consulted, so the
    // passthrough layer's own `Fixpoint` is the right exit.
    if chain.is_empty() {
        // Nothing to do at all; hand back the verbatim-forwarding layer.
        let mut only =
            passthrough.expect("a round that changed nothing yields a passthrough layer");
        only.orig = Orig::Owned(prob.clone());
        return PresolveOutcome::Reduced(only);
    }
    // `current` is the last layer's reduced problem: every push above moved
    // it out of the layer it came from (gh#1243).
    if chain.len() == 1 {
        let mut only = chain.pop().expect("chain has one layer");
        only.reduced = current.into_owned();
        only.red_shape = None;
        // A chain of one is returned as the layer itself, which then needs
        // its input (its `Undo` record still answers `kept`).
        only.orig = Orig::Owned(prob.clone());
        only.exit = exit;
        return PresolveOutcome::Reduced(only);
    }
    PresolveOutcome::Reduced(Presolve {
        reduced: current.into_owned(),
        // The wrapper substitutes nothing itself; each layer in `chain`
        // carries its own offset and `Presolve::obj_offset` sums them.
        layer_obj_offset: 0.0,
        orig_n: prob.n,
        orig_m_eq: prob.m_eq(),
        orig_m_ineq: prob.m_ineq(),
        kept_cols: Vec::new(),
        kept_eq: Vec::new(),
        kept_ineq: Vec::new(),
        tightened: Vec::new(),
        undo: None,
        tail: Some(track.view.clone()),
        // Never read: with a non-empty `chain`, postsolve rebuilds each
        // layer's input from the layers' `Undo` records, starting at `tail`
        // (gh#1246). A clone here was a full copy of the original problem
        // kept live through the whole solve (gh#1243).
        orig: Orig::Unset,
        red_shape: None,
        stack: Vec::new(),
        chain,
        discarded_infeasibility: None,
        exit,
        ray: false,
    })
}

/// One doubleton-equality aggregation layer over `prob`, or `None` when
/// there is nothing to aggregate (gh #494).
///
/// Deliberately reached only from [`presolve`], never from
/// [`presolve_conic`]: a non-orthant cone block is a coupled, fixed-layout
/// set of rows over columns the substitution would rewrite, and
/// [`Presolve::reduced_cones`] reads the surviving partition off the kept
/// rows. The conic path therefore opts out of this reduction entirely, as
/// it already does of the fixpoint iteration.
/// Has any of `cols` a box in `prob` the aggregation planner would pin: both
/// sides finite and `hi − lo ≤ pin_tol·max(|lo|, |hi|, 1)`, the planner's own
/// test (`linear_eq_plan::build_plan`, shape 1)? Such a column turns a longer
/// equality row into one the planner can consume, so a round that collapses a
/// box must not skip the aggregation (gh#1246).
fn collapses_a_box(prob: &QpProblem, cols: impl Iterator<Item = usize>, pin_tol: f64) -> bool {
    cols.into_iter().any(|j| {
        let (lo, hi) = (prob.lb_of(j), prob.ub_of(j));
        lo > -BOUND_INF && hi < BOUND_INF && hi - lo <= pin_tol * lo.abs().max(hi.abs()).max(1.0)
    })
}

#[cfg(test)]
thread_local! {
    /// The same hooks for the implied-free substitution's skip (gh#1407).
    static SUB_SKIP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SUB_SKIPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn substitution_skip_disabled() -> bool {
    #[cfg(test)]
    {
        SUB_SKIP_OFF.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn note_substitution_skipped() {
    #[cfg(test)]
    SUB_SKIPPED.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
thread_local! {
    /// Test hooks for the aggregation skip: switch it off, and count how
    /// often it fired, so a test can check it is exact on a model where it
    /// does fire.
    static AGG_SKIP_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static AGG_SKIPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn aggregation_skip_disabled() -> bool {
    #[cfg(test)]
    {
        AGG_SKIP_OFF.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn note_aggregation_skipped() {
    #[cfg(test)]
    AGG_SKIPPED.with(|c| c.set(c.get() + 1));
}

fn aggregate_once(prob: &QpProblem) -> Option<Presolve> {
    let plan = crate::aggregate::plan(prob)?;
    let (reduced, obj_offset) = crate::aggregate::reduce(prob, &plan)?;
    Some(Presolve {
        reduced,
        layer_obj_offset: obj_offset,
        orig_n: prob.n,
        orig_m_eq: prob.m_eq(),
        orig_m_ineq: prob.m_ineq(),
        kept_cols: plan.vars_kept.clone(),
        kept_eq: plan.rows_kept.clone(),
        kept_ineq: (0..prob.m_ineq()).collect(),
        tightened: Vec::new(),
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack: vec![Reduction::Aggregate {
            plan: Box::new(plan),
        }],
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    })
}

/// One LP-folding layer over `prob`, or `None` when `prob` has no symmetry
/// to fold (gh#1246, finding 3). See [`crate::fold`].
fn fold_once(prob: &QpProblem, deadline: Option<std::time::Instant>) -> Option<Presolve> {
    let plan = crate::fold::plan(prob, deadline)?;
    let reduced = crate::fold::reduce(prob, &plan)?;
    let (n_hat, m_eq_hat, m_ineq_hat) = plan.dims();
    Some(Presolve {
        reduced,
        layer_obj_offset: 0.0,
        orig_n: prob.n,
        orig_m_eq: prob.m_eq(),
        orig_m_ineq: prob.m_ineq(),
        kept_cols: crate::fold::FoldPlan::representatives(&plan.col_class, n_hat),
        kept_eq: crate::fold::FoldPlan::representatives(&plan.eq_class, m_eq_hat),
        kept_ineq: crate::fold::FoldPlan::representatives(&plan.ineq_class, m_ineq_hat),
        tightened: Vec::new(),
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack: vec![Reduction::Fold {
            plan: Box::new(plan),
        }],
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    })
}

/// Largest Markowitz count `(column entries − 1)·(row entries − 1)` an
/// implied-free substitution may have (gh#1246): an upper bound on the
/// nonzeros it adds. PaPILO and HiGHS cap substitution fill at about ten.
const IMPLIED_FREE_MAX_MARKOWITZ: usize = 12;

/// Smallest `|a_rj| / max_k |a_rk|` a pivot may have, so that dividing the
/// row by it does not amplify the row's rounding error (gh#1246).
const IMPLIED_FREE_PIVOT_RATIO: f64 = 1e-2;

/// What one [`implied_free_once`] pass found.
enum ImpliedFree {
    /// The layer that substitutes the columns out.
    Layer(Box<Presolve>),
    /// Entries that could be pivots, none of them implied free in this box. A
    /// narrower box can change that.
    NoneInThisBox,
    /// No entry could be a pivot in any box: the rows, `b` or `P` have to
    /// change first.
    NoPivot,
}

/// Substitute out every column an equality row makes free in effect
/// (gh#1246, finding 3), returning the layer that does so.
///
/// # The rule
///
/// Column `j` appears in the equality row `r`: `a_rj·x_j + Σ_{k≠j} a_rk x_k
/// = b_r`. Over the other columns' boxes the sum ranges over an interval, so
/// the row alone keeps `x_j` inside `[(b_r − max)/a_rj, (b_r − min)/a_rj]`
/// (ends swapped for `a_rj < 0`). When that interval lies inside `j`'s own
/// box, the box can never bind: `x_j` is *implied free*. Then
/// `x_j = (b_r − Σ_{k≠j} a_rk x_k)/a_rj` can be substituted into the
/// objective and every other row, removing both the column and the row.
/// pounce already did this for columns declared free in exactly one row
/// ([`Reduction::FreeColSingleton`]); this is the general case, which is
/// most of the `presolve` crate's lead over pounce on PDS-06
/// (`implied_free_equalities`, 5 614 substitutions).
///
/// # Why the duals are exact
///
/// Substituting into row `i` replaces it by `a_i − (a_ij/a_rj)·a_r`, and the
/// cost by `c − (c_j/a_rj)·a_r`. Take the reduced problem's multipliers `y_i`
/// on the rewritten rows and set `y_r = −(c_j + Σ_{i≠r} a_ij y_i)/a_rj`:
/// column `j`'s stationarity then holds with zero bound multipliers, and
/// every other column's original stationarity expands, term by term, into
/// its reduced one. So the reduced multipliers are valid for the original
/// rows unchanged, and postsolve only adds `y_r` and `x_j`.
///
/// # What is required
///
/// - `j` is absent from `P`: the substitution would otherwise rewrite `P`,
///   and the `presolve` crate's own default forbids Hessian growth too.
/// - The pivot is at least [`IMPLIED_FREE_PIVOT_RATIO`] of the row's largest
///   coefficient, and the substitution's Markowitz count is at most
///   [`IMPLIED_FREE_MAX_MARKOWITZ`].
/// - Within one layer the substitutions are independent: no pivot column
///   appears in another pivot's row. Then no rewrite touches another pivot
///   row, every implied-free test stays valid while the others are applied,
///   and postsolve can evaluate each `x_j` from columns that survive.
/// - A row of two entries is left to the doubleton aggregation, which has
///   no implied-free requirement at all.
///
/// The implied interval may exceed the box by [`BOUND_FEAS_TOL`] relative,
/// the slack the rest of presolve allows a box; postsolve puts `x_j` back in
/// its box.
fn implied_free_once(prob: &QpProblem) -> ImpliedFree {
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();
    if m_eq == 0 || n == 0 {
        return ImpliedFree::NoPivot;
    }
    let norm = |v: f64| {
        if v <= -BOUND_INF {
            f64::NEG_INFINITY
        } else if v >= BOUND_INF {
            f64::INFINITY
        } else {
            v
        }
    };
    let lb: Vec<f64> = (0..n).map(|j| norm(prob.lb_of(j))).collect();
    let ub: Vec<f64> = (0..n).map(|j| norm(prob.ub_of(j))).collect();
    let mut in_p = vec![false; n];
    for t in &prob.p_lower {
        if t.val != 0.0 {
            in_p[t.row] = true;
            in_p[t.col] = true;
        }
    }
    let eq_rows: Vec<Vec<(usize, f64)>> = {
        let mut r = group_by_row(&prob.a, m_eq);
        for row in &mut r {
            merge_sort_coeffs(row);
        }
        r
    };
    let g_rows: Vec<Vec<(usize, f64)>> = {
        let mut r = group_by_row(&prob.g, m_ineq);
        for row in &mut r {
            merge_sort_coeffs(row);
        }
        r
    };
    // Rows of each column: (unified row, coefficient), equalities first.
    let mut col_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (r, row) in eq_rows.iter().enumerate() {
        for &(c, v) in row {
            col_rows[c].push((r, v));
        }
    }
    for (r, row) in g_rows.iter().enumerate() {
        for &(c, v) in row {
            col_rows[c].push((m_eq + r, v));
        }
    }

    // Candidates (Markowitz count, row, column, coefficient).
    let mut cand: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut any_pivot = false;
    for (r, row) in eq_rows.iter().enumerate() {
        if row.len() < 3 || !prob.b[r].is_finite() {
            continue;
        }
        let amax = row.iter().fold(0.0_f64, |m, &(_, v)| m.max(v.abs()));
        // Activity of the row as finite part plus a count of infinite terms.
        let (mut min_f, mut max_f, mut min_i, mut max_i) = (0.0_f64, 0.0_f64, 0usize, 0usize);
        let contrib = |c: usize, a: f64| {
            if a > 0.0 {
                (a * lb[c], a * ub[c])
            } else {
                (a * ub[c], a * lb[c])
            }
        };
        for &(c, a) in row {
            let (lo, hi) = contrib(c, a);
            if lo.is_finite() {
                min_f += lo;
            } else {
                min_i += 1;
            }
            if hi.is_finite() {
                max_f += hi;
            } else {
                max_i += 1;
            }
        }
        for &(j, a) in row {
            if in_p[j] || a.abs() < IMPLIED_FREE_PIVOT_RATIO * amax {
                continue;
            }
            let markowitz = (col_rows[j].len() - 1) * (row.len() - 1);
            if markowitz > IMPLIED_FREE_MAX_MARKOWITZ {
                continue;
            }
            any_pivot = true;
            // Activity of the rest of the row.
            let (lo_j, hi_j) = contrib(j, a);
            let rest_min = if min_i > usize::from(!lo_j.is_finite()) {
                f64::NEG_INFINITY
            } else {
                min_f - if lo_j.is_finite() { lo_j } else { 0.0 }
            };
            let rest_max = if max_i > usize::from(!hi_j.is_finite()) {
                f64::INFINITY
            } else {
                max_f - if hi_j.is_finite() { hi_j } else { 0.0 }
            };
            let b = prob.b[r];
            let (imp_lo, imp_hi) = if a > 0.0 {
                ((b - rest_max) / a, (b - rest_min) / a)
            } else {
                ((b - rest_min) / a, (b - rest_max) / a)
            };
            let lo_ok = !lb[j].is_finite()
                || (imp_lo.is_finite() && imp_lo >= lb[j] - BOUND_FEAS_TOL * (1.0 + lb[j].abs()));
            let hi_ok = !ub[j].is_finite()
                || (imp_hi.is_finite() && imp_hi <= ub[j] + BOUND_FEAS_TOL * (1.0 + ub[j].abs()));
            if lo_ok && hi_ok {
                cand.push((markowitz, r, j, a));
            }
        }
    }
    if cand.is_empty() {
        return if any_pivot {
            ImpliedFree::NoneInThisBox
        } else {
            ImpliedFree::NoPivot
        };
    }
    cand.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));

    // Greedy independent set: no pivot column inside another pivot's row.
    let mut row_used = vec![false; m_eq];
    let mut col_pivot = vec![false; n]; // eliminated here
    let mut col_in_pivot_row = vec![false; n]; // appears in a chosen pivot row
    let mut chosen: Vec<(usize, usize, f64)> = Vec::new();
    for &(_, r, j, a) in &cand {
        if row_used[r] || col_pivot[j] || col_in_pivot_row[j] {
            continue;
        }
        if eq_rows[r].iter().any(|&(k, _)| col_pivot[k]) {
            continue;
        }
        row_used[r] = true;
        col_pivot[j] = true;
        for &(k, _) in &eq_rows[r] {
            col_in_pivot_row[k] = true;
        }
        chosen.push((r, j, a));
    }

    // Rewrite: every other row containing a pivot column gets that pivot row,
    // scaled, and the cost likewise.
    let mut eq_new = eq_rows.clone();
    let mut g_new = g_rows.clone();
    let mut b = prob.b.clone();
    let mut h = prob.h.clone();
    let mut c = prob.c.clone();
    // Magnitude of the terms summed into each right-hand side and cost, so a
    // result that cancels to rounding residue is snapped to zero (gh#1355).
    let mut b_mag: Vec<f64> = b.iter().map(|v| v.abs()).collect();
    let mut h_mag: Vec<f64> = h.iter().map(|v| v.abs()).collect();
    let mut c_mag: Vec<f64> = c.iter().map(|v| v.abs()).collect();
    let mut offset = 0.0;
    let mut stack = Vec::with_capacity(chosen.len());
    for &(r, j, a) in &chosen {
        let pivot_row = &eq_rows[r];
        let br = prob.b[r];
        for &(i, aij) in &col_rows[j] {
            if i == r {
                continue;
            }
            let f = aij / a;
            let (row, rhs, mag) = if i < m_eq {
                (&mut eq_new[i], &mut b[i], &mut b_mag[i])
            } else {
                (&mut g_new[i - m_eq], &mut h[i - m_eq], &mut h_mag[i - m_eq])
            };
            for &(k, v) in pivot_row {
                row.push((k, -f * v));
            }
            *rhs -= f * br;
            *mag += (f * br).abs();
        }
        let cj = prob.c[j];
        if cj != 0.0 {
            let f = cj / a;
            for &(k, v) in pivot_row {
                if k != j {
                    c[k] -= f * v;
                    c_mag[k] += (f * v).abs();
                }
            }
            offset += f * br;
        }
        stack.push(Reduction::ImpliedFreeSub {
            col: j,
            eq_row: r,
            a_coef: a,
        });
    }
    // A cost or right-hand side the substitution cancelled is exactly zero,
    // not the rounding residue it was computed as (gh#1355).
    for (v, &mag) in c.iter_mut().zip(&c_mag) {
        *v = snap_cancelled(*v, mag);
    }
    for (v, &mag) in b.iter_mut().zip(&b_mag) {
        *v = snap_cancelled(*v, mag);
    }
    for (v, &mag) in h.iter_mut().zip(&h_mag) {
        *v = snap_cancelled(*v, mag);
    }
    // Merge, drop the eliminated column (its coefficient cancels to zero in
    // every rewritten row; it is dropped exactly rather than trusted to
    // cancel), entries that cancel to rounding residue (gh#1355) and exact
    // zeros.
    let mut kept_cols = Vec::with_capacity(n - chosen.len());
    let mut col_new = vec![usize::MAX; n];
    for j in 0..n {
        if !col_pivot[j] {
            col_new[j] = kept_cols.len();
            kept_cols.push(j);
        }
    }
    let flatten = |rows: Vec<Vec<(usize, f64)>>,
                   keep: &dyn Fn(usize) -> bool|
     -> (Vec<Triplet>, Vec<usize>, Vec<usize>) {
        let mut ts = Vec::new();
        let mut kept = Vec::new();
        let mut emptied = Vec::new();
        for (i, mut row) in rows.into_iter().enumerate() {
            if !keep(i) {
                continue;
            }
            merge_sort_coeffs_cancelling(&mut row);
            let newr = kept.len();
            kept.push(i);
            let before = ts.len();
            for (k, v) in row {
                if v != 0.0 && col_new[k] != usize::MAX {
                    ts.push(Triplet::new(newr, col_new[k], v));
                }
            }
            if ts.len() == before {
                emptied.push(i);
            }
        }
        (ts, kept, emptied)
    };
    let (a_new, kept_eq, emptied_eq) = flatten(eq_new, &|i| !row_used[i]);
    let (g_trip, kept_ineq, emptied_ineq) = flatten(g_new, &|_| true);
    // A row the substitution emptied is left as `0 (cmp) rhs` for the next
    // round's empty-row screen, which compares against exact zero: snap a
    // residual within `EMPTY_ROW_TOL x (1 + scale)` to zero, the test
    // `aggregate::reduce` and `build_rows` apply to a row they empty (gh#496,
    // gh#1355). A real conflict is far larger and keeps its value.
    for i in emptied_eq {
        if b[i].abs() <= EMPTY_ROW_TOL * (1.0 + b_mag[i]) {
            b[i] = 0.0;
        }
    }
    for i in emptied_ineq {
        if h[i].abs() <= EMPTY_ROW_TOL * (1.0 + h_mag[i]) {
            h[i] = 0.0;
        }
    }
    let pick = |v: &[f64]| -> Vec<f64> {
        if v.is_empty() {
            Vec::new()
        } else {
            kept_cols.iter().map(|&j| v[j]).collect()
        }
    };
    let reduced = QpProblem {
        n: kept_cols.len(),
        p_lower: prob
            .p_lower
            .iter()
            .filter(|t| col_new[t.row] != usize::MAX && col_new[t.col] != usize::MAX)
            .map(|t| Triplet::new(col_new[t.row], col_new[t.col], t.val))
            .collect(),
        c: kept_cols.iter().map(|&j| c[j]).collect(),
        a: a_new,
        b: kept_eq.iter().map(|&i| b[i]).collect(),
        g: g_trip,
        h: kept_ineq.iter().map(|&i| h[i]).collect(),
        lb: pick(&prob.lb),
        ub: pick(&prob.ub),
    };
    ImpliedFree::Layer(Box::new(Presolve {
        reduced,
        layer_obj_offset: offset,
        orig_n: n,
        orig_m_eq: m_eq,
        orig_m_ineq: m_ineq,
        kept_cols,
        kept_eq,
        kept_ineq,
        tightened: Vec::new(),
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack,
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    }))
}

/// How many [`implied_free_once`] layers one fixpoint may take (gh#1246).
/// Each rewrites rows and so starts a new matrix base, a full copy the chain
/// keeps, which the memory budget bounds. On PDS-06, 4 layers remove 1 728
/// columns, 8 remove 1 825, and 16 remove 4 365, the same as 32. Raising the
/// Markowitz limit from 12 to 64 adds one.
const MAX_SUBSTITUTION_LAYERS: usize = 16;

/// How many times [`presolve_fixpoint`] may run [`convex_dominance_once`] and
/// iterate again on what it leaves (gh#1246). The second stage catches columns
/// whose group only forms once the first stage's removals made a row
/// redundant; past that there is nothing measured to gain, and each stage
/// costs a fixpoint.
const MAX_DOMINANCE_STAGES: usize = 3;

/// Columns longer than this are not grouped by [`convex_dominance_once`]: a
/// column with `k` entries is hashed `k` times at `O(k)` each.
const DOMINANCE_MAX_COL_LEN: usize = 32;

/// Relative margin by which a column must cost more than the convex
/// combination that replaces it (gh#1246). See [`convex_dominance_once`].
const DOMINANCE_COST_MARGIN: f64 = 1e-12;

/// Fix every column that a convex combination of two others replaces at
/// strictly lower cost (gh#1246, finding 3), returning the layer that does so,
/// or `None` when there is none.
///
/// # The rule
///
/// Take linear columns `j`, `k₁`, `k₂` (no entries in `P`) with the same
/// support, the same coefficient in every row but one row `r`, and
/// `a_{r,k₁} < a_{r,j} < a_{r,k₂}`. With `λ` the weight that makes
/// `a_{r,j} = λ·a_{r,k₁} + (1−λ)·a_{r,k₂}`, the column of `j` *is*
/// `λ·A_{k₁} + (1−λ)·A_{k₂}` in every row. If `k₁` and `k₂` are unbounded
/// above, any amount `t ≥ 0` of `x_j` above its lower bound can move onto
/// them, `λt` and `(1−λ)t`, leaving every row activity unchanged and every
/// box satisfied. If `c_j > λc_{k₁} + (1−λ)c_{k₂}`, the move strictly lowers
/// the objective, so `x_j` sits at its lower bound at every optimum.
///
/// Within each group, the columns are points `(a_{r,·}, c)`. The ones that
/// survive are on the lower convex hull; everything strictly above it goes.
/// Columns at the same `a_r`, which are identical columns, keep the cheapest;
/// an exact tie keeps the lowest index, which every group they share agrees
/// on.
///
/// # Why the whole batch can go at once
///
/// At any dual optimum `y` every column's reduced cost `d = c − Aᵀy` is
/// nonnegative, and `d_j = λd_{k₁} + (1−λ)d_{k₂} + (c_j − mix) > 0` because
/// the margin is strict. So every removed column is zero at every primal
/// optimum, whichever other columns are removed with it: two columns can
/// each anchor the other's hull without that being circular. The same
/// identity, applied at the reduced solve's dual, makes the multiplier
/// postsolve recovers for `j` nonnegative. That is why exact ties (a column
/// on a hull edge) are kept rather than removed: with `d_j` possibly zero,
/// two removals could rely on each other.
///
/// The comparison is made cross-multiplied, `c_j(x₂−x₁)` against
/// `c₁(x₂−x) + c₂(x−x₁)`, with a margin of [`DOMINANCE_COST_MARGIN`] relative
/// to the magnitudes involved; a comparison inside the margin keeps the
/// column. On OSA-60 the margin costs no removal at all (measured at `0`,
/// `1e-12` and `1e-9`).
///
/// # Why it matters
///
/// OSA-60 has 232 966 columns of six positive entries in `≤ 1` rows, and no
/// two share a support until presolve drops its 71 redundant rows. After
/// that they fall into 15 815 groups that differ in one row, and this rule
/// removes 175 374 of them. It is the `presolve` crate's `convex_dominance`
/// idea (that crate reaches 57 634 columns with it and without `lp_folding`);
/// no code was taken from it.
fn convex_dominance_once(prob: &QpProblem) -> Option<Presolve> {
    let n = prob.n;
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();
    if n < 2 || !prob.has_bounds() {
        return None;
    }
    // Columns: (unified row, coefficient), rows `0..m_eq` equalities and
    // `m_eq..` inequalities, sorted with duplicates summed and zeros dropped.
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for t in &prob.a {
        cols[t.col].push((t.row, t.val));
    }
    for t in &prob.g {
        cols[t.col].push((m_eq + t.row, t.val));
    }
    let mut in_p = vec![false; n];
    for t in &prob.p_lower {
        if t.val != 0.0 {
            in_p[t.row] = true;
            in_p[t.col] = true;
        }
    }
    // An anchor must be able to take weight without limit: linear, unbounded
    // above, finite data, and short enough to hash.
    let mut anchor = vec![false; n];
    for j in 0..n {
        let e = &mut cols[j];
        e.sort_by_key(|&(r, _)| r);
        let mut w = 0;
        for i in 0..e.len() {
            if w > 0 && e[w - 1].0 == e[i].0 {
                e[w - 1].1 += e[i].1;
            } else {
                e[w] = e[i];
                w += 1;
            }
        }
        e.truncate(w);
        e.retain(|&(_, v)| v != 0.0);
        anchor[j] = !in_p[j]
            && prob.ub_of(j) >= BOUND_INF
            && prob.c[j].is_finite()
            && !e.is_empty()
            && e.len() <= DOMINANCE_MAX_COL_LEN
            && e.iter().all(|&(_, v)| v.is_finite());
    }
    // Removable: an anchor with a finite lower bound to be fixed at.
    let removable = |j: usize| anchor[j] && prob.lb_of(j) > -BOUND_INF;

    // Bucket every (column, varying position) by a hash of the row varied and
    // the rest of the column. Equality is re-checked inside each bucket, so a
    // hash collision costs a reduction, never correctness.
    let key = |j: usize, pos: usize| -> u64 {
        let mut h = DefaultHasher::new();
        cols[j][pos].0.hash(&mut h);
        for (i, &(r, v)) in cols[j].iter().enumerate() {
            if i != pos {
                r.hash(&mut h);
                v.to_bits().hash(&mut h);
            }
        }
        h.finish()
    };
    let mut buckets: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    for j in 0..n {
        if !anchor[j] {
            continue;
        }
        for pos in 0..cols[j].len() {
            buckets.entry(key(j, pos)).or_default().push((j, pos));
        }
    }
    let same_but = |j: usize, pj: usize, k: usize, pk: usize| -> bool {
        let (a, b) = (&cols[j], &cols[k]);
        a.len() == b.len()
            && a[pj].0 == b[pk].0
            && a.iter()
                .zip(b.iter())
                .enumerate()
                .all(|(i, (x, y))| x.0 == y.0 && (i == pj || x.1.to_bits() == y.1.to_bits()))
    };

    let mut remove = vec![false; n];
    for members in buckets.values() {
        if members.len() < 2 {
            continue;
        }
        let (j0, p0) = members[0];
        // (coefficient in the varying row, cost, column)
        let mut pts: Vec<(f64, f64, usize)> = members
            .iter()
            .filter(|&&(j, p)| same_but(j0, p0, j, p))
            .map(|&(j, p)| (cols[j][p].1, prob.c[j], j))
            .collect();
        if pts.len() < 2 {
            continue;
        }
        pts.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.cmp(&b.2))
        });
        // Identical columns (same coefficient): the first is the cheapest,
        // lowest index; any other that is not cheaper goes.
        let mut reps: Vec<(f64, f64, usize)> = Vec::with_capacity(pts.len());
        for &p in &pts {
            match reps.last() {
                Some(&(x, _, _)) if x == p.0 => {
                    if removable(p.2) {
                        remove[p.2] = true;
                    }
                }
                _ => reps.push(p),
            }
        }
        if reps.len() < 3 {
            continue;
        }
        // Lower convex hull of the distinct coefficients.
        let mut hull: Vec<usize> = Vec::new(); // indices into reps
        for i in 0..reps.len() {
            while hull.len() >= 2 {
                let (x1, y1, _) = reps[hull[hull.len() - 2]];
                let (x2, y2, _) = reps[hull[hull.len() - 1]];
                let (x3, y3, _) = reps[i];
                if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0.0 {
                    hull.pop();
                } else {
                    break;
                }
            }
            hull.push(i);
        }
        let mut on_hull = vec![false; reps.len()];
        for &i in &hull {
            on_hull[i] = true;
        }
        let mut seg = 0;
        for (i, &(x, c, j)) in reps.iter().enumerate() {
            while seg + 1 < hull.len() && hull[seg + 1] < i {
                seg += 1;
            }
            if on_hull[i] || seg + 1 >= hull.len() || !removable(j) {
                continue;
            }
            let (x1, c1, _) = reps[hull[seg]];
            let (x2, c2, _) = reps[hull[seg + 1]];
            let lhs = c * (x2 - x1);
            let rhs = c1 * (x2 - x) + c2 * (x - x1);
            let scale = (c.abs() + c1.abs() + c2.abs()) * (x1.abs() + x2.abs() + x.abs());
            if lhs - rhs > DOMINANCE_COST_MARGIN * scale {
                remove[j] = true;
            }
        }
    }
    if !remove.contains(&true) {
        return None;
    }

    // The reduced problem: drop each removed column at its lower bound.
    let mut kept_cols = Vec::new();
    let mut col_new = vec![usize::MAX; n];
    let mut stack = Vec::new();
    let mut offset = 0.0;
    let mut b = prob.b.clone();
    let mut h = prob.h.clone();
    for j in 0..n {
        if remove[j] {
            let v = prob.lb_of(j);
            stack.push(Reduction::ConvexDominated { col: j, value: v });
            if v != 0.0 {
                offset += prob.c[j] * v;
                for &(r, a) in &cols[j] {
                    if r < m_eq {
                        b[r] -= a * v;
                    } else {
                        h[r - m_eq] -= a * v;
                    }
                }
            }
        } else {
            col_new[j] = kept_cols.len();
            kept_cols.push(j);
        }
    }
    let remap = |ts: &[Triplet]| -> Vec<Triplet> {
        ts.iter()
            .filter(|t| col_new[t.col] != usize::MAX)
            .map(|t| Triplet::new(t.row, col_new[t.col], t.val))
            .collect()
    };
    let p_lower = prob
        .p_lower
        .iter()
        .filter(|t| col_new[t.row] != usize::MAX && col_new[t.col] != usize::MAX)
        .map(|t| Triplet::new(col_new[t.row], col_new[t.col], t.val))
        .collect();
    let pick = |v: &[f64]| -> Vec<f64> {
        if v.is_empty() {
            Vec::new()
        } else {
            kept_cols.iter().map(|&j| v[j]).collect()
        }
    };
    let reduced = QpProblem {
        n: kept_cols.len(),
        p_lower,
        c: kept_cols.iter().map(|&j| prob.c[j]).collect(),
        a: remap(&prob.a),
        b,
        g: remap(&prob.g),
        h,
        lb: pick(&prob.lb),
        ub: pick(&prob.ub),
    };
    Some(Presolve {
        reduced,
        layer_obj_offset: offset,
        orig_n: n,
        orig_m_eq: m_eq,
        orig_m_ineq: m_ineq,
        kept_cols,
        kept_eq: (0..m_eq).collect(),
        kept_ineq: (0..m_ineq).collect(),
        tightened: Vec::new(),
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack,
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    })
}

/// Which finite bound sides of the current fixpoint problem were declared by
/// the user rather than derived by bound tightening (gh#1246).
struct DeclaredSides {
    lb: Vec<bool>,
    ub: Vec<bool>,
}

impl DeclaredSides {
    fn of(prob: &QpProblem) -> Self {
        DeclaredSides {
            lb: (0..prob.n).map(|c| prob.lb_of(c) > -BOUND_INF).collect(),
            ub: (0..prob.n).map(|c| prob.ub_of(c) < BOUND_INF).collect(),
        }
    }

    /// Renumber onto a layer's surviving columns (`kept_cols[new] = old`).
    /// With `transfer = Some((input, reduced))` (an aggregation layer), a side
    /// that was infinite in `input` and is finite in `reduced` came from the
    /// box of a column folded into this one, and is marked declared.
    fn remap(&mut self, kept_cols: &[usize], transfer: Option<(&QpProblem, &QpProblem)>) {
        let mut lb: Vec<bool> = kept_cols.iter().map(|&c| self.lb[c]).collect();
        let mut ub: Vec<bool> = kept_cols.iter().map(|&c| self.ub[c]).collect();
        if let Some((input, reduced)) = transfer {
            for (newc, &oldc) in kept_cols.iter().enumerate() {
                if input.lb_of(oldc) <= -BOUND_INF && reduced.lb_of(newc) > -BOUND_INF {
                    lb[newc] = true;
                }
                if input.ub_of(oldc) >= BOUND_INF && reduced.ub_of(newc) < BOUND_INF {
                    ub[newc] = true;
                }
            }
        }
        self.lb = lb;
        self.ub = ub;
    }
}

/// Smallest `|a_k| / max_j |a_j|` a row coefficient may have for that row to
/// prove a bound on `x_k` redundant (gh#1246).
///
/// The implied bound is `(rhs − activity₋ₖ) / a_k`, so a row satisfied to the
/// solver's tolerance `ε` only keeps `x_k` within `ε / |a_k|` of it. Removing a
/// declared bound on the strength of a tiny coefficient would let the solver
/// return a point that violates the user's box by far more than it violates any
/// row. Bounding the ratio keeps that excursion within a few orders of the row
/// residual; PaPILO applies the same kind of guard to its bound deductions.
/// A derived bound is not the user's, and nothing is lost with it
/// ([`ImpliedBounds::Drop`]).
const RELAX_MIN_COEF_RATIO: f64 = 1e-3;

/// Remove every finite bound side of `prob` that its rows already imply
/// (gh#1246), returning the layer that does so, or `None` when there is none.
///
/// # Why
///
/// The convex interior point turns every finite bound side into a barrier
/// term, a complementarity pair and a row of its KKT system. Bound tightening
/// keeps each side it derives as a real bound, so on a model whose variables
/// are bounded only through its rows presolve *grew* the KKT system: OSA-60
/// went from 232 966 bound sides to 465 930, case_ACTIVSg10k from 3 876 to
/// 14 365, and the latter from 3.0 s to 12.1 s. Those sides are implied by
/// rows that are still in the problem, so the solver gains nothing from
/// them. The same holds for declared bounds the rows imply — `0 ≤ x ≤ 1`
/// under `Σ x = 1` — which is what `cpo3`'s `redundant_bounds` removes.
///
/// # Why the result is exact
///
/// Sides are examined one at a time, each against the box *as it stands at
/// that moment*: a side is removed only if some row, with every other bound
/// side still present, implies it. Removing an implied side leaves the
/// feasible set unchanged, so by induction the final box and the rows
/// describe exactly the set the input did. No proof uses a side that has
/// already been removed, so none is circular — two rows cannot each excuse
/// the other's bound. The leave-one-out activity excludes `x_k` itself, so a
/// side never proves itself either.
///
/// Tightened sides — infinite where the user wrote the model — are examined
/// first, then declared ones, so that given a choice the bound the user wrote
/// is the one the solver keeps.
///
/// A row emptied of all other finite activity proves nothing, a singleton
/// row that *became* a bound (and was then dropped as redundant) has no row
/// left to imply it, and a fixed column (`lb = ub`) is left alone.
///
/// # Postsolve
///
/// The identity on `x` and on every row multiplier, with the bound
/// multipliers re-derived by the catalog's global recovery against the box
/// with the removed sides restored. A removed side carries no multiplier in
/// the reduced solve; if `x` lands on it, the row that implied it is active
/// and carries the force, so a zero bound multiplier is a valid one.
fn relax_implied_bounds(
    prob: &QpProblem,
    declared: &DeclaredSides,
    which: ImpliedBounds,
) -> Option<Presolve> {
    let n = prob.n;
    if n == 0 || !prob.has_bounds() {
        return None;
    }
    let m_eq = prob.m_eq();
    let m = m_eq + prob.m_ineq();
    // Rows as `lo ≤ Σ a_j x_j ≤ hi`: equalities `b ≤ · ≤ b`, inequalities
    // `−∞ ≤ · ≤ h`.
    // Flat row lists, and a flat column-major copy below, rather than a `Vec`
    // per row and per column: this pass runs on the whole problem at the end
    // of the fixpoint, on top of everything the chain retains (gh#1246).
    let a_rows = RowLists::of(&prob.a, m_eq);
    let g_rows = RowLists::of(&prob.g, prob.m_ineq());
    let rows = |r: usize| -> &[(usize, f64)] {
        if r < m_eq {
            &a_rows[r]
        } else {
            &g_rows[r - m_eq]
        }
    };
    let lo = |r: usize| {
        if r < m_eq {
            prob.b[r]
        } else {
            f64::NEG_INFINITY
        }
    };
    let hi = |r: usize| {
        if r < m_eq {
            prob.b[r]
        } else {
            prob.h[r - m_eq]
        }
    };

    let norm = |v: f64| {
        if v <= -BOUND_INF {
            f64::NEG_INFINITY
        } else if v >= BOUND_INF {
            f64::INFINITY
        } else {
            v
        }
    };
    let mut lb: Vec<f64> = (0..n).map(|c| norm(prob.lb_of(c))).collect();
    let mut ub: Vec<f64> = (0..n).map(|c| norm(prob.ub_of(c))).collect();

    // Column → (row, coefficient), in row order, and per row its largest
    // |coefficient|.
    let mut col_start = vec![0usize; n + 1];
    let mut row_max = vec![0.0_f64; m];
    for r in 0..m {
        for &(c, a) in rows(r) {
            if a != 0.0 && c < n {
                col_start[c + 1] += 1;
                row_max[r] = row_max[r].max(a.abs());
            }
        }
    }
    for c in 0..n {
        col_start[c + 1] += col_start[c];
    }
    let mut col_entries = vec![(0usize, 0.0f64); col_start[n]];
    {
        let mut fill = col_start.clone();
        for r in 0..m {
            for &(c, a) in rows(r) {
                if a != 0.0 && c < n {
                    col_entries[fill[c]] = (r, a);
                    fill[c] += 1;
                }
            }
        }
    }
    let col_rows = |c: usize| &col_entries[col_start[c]..col_start[c + 1]];

    // Row activity as a finite part plus a count of infinite terms, for the
    // minimum and the maximum, and the magnitude of the finite terms the sums
    // were accumulated from (the scale of their rounding error).
    let mut min_fin = vec![0.0_f64; m];
    let mut max_fin = vec![0.0_f64; m];
    let mut min_inf = vec![0usize; m];
    let mut max_inf = vec![0usize; m];
    let mut scale = vec![0.0_f64; m];
    let contrib = |a: f64, l: f64, u: f64| {
        if a > 0.0 {
            (a * l, a * u)
        } else {
            (a * u, a * l)
        }
    };
    for r in 0..m {
        for &(c, a) in rows(r) {
            if a == 0.0 || c >= n {
                continue;
            }
            let (cmin, cmax) = contrib(a, lb[c], ub[c]);
            if cmin.is_finite() {
                min_fin[r] += cmin;
                scale[r] += cmin.abs();
            } else {
                min_inf[r] += 1;
            }
            if cmax.is_finite() {
                max_fin[r] += cmax;
                scale[r] += cmax.abs();
            } else {
                max_inf[r] += 1;
            }
        }
    }

    // Does some row imply `x_k ≤ ub[k]` (`is_upper`) or `x_k ≥ lb[k]`?
    let implied = |k: usize,
                   is_upper: bool,
                   firm: bool,
                   lb: &[f64],
                   ub: &[f64],
                   min_fin: &[f64],
                   max_fin: &[f64],
                   min_inf: &[usize],
                   max_inf: &[usize]|
     -> bool {
        let bound = if is_upper { ub[k] } else { lb[k] };
        let tol = BOUND_FEAS_TOL * (1.0 + bound.abs());
        for &(r, a) in col_rows(k) {
            if firm && a.abs() < RELAX_MIN_COEF_RATIO * row_max[r] {
                continue;
            }
            let (cmin, cmax) = contrib(a, lb[k], ub[k]);
            // `a·x_k ≤ hi − min₋ₖ` and `a·x_k ≥ lo − max₋ₖ`. Upper bound on
            // `x_k` from the first when `a > 0`, from the second when `a < 0`.
            let (rhs, act) = if (a > 0.0) == is_upper {
                let h = hi(r);
                let rest = if min_inf[r] > usize::from(!cmin.is_finite()) {
                    continue;
                } else {
                    min_fin[r] - if cmin.is_finite() { cmin } else { 0.0 }
                };
                (h, rest)
            } else {
                let l = lo(r);
                let rest = if max_inf[r] > usize::from(!cmax.is_finite()) {
                    continue;
                } else {
                    max_fin[r] - if cmax.is_finite() { cmax } else { 0.0 }
                };
                (l, rest)
            };
            if !rhs.is_finite() {
                continue;
            }
            let val = (rhs - act) / a;
            // Rounding in the activity sum, carried through the division.
            let err = 64.0 * f64::EPSILON * (scale[r] + rhs.abs()) / a.abs();
            if !val.is_finite() || !err.is_finite() {
                continue;
            }
            let ok = if is_upper {
                val + err <= bound + tol
            } else {
                val - err >= bound - tol
            };
            if ok {
                return true;
            }
        }
        false
    };

    let mut stack = Vec::new();
    for want_declared in [false, true] {
        for k in 0..n {
            for is_upper in [true, false] {
                let (bound, is_declared) = if is_upper {
                    (ub[k], declared.ub.get(k).copied().unwrap_or(true))
                } else {
                    (lb[k], declared.lb.get(k).copied().unwrap_or(true))
                };
                if !bound.is_finite() || is_declared != want_declared {
                    continue;
                }
                // A fixed (or hairline-crossed) column keeps its box.
                if lb[k].is_finite()
                    && ub[k].is_finite()
                    && ub[k] - lb[k] <= BOUND_FEAS_TOL * (1.0 + lb[k].abs())
                {
                    continue;
                }
                let firm = is_declared || which == ImpliedBounds::DropFirm;
                if !implied(
                    k, is_upper, firm, &lb, &ub, &min_fin, &max_fin, &min_inf, &max_inf,
                ) {
                    continue;
                }
                // Remove the side, and move its term in every row it enters
                // from the finite part of the activity to the infinite count.
                for &(r, a) in col_rows(k) {
                    let term = a * bound;
                    // The upper side feeds the max activity when `a > 0`, the
                    // min when `a < 0`; the lower side the other way round.
                    if (a > 0.0) == is_upper {
                        max_fin[r] -= term;
                        max_inf[r] += 1;
                    } else {
                        min_fin[r] -= term;
                        min_inf[r] += 1;
                    }
                }
                if is_upper {
                    ub[k] = f64::INFINITY;
                } else {
                    lb[k] = f64::NEG_INFINITY;
                }
                stack.push(Reduction::RedundantBound { col: k, is_upper });
            }
        }
    }
    if stack.is_empty() {
        return None;
    }
    // The working arrays are dead; free them before the copy of the problem.
    drop((a_rows, g_rows, col_start, col_entries, row_max));
    drop((min_fin, max_fin, min_inf, max_inf, scale));
    let mut reduced = prob.clone();
    reduced.lb = if lb.iter().all(|v| !v.is_finite()) && ub.iter().all(|v| !v.is_finite()) {
        Vec::new()
    } else {
        lb
    };
    reduced.ub = if reduced.lb.is_empty() {
        Vec::new()
    } else {
        ub
    };
    Some(Presolve {
        reduced,
        layer_obj_offset: 0.0,
        orig_n: n,
        orig_m_eq: m_eq,
        orig_m_ineq: prob.m_ineq(),
        kept_cols: (0..n).collect(),
        kept_eq: (0..m_eq).collect(),
        kept_ineq: (0..prob.m_ineq()).collect(),
        tightened: Vec::new(),
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack,
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    })
}

/// Cone-aware presolve for a problem whose inequality block is partitioned
/// by `cones`. Applies only the cone-safe reductions (equality singletons,
/// free columns / free-column singletons, fixed-variable substitution; and
/// the orthant `≤`-row reductions on the *nonnegative* blocks), leaving
/// every **non-orthant** cone row (second-order, exponential, power, PSD)
/// and the columns coupled to them untouched. A **single pass** (the
/// fixpoint loop is orthant-only), so the reduced cone partition is
/// recoverable from the kept rows — see [`Presolve::reduced_cones`].
///
/// `cones` must partition the **whole** inequality block. Rows past the end
/// of the partition are treated as orthant here — and then panic in
/// [`Presolve::reduced_cones`], which has no cone to attribute them to. The
/// assertion below names the contract at the call rather than leaving it to
/// an index panic three frames away; `run_convex_socp`, the only production
/// caller, satisfies it by construction (`extract_socp_with_map` emits the
/// nonnegative block and one cone per quadratic row, covering `G` exactly).
pub fn presolve_conic(prob: &QpProblem, cones: &[ConeSpec]) -> PresolveOutcome {
    if let Some(verdict) = reversed_box(prob) {
        return verdict;
    }
    debug_assert_eq!(
        cones.iter().map(ConeSpec::dim).sum::<usize>(),
        prob.m_ineq(),
        "the cone partition must cover every inequality row; an uncovered \
         tail is silently unprotected here and unattributable in reduced_cones"
    );
    let cleared = without_rows_left_over(prob, cones);
    let prob = cleared.as_ref().unwrap_or(prob);
    // Protect the rows of every non-orthant cone. The orthant `≤`-row
    // reductions (empty-row infeasibility, activity-redundancy drop, forcing,
    // bound tightening, parallel/duplicate) are sound only for the nonnegative
    // orthant: a non-orthant cone row is coupled to its block, its `h<0` is
    // legal (e.g. `K_exp` contains points with a negative first coordinate),
    // and dropping any one row corrupts the block's fixed layout (3-row
    // exp/power, `svec` PSD) AND desyncs [`Presolve::reduced_cones`], which
    // assumes non-orthant blocks keep their full dimension. Marking only
    // `SecondOrder` (the old behavior) left exp/power/PSD rows exposed.
    let mut protected_row = vec![false; prob.m_ineq()];
    let mut row = 0;
    for spec in cones {
        let d = spec.dim();
        if !matches!(spec, ConeSpec::Nonneg(_)) {
            for r in row..row + d {
                if r < protected_row.len() {
                    protected_row[r] = true;
                }
            }
        }
        row += d;
    }
    // Same guard as [`presolve`] (gh #523): an infeasibility verdict is
    // re-derived without the speculative fixings before it is emitted, and
    // downgraded to that pass's reduction when it will not confirm.
    // A single pass cannot cascade its own bound tightening, so it needs no
    // refinement budget (gh #527); the conic path does not iterate.
    let refinements = BoxRefinements::unlimited(prob.n);
    let own = |o: PresolveOutcome| match o {
        PresolveOutcome::Reduced(mut ps) => {
            ps.orig = Orig::Owned(prob.clone());
            PresolveOutcome::Reduced(ps)
        }
        other => other,
    };
    match own(presolve_once(
        prob,
        &protected_row,
        Catalog::Full,
        &refinements,
        false,
    )) {
        PresolveOutcome::Infeasible(trigger) => {
            match own(presolve_once(
                prob,
                &protected_row,
                Catalog::NoSpeculativeFixings,
                &refinements,
                false,
            )) {
                confirmed @ PresolveOutcome::Infeasible(_) => confirmed,
                PresolveOutcome::Reduced(mut ps) => {
                    ps.discarded_infeasibility = Some(trigger);
                    PresolveOutcome::Reduced(ps)
                }
                unbounded => unbounded,
            }
        }
        other => other,
    }
}

/// A single presolve pass (the reduction catalog applied once). [`presolve`]
/// iterates this to a fixpoint.
///
/// `soc_row` (length `m_ineq`, or empty for the all-orthant QP path) marks
/// inequality rows that belong to a *non-orthant* cone (e.g. a second-order
/// cone). Such rows are coupled, so the `≤`-row reductions (empty-row,
/// activity, forcing, bound-tightening, parallel/duplicate) must not touch
/// them, and columns appearing in them are not eligible for the dominated-
/// column reduction. The cone-safe reductions (equality singletons, free
/// columns, free-column singletons, fixed-variable substitution) apply
/// regardless. Marked rows are never dropped, so the conic partition is
/// recoverable from the kept rows.
///
/// `catalog` selects which reductions run: [`Catalog::NoSpeculativeFixings`]
/// withholds the two that fix a variable at a tolerance-chosen value, leaving
/// the pass unable to manufacture a contradiction that way (gh #523).
///
/// `refinements` is the caller's per-box tightening allowance (gh #527). A box
/// side whose budget is spent is left alone by bound tightening — every other
/// reduction, this one's own already-derived bounds included, is unaffected.
///
/// `structure_stable` says the previous round left the coefficient structure
/// alone (it only narrowed boxes), which lets this pass skip re-deriving a
/// duplicate-row merge it already performed — see the memoization at the
/// `dedup_rows` calls. `false` is always safe; the iterated caller is the only
/// one that can ever pass `true`.
fn presolve_once(
    prob: &QpProblem,
    soc_row: &[bool],
    catalog: Catalog,
    refinements: &BoxRefinements,
    structure_stable: bool,
) -> PresolveOutcome {
    let n = prob.n;
    debug_assert_eq!(
        refinements.len(),
        n,
        "refinement budget must be sized for the problem it gates; a short \
         budget silently disables bound tightening on the missing columns"
    );
    let m_eq = prob.m_eq();
    let m_ineq = prob.m_ineq();
    // gh #295: a *present* lower bound at `+∞` or upper bound at `−∞` admits no
    // finite point — the same primal-infeasible class as a finite reversed box
    // (`tlb[k] > tub[k]`, detected during bound tightening below). Catch it up
    // front so an impossible bound is never mistaken for an *absent* one (the
    // normal one-sided `±∞` encoding, which stays feasible). See
    // [`QpProblem::bounds_admit_no_point`].
    if let Some(k) = (0..n).find(|&i| prob.lb_of(i) >= BOUND_INF || prob.ub_of(i) <= -BOUND_INF) {
        debug_assert!(prob.bounds_admit_no_point());
        return infeasible(
            "impossible variable bound",
            format!(
                "column {k} has lb={:e}, ub={:e}",
                prob.lb_of(k),
                prob.ub_of(k)
            ),
        );
    }
    let is_soc_row = |i: usize| soc_row.get(i).copied().unwrap_or(false);
    // A column is conic-coupled if it appears in any SOC inequality row.
    let mut soc_col = vec![false; n];
    if !soc_row.is_empty() {
        for t in &prob.g {
            if is_soc_row(t.row) && t.val != ZERO_TOL {
                soc_col[t.col] = true;
            }
        }
    }

    let mut stack: Vec<Reduction> = Vec::new();

    // --- per-row / per-column nonzero structure ---
    let mut eq_nnz = vec![0usize; m_eq];
    let mut eq_single: Vec<Option<(usize, f64)>> = vec![None; m_eq];
    // Finer per-column appearance counts: total (`col_nnz`), and split
    // by where the variable appears, so we can recognize a free *column
    // singleton* (a variable in exactly one equality row, nowhere else).
    let mut col_nnz = vec![0usize; n];
    let mut a_col_count = vec![0usize; n];
    let mut g_col_count = vec![0usize; n];
    let mut p_col_present = vec![false; n];
    // For a column singleton: which equality row holds it, with coef.
    let mut col_eq_single: Vec<Option<(usize, f64)>> = vec![None; n];
    for t in &prob.a {
        if t.val != ZERO_TOL {
            eq_nnz[t.row] += 1;
            eq_single[t.row] = Some((t.col, t.val));
            col_nnz[t.col] += 1;
            a_col_count[t.col] += 1;
            col_eq_single[t.col] = Some((t.row, t.val));
        }
    }
    let mut ineq_nnz = vec![0usize; m_ineq];
    for t in &prob.g {
        if t.val != ZERO_TOL {
            ineq_nnz[t.row] += 1;
            col_nnz[t.col] += 1;
            g_col_count[t.col] += 1;
        }
    }
    for t in &prob.p_lower {
        if t.val != ZERO_TOL {
            col_nnz[t.row] += 1;
            p_col_present[t.row] = true;
            if t.row != t.col {
                col_nnz[t.col] += 1;
                p_col_present[t.col] = true;
            }
        }
    }

    // --- empty equality rows + singleton-equality fixings ---
    let mut fixed: Vec<Option<f64>> = vec![None; n];
    let mut eq_dropped = vec![false; m_eq];
    for row in 0..m_eq {
        match eq_nnz[row] {
            0 => {
                if empty_row_violated(prob.b[row].abs()) {
                    return infeasible(
                        "empty equality row",
                        format!("equality row {row} is `0 = {:e}`", prob.b[row]),
                    );
                }
                eq_dropped[row] = true;
            }
            1 => {
                let (col, a) = eq_single[row].expect("singleton has an entry");
                if fixed[col].is_none() {
                    let value = prob.b[row] / a;
                    // The fixed value must satisfy the variable's box.
                    if value < prob.lb_of(col) - BOUND_FEAS_TOL
                        || value > prob.ub_of(col) + BOUND_FEAS_TOL
                    {
                        return infeasible(
                            "singleton equality outside variable box",
                            format!(
                                "equality row {row} fixes column {col} to {value:e}, \
                                 outside its box [{:e}, {:e}]",
                                prob.lb_of(col),
                                prob.ub_of(col)
                            ),
                        );
                    }
                    fixed[col] = Some(value);
                    eq_dropped[row] = true;
                    stack.push(Reduction::FixedVar {
                        col,
                        value,
                        eq_row: row,
                        a_coef: a,
                    });
                }
            }
            _ => {}
        }
    }

    // --- free column singletons ---
    // A free variable (unbounded both ways), absent from P and G, that
    // appears in exactly one equality row whose row has ≥ 2 nonzeros, is
    // substituted out: `x_col = (b_r − Σ_{j≠col} a_j x_j) / a_col`. This
    // consumes both the variable and the row. The substitution shifts the
    // cost of the row's other variables (`c_adjust`) and a constant into
    // the objective offset; the consumed row's dual is the unique value
    // `−c_col / a_col`, recovered in postsolve.
    let mut substituted = vec![false; n];
    let mut c_adjust = vec![0.0; n];
    // Magnitude of the terms summed into `c_adjust` (gh#1355).
    let mut c_adjust_mag = vec![0.0; n];
    let mut subst_offset = 0.0;
    for col in 0..n {
        if fixed[col].is_some() || substituted[col] {
            continue;
        }
        let free = prob.lb_of(col) <= -BOUND_INF && prob.ub_of(col) >= BOUND_INF;
        let only_in_one_eq = a_col_count[col] == 1 && g_col_count[col] == 0 && !p_col_present[col];
        if !(free && only_in_one_eq) {
            continue;
        }
        let (row, a_col) = col_eq_single[col].expect("column singleton entry");
        // The row must still be live and non-trivial (≥ 2 vars: a plain
        // singleton row was already turned into a FixedVar above).
        if eq_dropped[row] || eq_nnz[row] < 2 {
            continue;
        }
        // Substitute: c_col·x_col = (c_col·b_r/a_col) − Σ_{j≠col}
        // (c_col·a_jr/a_col)·x_j.
        let c_col = prob.c[col];
        subst_offset += c_col * prob.b[row] / a_col;
        for t in &prob.a {
            if t.row == row && t.col != col && t.val != ZERO_TOL {
                let shift = c_col * t.val / a_col;
                c_adjust[t.col] -= shift;
                c_adjust_mag[t.col] += shift.abs();
            }
        }
        substituted[col] = true;
        eq_dropped[row] = true;
        stack.push(Reduction::FreeColSingleton {
            col,
            eq_row: row,
            a_coef: a_col,
            c_col,
        });
    }

    // --- empty inequality rows ---
    // (SOC rows are coupled — an "empty" SOC row is part of a cone block and
    // must be kept; skip.)
    let mut ineq_dropped = vec![false; m_ineq];
    for row in 0..m_ineq {
        if !is_soc_row(row) && ineq_nnz[row] == 0 {
            if empty_row_violated(-prob.h[row]) {
                return infeasible(
                    "empty inequality row",
                    format!("inequality row {row} is `0 <= {:e}`", prob.h[row]),
                );
            }
            ineq_dropped[row] = true;
        }
    }

    // --- activity-bound reductions (need the variable box) ---
    // Effective bounds: a fixed variable contributes its exact value;
    // others contribute their declared box (±∞ when absent).
    let eff_lb = |c: usize| fixed[c].unwrap_or_else(|| prob.lb_of(c));
    let eff_ub = |c: usize| fixed[c].unwrap_or_else(|| prob.ub_of(c));

    // Group nonzeros by row once, reused for inequalities and equalities.
    let g_by_row = RowLists::of(&prob.g, m_ineq);
    let a_by_row = RowLists::of(&prob.a, m_eq);

    // Inequality `g·x ≤ h`:
    //   max-activity ≤ h  ⇒ redundant (always satisfied) → drop;
    //   min-activity > h   ⇒ infeasible.
    for row in 0..m_ineq {
        if ineq_dropped[row] || is_soc_row(row) {
            continue;
        }
        let (amin, amax) = activity(&g_by_row[row], &eff_lb, &eff_ub);
        if amin > prob.h[row] + ACTIVITY_TOL {
            return infeasible(
                "inequality activity above right-hand side",
                format!(
                    "inequality row {row}: min activity {amin:e} > h {:e}",
                    prob.h[row]
                ),
            );
        }
        if amax <= prob.h[row] + ACTIVITY_TOL {
            ineq_dropped[row] = true;
        }
    }

    // Equality `a·x = b`: feasible only if `b` lies in the activity
    // range `[min, max]`. Out of range ⇒ infeasible. (A redundant
    // equality whose range is the single point `b` is left in place; its
    // dual is genuine, unlike a dropped inequality's zero multiplier.)
    for row in 0..m_eq {
        if eq_dropped[row] {
            continue;
        }
        let (amin, amax) = activity(&a_by_row[row], &eff_lb, &eff_ub);
        if prob.b[row] < amin - ACTIVITY_TOL || prob.b[row] > amax + ACTIVITY_TOL {
            return infeasible(
                "equality right-hand side outside activity range",
                format!(
                    "equality row {row}: b {:e} outside [{amin:e}, {amax:e}]",
                    prob.b[row]
                ),
            );
        }
    }

    // --- forcing constraints ---
    // A row whose activity range touches its RHS can hold only at one
    // vertex of the box, pinning every involved variable to a bound:
    //   inequality g·x ≤ h with min-activity == h  ⇒ pin to the min vertex;
    //   equality   a·x = b with min-activity == b  ⇒ pin to the min vertex;
    //   equality   a·x = b with max-activity == b  ⇒ pin to the max vertex.
    // Each pinned variable becomes fixed (substituted out like any fixed
    // var); the row is dropped. Dual recovery (the reason this is subtle)
    // is handled in postsolve. We require each forcing row's columns to be
    // disjoint from every other forcing row's, so the multiplier recovery
    // stays independent (a conservative but always-correct restriction).
    let eff_lb_at = |fixed: &[Option<f64>], c: usize| fixed[c].unwrap_or_else(|| prob.lb_of(c));
    let eff_ub_at = |fixed: &[Option<f64>], c: usize| fixed[c].unwrap_or_else(|| prob.ub_of(c));
    let mut forced_touched = vec![false; n];

    // Pin the variables of one forcing row to `at_max` vertex (or the min
    // vertex when `at_max` is false), recording the reduction. Returns
    // false (skipped) if any column is already fixed/substituted/forced.
    // `row_entries` is the row's `(col, coef)` list, all coefficients nonzero.
    let try_force = |row_entries: &[(usize, f64)],
                     orig_row: usize,
                     is_equality: bool,
                     at_max: bool,
                     fixed: &mut [Option<f64>],
                     forced_touched: &mut [bool],
                     stack: &mut Vec<Reduction>|
     -> bool {
        // Every involved column must be free to fix and not shared with
        // another forcing row.
        for &(c, _) in row_entries {
            if fixed[c].is_some() || substituted[c] || forced_touched[c] {
                return false;
            }
        }
        let mut cols = Vec::with_capacity(row_entries.len());
        for &(c, coef) in row_entries {
            // Vertex bound: min-activity puts coef>0 at lb, coef<0 at
            // ub; max-activity is the mirror.
            let at_upper = if at_max { coef > 0.0 } else { coef < 0.0 };
            let value = if at_upper {
                prob.ub_of(c)
            } else {
                prob.lb_of(c)
            };
            // A forcing vertex requires finite bounds; guard anyway.
            if !value.is_finite() || value.abs() >= BOUND_INF {
                return false;
            }
            cols.push((c, coef, value, at_upper));
        }
        for &(c, _, value, _) in &cols {
            fixed[c] = Some(value);
            forced_touched[c] = true;
        }
        stack.push(Reduction::ForcingRow {
            row: orig_row,
            is_equality,
            at_max,
            cols,
        });
        true
    };

    // A forcing pin is a speculative fixing, so a confirming pass withholds it
    // (gh #523) — an empty range rather than a wrapper block, to keep the two
    // loops below at their original indentation.
    let (forcing_ineq, forcing_eq) = if catalog.speculative_fixings() {
        (m_ineq, m_eq)
    } else {
        (0, 0)
    };

    for row in 0..forcing_ineq {
        if ineq_dropped[row] || is_soc_row(row) || g_by_row[row].is_empty() {
            continue;
        }
        let (amin, _) = activity(&g_by_row[row], &|c| eff_lb_at(&fixed, c), &|c| {
            eff_ub_at(&fixed, c)
        });
        if amin.is_finite()
            && (prob.h[row] - amin).abs() <= ACTIVITY_TOL
            && forcing_pin_is_tight(
                &g_by_row[row],
                prob.h[row] - amin,
                &|c| eff_lb_at(&fixed, c),
                &|c| eff_ub_at(&fixed, c),
            )
            && try_force(
                &g_by_row[row],
                row,
                false,
                false,
                &mut fixed,
                &mut forced_touched,
                &mut stack,
            )
        {
            ineq_dropped[row] = true;
        }
    }

    for row in 0..forcing_eq {
        if eq_dropped[row] || a_by_row[row].len() < 2 {
            continue;
        }
        let (amin, amax) = activity(&a_by_row[row], &|c| eff_lb_at(&fixed, c), &|c| {
            eff_ub_at(&fixed, c)
        });
        let b = prob.b[row];
        // Both vertices are candidates; each must clear the pin-tightness bar
        // (gh #523) on its own gap before it may fix anything.
        let tight = |gap: f64| {
            forcing_pin_is_tight(&a_by_row[row], gap, &|c| eff_lb_at(&fixed, c), &|c| {
                eff_ub_at(&fixed, c)
            })
        };
        let at_max = if amin.is_finite() && (b - amin).abs() <= ACTIVITY_TOL && tight(b - amin) {
            Some(false)
        } else if amax.is_finite() && (amax - b).abs() <= ACTIVITY_TOL && tight(amax - b) {
            Some(true)
        } else {
            None
        };
        if let Some(at_max) = at_max {
            if try_force(
                &a_by_row[row],
                row,
                true,
                at_max,
                &mut fixed,
                &mut forced_touched,
                &mut stack,
            ) {
                eq_dropped[row] = true;
            }
        }
    }

    // --- dominated columns ---
    // A variable absent from P and the equalities, present only in
    // inequalities `Gx ≤ h`, whose live G-coefficients are sign-definite in
    // a way that matches its cost sign, is optimal at a bound: pushing it
    // there never raises the objective nor tightens a `≤` row, so an
    // optimal solution with it at that bound always exists. Fix and drop
    // it. Its bound multiplier is its reduced cost `c_k + Σᵢ aᵢₖ zᵢ`, which
    // the sign conditions (`aᵢₖ ≥ 0, c_k ≥ 0` for the lower bound; mirror
    // for the upper) make nonnegative — so the recovered dual is valid by
    // construction. This is PaPILO's dominated-column reduction, restricted
    // to the case with a clean, sign-guaranteed dual.
    //
    // It reads `ineq_dropped`, which the activity screen writes, so it can fix
    // a variable at a bound that a row dropped as redundant would have
    // forbidden: a speculative fixing, withheld by a confirming pass.
    if catalog.speculative_fixings() {
        // Per-column G-coefficient sign summary over *live* inequality rows.
        let mut g_all_nonneg = vec![true; n];
        let mut g_all_nonpos = vec![true; n];
        for t in &prob.g {
            if t.val == ZERO_TOL || ineq_dropped[t.row] {
                continue;
            }
            if t.val < 0.0 {
                g_all_nonneg[t.col] = false;
            } else if t.val > 0.0 {
                g_all_nonpos[t.col] = false;
            }
        }
        for col in 0..n {
            if fixed[col].is_some()
                || substituted[col]
                || p_col_present[col]
                || a_col_count[col] != 0
                || g_col_count[col] == 0
                || soc_col[col]
            {
                continue;
            }
            let c_k = prob.c[col];
            let lb = prob.lb_of(col);
            let ub = prob.ub_of(col);
            if g_all_nonneg[col] && c_k >= 0.0 && lb > -BOUND_INF {
                fixed[col] = Some(lb);
                stack.push(Reduction::DominatedColumn { col, value: lb });
            } else if g_all_nonpos[col] && c_k <= 0.0 && ub < BOUND_INF {
                fixed[col] = Some(ub);
                stack.push(Reduction::DominatedColumn { col, value: ub });
            }
        }
    }

    // --- bound tightening (domain propagation, single pass) ---
    // From each live row, derive implied bounds on its variables and shrink
    // the box where strictly tighter. The variable is *kept* (only its box
    // changes); the subtle dual — re-attributing an active tightened
    // bound's multiplier to the source row — is handled by postsolve's
    // global bound recovery. A single pass (not iterated to a fixpoint),
    // so it tightens but does not cascade into further reductions here.
    let mut tlb: Vec<f64> = (0..n).map(|c| prob.lb_of(c)).collect();
    let mut tub: Vec<f64> = (0..n).map(|c| prob.ub_of(c)).collect();
    for c in 0..n {
        if let Some(v) = fixed[c] {
            tlb[c] = v;
            tub[c] = v;
        }
    }
    // Source row (and its coef / kind) of each variable's tightened bound.
    let mut ub_src: Vec<Option<(usize, f64, bool)>> = vec![None; n];
    let mut lb_src: Vec<Option<(usize, f64, bool)>> = vec![None; n];

    // Re-attributing an active tightened bound's multiplier to its source
    // row is only *independent* when no two source rows can claim the same
    // bound; otherwise the re-attributions couple. So a row may serve as a
    // tightening source only if all its columns are kept (not
    // fixed/substituted) and none of the bounds it would claim has already
    // been taken — the same disjointness rule forcing uses.
    //
    // The claim is per **column** for a row with more than one column, and
    // per `(column, side)` for a **singleton** row. The split matters because
    // a variable bound written as a pair of rows — `x ≤ u` and `−x ≤ −l`,
    // which is how a model reaches here whenever its bounds were not carried
    // in the box — puts both rows on the same single column. Under a
    // whole-column rule the first row claimed the column and the second was
    // skipped, so only one side of that box was ever derived and a
    // *contradictory* pair (`u < l`) could not be seen at all. It reached the
    // solver as two rows whose infeasibility had to be certified numerically,
    // which the interior-point method managed at most widths but not around
    // `1e-8`, where it returned `NumericalFailure` at a `NaN` iterate.
    //
    // For a singleton the relaxation is sound, and only for a singleton:
    // postsolve credits the source row with `z_ub[col]` or `z_lb[col]`, at
    // most one of which complementarity allows to be nonzero, and the
    // credited row has no *other* column whose stationarity that credit could
    // disturb. A multi-column row does — its `Gᵀz` contribution lands in
    // every column it touches — so it keeps the conservative whole-column
    // claim. (Measured: relaxing it there breaks
    // `randomized_overlapping_tightening_roundtrip`, which chains two-column
    // rows and finds a postsolved point with a nonzero reduced cost at an
    // interior variable.)
    let reduction_touched: Vec<bool> = (0..n)
        .map(|c| fixed[c].is_some() || substituted[c])
        .collect();
    let mut bt_used_upper = vec![false; n];
    let mut bt_used_lower = vec![false; n];
    // Which `(column, side)` bounds a row claims. A singleton inequality
    // `a·x_c ≤ h` implies one bound, and which side is fixed by the sign of
    // `a` (`a > 0` bounds `x_c` above, `a < 0` below); everything else claims
    // both sides of every column it touches.
    let row_claims = |entries: &[(usize, f64)], is_eq: bool| -> Vec<(usize, bool)> {
        if !is_eq && entries.len() == 1 {
            let (c, a) = entries[0];
            return vec![(c, a > 0.0)];
        }
        entries
            .iter()
            .flat_map(|&(c, _)| [(c, true), (c, false)])
            .collect()
    };
    let row_is_clean =
        |entries: &[(usize, f64)], is_eq: bool, used_upper: &[bool], used_lower: &[bool]| {
            entries.iter().all(|&(c, _)| !reduction_touched[c])
                && row_claims(entries, is_eq)
                    .into_iter()
                    .all(|(c, up)| !if up { used_upper[c] } else { used_lower[c] })
        };

    // Tighten variable boxes from one row whose activity lies in `[lo, hi]`
    // (inequality `≤ h`: `lo = −∞, hi = h`; equality: `lo = hi = b`).
    // `Err((col, lb, ub))` ⇒ a detected empty domain (infeasible), naming the
    // column whose box crossed; `Ok(k)` ⇒ `k` bounds were tightened.
    let tighten_from_row = |entries: &[(usize, f64)],
                            lo: f64,
                            hi: f64,
                            row_idx: usize,
                            is_eq: bool,
                            tlb: &mut [f64],
                            tub: &mut [f64],
                            ub_src: &mut [Option<(usize, f64, bool)>],
                            lb_src: &mut [Option<(usize, f64, bool)>]|
     -> Result<usize, (usize, f64, f64)> {
        // Row activity as a *finite part plus a count of infinite terms*,
        // rather than the plain sum [`activity`] returns.
        //
        // The implied bound on column `k` needs the activity of the row
        // **without** `k`, and subtracting `k`'s own contribution from a total
        // is wrong the moment that contribution is the infinite one: `−∞ −
        // (−∞)` is `NaN`, `val` came out `NaN`, `val.is_finite()` was false,
        // and the tightening silently did nothing. That is not a rare corner —
        // it fired for *every* column of any row holding a variable unbounded
        // on the relevant side, including the singleton row `x ≤ u`, which is
        // nothing but a bound and should always imply one. Counting instead
        // makes the leave-one-out exact: drop `k`'s term from whichever
        // accumulator held it, and the rest is infinite only if some *other*
        // column is.
        let (mut min_finite, mut max_finite) = (0.0_f64, 0.0_f64);
        let (mut min_infs, mut max_infs) = (0usize, 0usize);
        let contrib = |k: usize, a: f64, tlb: &[f64], tub: &[f64]| -> (f64, f64) {
            if a == 0.0 {
                (0.0, 0.0)
            } else if a > 0.0 {
                (a * tlb[k], a * tub[k])
            } else {
                (a * tub[k], a * tlb[k])
            }
        };
        for &(c, a) in entries {
            let (cmin, cmax) = contrib(c, a, tlb, tub);
            if cmin.is_finite() {
                min_finite += cmin;
            } else {
                min_infs += 1;
            }
            if cmax.is_finite() {
                max_finite += cmax;
            } else {
                max_infs += 1;
            }
        }
        // Compute all implied bounds against the row-start state, then
        // apply (so within-row order doesn't matter).
        let mut updates: Vec<(usize, bool, f64, f64)> = Vec::new(); // (col,is_upper,val,coef)
        for &(k, a) in entries {
            if fixed[k].is_some() || a == 0.0 {
                continue;
            }
            let (contrib_min, contrib_max) = contrib(k, a, tlb, tub);
            // An infinite *min* contribution is `−∞` and an infinite *max* one
            // is `+∞`, so a leftover infinity has a known sign.
            let amin_mk = if min_infs > usize::from(!contrib_min.is_finite()) {
                f64::NEG_INFINITY
            } else {
                min_finite
                    - if contrib_min.is_finite() {
                        contrib_min
                    } else {
                        0.0
                    }
            };
            let amax_mk = if max_infs > usize::from(!contrib_max.is_finite()) {
                f64::INFINITY
            } else {
                max_finite
                    - if contrib_max.is_finite() {
                        contrib_max
                    } else {
                        0.0
                    }
            };
            if hi.is_finite() {
                let val = (hi - amin_mk) / a;
                if val.is_finite() {
                    if a > 0.0 {
                        if val < tub[k] - BOUND_FEAS_TOL {
                            updates.push((k, true, val, a));
                        }
                    } else if val > tlb[k] + BOUND_FEAS_TOL {
                        updates.push((k, false, val, a));
                    }
                }
            }
            if lo.is_finite() {
                let val = (lo - amax_mk) / a;
                if val.is_finite() {
                    if a > 0.0 {
                        if val > tlb[k] + BOUND_FEAS_TOL {
                            updates.push((k, false, val, a));
                        }
                    } else if val < tub[k] - BOUND_FEAS_TOL {
                        updates.push((k, true, val, a));
                    }
                }
            }
        }
        let mut tightened = 0usize;
        for (k, is_upper, val, a) in updates {
            // Out of refinements for this box side (gh #527): leave the bound
            // where the earlier rounds derived it. Skipping *before* the
            // update also leaves the row unclaimed when nothing else in it
            // tightened, so a spent box does not block its neighbours.
            if !refinements.allows(k, is_upper) {
                continue;
            }
            if is_upper {
                if val < tub[k] - BOUND_FEAS_TOL {
                    tub[k] = val;
                    ub_src[k] = Some((row_idx, a, is_eq));
                    tightened += 1;
                }
            } else if val > tlb[k] + BOUND_FEAS_TOL {
                tlb[k] = val;
                lb_src[k] = Some((row_idx, a, is_eq));
                tightened += 1;
            }
            if tlb[k] > tub[k] + BOUND_FEAS_TOL {
                return Err((k, tlb[k], tub[k]));
            }
        }
        Ok(tightened)
    };

    // A source row claims its columns (blocking overlapping sources, so the
    // re-attributions stay independent) only when it *actually* tightens —
    // a clean row that tightens nothing must not block its neighbours, or a
    // pair of overlapping rows where only one is useful would deadlock
    // across fixpoint rounds. With this, the fixpoint progressively fires
    // overlapping tightenings (each round the previous round's sources are
    // at their fixpoint and no longer claim columns).
    for row in 0..m_ineq {
        if ineq_dropped[row]
            || is_soc_row(row)
            || g_by_row[row].is_empty()
            || !row_is_clean(&g_by_row[row], false, &bt_used_upper, &bt_used_lower)
        {
            continue;
        }
        match tighten_from_row(
            &g_by_row[row],
            f64::NEG_INFINITY,
            prob.h[row],
            row,
            false,
            &mut tlb,
            &mut tub,
            &mut ub_src,
            &mut lb_src,
        ) {
            Err((c, lo, hi)) => {
                return infeasible(
                    "bound tightening emptied a variable box",
                    format!("inequality row {row} tightened column {c} to [{lo:e}, {hi:e}]"),
                );
            }
            Ok(0) => {}
            Ok(_) => {
                for (c, up) in row_claims(&g_by_row[row], false) {
                    if up {
                        bt_used_upper[c] = true;
                    } else {
                        bt_used_lower[c] = true;
                    }
                }
            }
        }
    }
    for row in 0..m_eq {
        if eq_dropped[row]
            || a_by_row[row].is_empty()
            || !row_is_clean(&a_by_row[row], true, &bt_used_upper, &bt_used_lower)
        {
            continue;
        }
        let b = prob.b[row];
        match tighten_from_row(
            &a_by_row[row],
            b,
            b,
            row,
            true,
            &mut tlb,
            &mut tub,
            &mut ub_src,
            &mut lb_src,
        ) {
            Err((c, lo, hi)) => {
                return infeasible(
                    "bound tightening emptied a variable box",
                    format!("equality row {row} tightened column {c} to [{lo:e}, {hi:e}]"),
                );
            }
            Ok(0) => {}
            Ok(_) => {
                for (c, up) in row_claims(&a_by_row[row], true) {
                    if up {
                        bt_used_upper[c] = true;
                    } else {
                        bt_used_lower[c] = true;
                    }
                }
            }
        }
    }

    // Record a reduction for each variable whose box was strictly tightened.
    let mut tightened: Vec<Tightening> = Vec::new();
    for k in 0..n {
        if fixed[k].is_some() {
            continue;
        }
        if tub[k] < prob.ub_of(k) - BOUND_FEAS_TOL {
            if let Some((row, coef, is_eq)) = ub_src[k] {
                tightened.push(Tightening::new(k, row, is_eq, coef, true));
            }
        }
        if tlb[k] > prob.lb_of(k) + BOUND_FEAS_TOL {
            if let Some((row, coef, is_eq)) = lb_src[k] {
                tightened.push(Tightening::new(k, row, is_eq, coef, false));
            }
        }
    }

    // --- free / linear-only columns ---
    // A column absent from P, A, G contributes only `c_k x_k`, so its
    // optimum is at a bound dictated by the sign of c_k:
    //   c_k > 0 → minimize by pushing to lb  (unbounded if lb = −∞)
    //   c_k < 0 → push to ub                 (unbounded if ub = +∞)
    //   c_k = 0 → irrelevant; pin to lb if finite else ub if finite else 0
    let mut dropped_col = vec![false; n];
    for c in 0..n {
        if fixed[c].is_some() || substituted[c] {
            dropped_col[c] = true; // fixed / substituted columns are removed
            continue;
        }
        if col_nnz[c] == 0 {
            let (lb, ub) = (prob.lb_of(c), prob.ub_of(c));
            let value = if prob.c[c] > 0.0 {
                if lb <= -BOUND_INF {
                    return PresolveOutcome::Unbounded;
                }
                lb
            } else if prob.c[c] < 0.0 {
                if ub >= BOUND_INF {
                    return PresolveOutcome::Unbounded;
                }
                ub
            } else if lb > -BOUND_INF {
                lb
            } else if ub < BOUND_INF {
                ub
            } else {
                0.0
            };
            dropped_col[c] = true;
            stack.push(Reduction::FreeColumnFixed { col: c, value });
        }
    }

    // Everything below rebuilds the reduced problem, which is where a round's
    // memory peaks: the row lists and the per-column scratch of the screens
    // above are dead by now, and holding them to the end of the function kept
    // them alive through that peak (gh#1246).
    drop(g_by_row);
    drop(a_by_row);
    drop(ub_src);
    drop(lb_src);
    drop(col_eq_single);

    // --- column map over surviving columns ---
    let mut kept_cols = Vec::new();
    let mut col_new = vec![usize::MAX; n];
    for c in 0..n {
        if !dropped_col[c] {
            col_new[c] = kept_cols.len();
            kept_cols.push(c);
        }
    }
    let fixval = |c: usize| fixed[c].unwrap_or(0.0);

    // --- objective: P, c, offset with fixed vars substituted ---
    // Surviving variables' linear cost is their original `c` plus any
    // cost shifted onto them by a free-column-singleton substitution.
    let mut new_c = vec![0.0; kept_cols.len()];
    let mut c_mag = vec![0.0; kept_cols.len()];
    for (newc, &oldc) in kept_cols.iter().enumerate() {
        new_c[newc] = prob.c[oldc] + c_adjust[oldc];
        c_mag[newc] = prob.c[oldc].abs() + c_adjust_mag[oldc];
    }
    let mut offset = subst_offset;
    for (c, &fixed_c) in fixed.iter().enumerate() {
        if let Some(v) = fixed_c {
            offset += prob.c[c] * v;
        }
    }
    // Free/linear-only columns fixed to a bound contribute `c_k · value`.
    for r in &stack {
        if let Reduction::FreeColumnFixed { col, value } = r {
            offset += prob.c[*col] * value;
        }
    }
    let mut new_p: Vec<Triplet> = Vec::new();
    for t in &prob.p_lower {
        let (i, j, v) = (t.row, t.col, t.val);
        match (fixed[i].is_some(), fixed[j].is_some()) {
            (false, false) => new_p.push(Triplet::new(col_new[i], col_new[j], v)),
            (true, true) => {
                // both fixed → constant. Off-diagonal counts twice.
                if i == j {
                    offset += 0.5 * v * fixval(i) * fixval(j);
                } else {
                    offset += v * fixval(i) * fixval(j);
                }
            }
            (true, false) => {
                new_c[col_new[j]] += v * fixval(i);
                c_mag[col_new[j]] += (v * fixval(i)).abs();
            }
            (false, true) => {
                new_c[col_new[i]] += v * fixval(j);
                c_mag[col_new[i]] += (v * fixval(j)).abs();
            }
        }
    }
    // A cost the substitutions above cancelled is exactly zero, not the
    // rounding residue it was computed as: on a free column the next round
    // would read `8.9e-16` as a proof of unboundedness (gh#1355).
    for (v, &mag) in new_c.iter_mut().zip(&c_mag) {
        *v = snap_cancelled(*v, mag);
    }

    // --- build reduced rows (after substitution), then dedup ---
    let eq_rows = match build_rows(
        &prob.a,
        m_eq,
        &eq_dropped,
        &prob.b,
        &fixed,
        &col_new,
        true,
        &[],
    ) {
        Ok(rows) => rows,
        Err(trigger) => return PresolveOutcome::Infeasible(trigger),
    };
    let ineq_rows = match build_rows(
        &prob.g,
        m_ineq,
        &ineq_dropped,
        &prob.h,
        &fixed,
        &col_new,
        false,
        soc_row,
    ) {
        Ok(rows) => rows,
        Err(trigger) => return PresolveOutcome::Infeasible(trigger),
    };

    // Duplicate/parallel-row merging reads *coefficients and right-hand
    // sides only* — never a variable box. So when the previous round left
    // the structure untouched (it only narrowed boxes) and this pass has
    // fixed nothing, substituted nothing and dropped no row, the rows here
    // are byte-for-byte the rows the previous pass already deduped, and
    // running it again cannot find a pair or a contradiction it did not find
    // then. Skipping it is a memoization, not a heuristic — and it is what
    // makes iterating to a real fixpoint affordable, since on a
    // bound-propagation cascade nearly every round is of exactly this shape
    // (gh #527; this hashing pass was ~70% of presolve's cost on `bore3d`).
    // Tightenings are kept apart from `stack`, so an empty stack is a round
    // that did nothing but tighten.
    let rows_unchanged = structure_stable
        && stack.is_empty()
        && !eq_dropped.contains(&true)
        && !ineq_dropped.contains(&true);
    let eq_rows = if rows_unchanged {
        eq_rows
    } else {
        match dedup_rows(eq_rows, true, &[]) {
            Ok(rows) => rows,
            Err(trigger) => return PresolveOutcome::Infeasible(trigger),
        }
    };
    // SOC rows are coupled and must survive verbatim — exclude them from
    // parallel/duplicate merging.
    let ineq_rows = if rows_unchanged {
        ineq_rows
    } else {
        dedup_rows(ineq_rows, false, soc_row).expect("ineq dedup never infeasible")
    };

    // --- flatten surviving rows to triplets + kept-row maps ---
    // Exact capacity: the reduced problem lives through the whole solve, and
    // a `Vec` grown by doubling can carry up to twice its triplets (gh#1243).
    let mut kept_eq = Vec::with_capacity(eq_rows.rows.len());
    let mut new_a = Vec::with_capacity(eq_rows.rows.iter().map(|r| r.len).sum());
    let mut new_b = vec![0.0; eq_rows.rows.len()];
    for (newr, row) in eq_rows.rows.iter().enumerate() {
        kept_eq.push(row.orig);
        new_b[newr] = row.rhs;
        for &(c, v) in eq_rows.coeffs(row) {
            new_a.push(Triplet::new(newr, c, v));
        }
    }
    // The equality rows are flattened; free them before the inequalities'
    // triplets are allocated.
    drop(eq_rows);
    let mut kept_ineq = Vec::with_capacity(ineq_rows.rows.len());
    let mut new_g = Vec::with_capacity(ineq_rows.rows.iter().map(|r| r.len).sum());
    let mut new_h = vec![0.0; ineq_rows.rows.len()];
    for (newr, row) in ineq_rows.rows.iter().enumerate() {
        kept_ineq.push(row.orig);
        new_h[newr] = row.rhs;
        for &(c, v) in ineq_rows.coeffs(row) {
            new_g.push(Triplet::new(newr, c, v));
        }
    }

    // Carry the kept columns' (possibly tightened) bounds into the reduced
    // problem. Emit bounds when the original had them or bound tightening
    // produced a finite bound on a kept variable; otherwise leave empty.
    let need_bounds = prob.has_bounds()
        || kept_cols
            .iter()
            .any(|&c| tlb[c] > -BOUND_INF || tub[c] < BOUND_INF);
    let (new_lb, new_ub) = if need_bounds {
        (
            kept_cols.iter().map(|&c| tlb[c]).collect(),
            kept_cols.iter().map(|&c| tub[c]).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let reduced = QpProblem {
        n: kept_cols.len(),
        p_lower: new_p,
        c: new_c,
        a: new_a,
        b: new_b,
        g: new_g,
        h: new_h,
        lb: new_lb,
        ub: new_ub,
    };

    PresolveOutcome::Reduced(Presolve {
        reduced,
        layer_obj_offset: offset,
        orig_n: n,
        orig_m_eq: m_eq,
        orig_m_ineq: m_ineq,
        kept_cols,
        kept_eq,
        kept_ineq,
        tightened,
        undo: None,
        tail: None,
        orig: Orig::Unset,
        red_shape: None,
        stack,
        chain: Vec::new(),
        discarded_infeasibility: None,
        exit: FixpointExit::Fixpoint,
        ray: false,
    })
}

/// Build per-row coefficient lists in the reduced column space,
/// substituting fixed variables into the right-hand side. Rows that
/// become empty after substitution trigger a feasibility check:
/// `0 = rhs` (equality) requires `rhs ≈ 0`; `0 ≤ rhs` (inequality)
/// requires `rhs ⪆ 0`. Returns `Err` with the trigger on detected
/// infeasibility.
///
/// The residual `rhs` of an emptied row is `b − Σ aⱼ vⱼ`, a *computed*
/// difference of terms of size up to [`Row::scale`], so it carries that
/// subtraction's rounding error — testing it against exact zero would call
/// a redundant-but-inexact row (two equalities implying the same value to
/// the last bit) infeasible. Compare against
/// [`EMPTY_ROW_TOL`] × the cancellation scale instead; see
/// `tests/issue496_ulp_inconsistent_equalities.rs`.
fn build_rows(
    triplets: &[Triplet],
    m: usize,
    dropped: &[bool],
    base_rhs: &[f64],
    fixed: &[Option<f64>],
    col_new: &[usize],
    is_equality: bool,
    protected: &[bool],
) -> Result<RowSet, InfeasibleTrigger> {
    // A coupled cone row (second-order / exp / power / PSD) is kept verbatim
    // even when substitution empties its coefficients: an empty `G` row with
    // `s = h` is a legal cone slack (e.g. `h<0` is in `K_exp`), so it must
    // neither trip the orthant `0 ≤ rhs` feasibility check nor be dropped —
    // dropping one row of a fixed-layout block desyncs `reduced_cones`.
    let is_protected = |i: usize| protected.get(i).copied().unwrap_or(false);
    // Pass one: count each row's surviving entries and fold the fixed ones
    // into its right-hand side, in triplet order.
    let mut acc: Vec<Row> = (0..m)
        .map(|r| Row {
            start: 0,
            len: 0,
            rhs: base_rhs[r],
            orig: r,
            scale: base_rhs[r].abs(),
        })
        .collect();
    for t in triplets {
        if dropped[t.row] || t.val == ZERO_TOL {
            continue;
        }
        let row = &mut acc[t.row];
        if let Some(v) = fixed[t.col] {
            let term = t.val * v;
            row.rhs -= term;
            row.scale = row.scale.max(term.abs());
        } else {
            row.len += 1;
        }
    }
    let mut total = 0;
    for row in acc.iter_mut() {
        row.start = total;
        total += row.len;
    }
    // Pass two: place each row's entries, in triplet order, as the per-row
    // `Vec` this replaced pushed them.
    let mut coeffs = vec![(0usize, 0.0f64); total];
    let mut fill: Vec<usize> = acc.iter().map(|r| r.start).collect();
    for t in triplets {
        if dropped[t.row] || t.val == ZERO_TOL || fixed[t.col].is_some() {
            continue;
        }
        coeffs[fill[t.row]] = (col_new[t.col], t.val);
        fill[t.row] += 1;
    }
    drop(fill);

    // Sort and merge each row in place, and compact the survivors to the
    // front of the buffer.
    let mut out = Vec::new();
    let mut write = 0;
    for (r, mut row) in acc.into_iter().enumerate() {
        if dropped[r] {
            continue;
        }
        let len = merge_sort_slice(&mut coeffs[row.start..row.start + row.len]);
        coeffs.copy_within(row.start..row.start + len, write);
        row.start = write;
        row.len = len;
        if row.len == 0 {
            // A protected cone row stays verbatim — `0·x ≤ h` is the cone
            // slack `s = h`, not an orthant feasibility check.
            if is_protected(row.orig) {
                out.push(row);
                continue;
            }
            // Row reduced to `0 (cmp) rhs`: a feasibility check, on a
            // residual that is only meaningful down to the rounding error
            // of the substitution that produced it.
            let tol = EMPTY_ROW_TOL * (1.0 + row.scale);
            let kind = if is_equality {
                "equality"
            } else {
                "inequality"
            };
            let violated = if is_equality {
                row.rhs.abs() > tol
            } else {
                row.rhs < -tol
            };
            if violated {
                return Err(InfeasibleTrigger {
                    screen: "row emptied by substitution is inconsistent",
                    detail: format!(
                        "{kind} row {}: residual {:e} exceeds tolerance {tol:e} \
                         (cancellation scale {:e})",
                        row.orig, row.rhs, row.scale
                    ),
                });
            }
            // Feasible empty row: drop it (no coefficients, no dual).
            continue;
        }
        write += len;
        out.push(row);
    }
    coeffs.truncate(write);
    coeffs.shrink_to_fit();
    Ok(RowSet { coeffs, rows: out })
}

/// [`merge_sort_coeffs`] on a slice, in place: the merged entries are moved
/// to the front and their count returned. The same stable sort and the same
/// summation order, so the same values to the bit.
fn merge_sort_slice(coeffs: &mut [(usize, f64)]) -> usize {
    coeffs.sort_by_key(|&(c, _)| c);
    let mut w = 0;
    for i in 0..coeffs.len() {
        let (c, v) = coeffs[i];
        if w > 0 && coeffs[w - 1].0 == c {
            coeffs[w - 1].1 += v;
        } else {
            coeffs[w] = (c, v);
            w += 1;
        }
    }
    let mut k = 0;
    for i in 0..w {
        if coeffs[i].1 != 0.0 {
            coeffs[k] = coeffs[i];
            k += 1;
        }
    }
    k
}

/// Relative size below which a sum computed by a presolve substitution is
/// taken to be an exact cancellation (gh#1355).
///
/// A substitution writes `v_k - f*w_k` into a coefficient, a cost or a
/// right-hand side. When those terms cancel in exact arithmetic the computed
/// result is not zero but a residue of a few ULPs of the terms, and the next
/// round reads that residue as structure: a redundant row `2.2e-16*x = 7.1e-15`
/// becomes a singleton that fixes `x = 32` (a wrong `Optimal`), a cost of
/// `8.9e-16` on a free column becomes a proof of unboundedness. So a result
/// within `CANCEL_TOL` of the magnitude of the terms that produced it is
/// snapped to zero. `1e-12` is a few thousand ULPs: room for the handful of
/// operations a substitution chains, and still far below any coefficient a
/// model means. A value that small relative to the terms it came from is
/// noise whatever it is: its own relative error is already `~1e-4`.
pub(crate) const CANCEL_TOL: f64 = 1e-12;

/// `sum` snapped to zero when it is within [`CANCEL_TOL`] of `mag`, the sum
/// of the magnitudes of the terms that produced it (gh#1355).
pub(crate) fn snap_cancelled(sum: f64, mag: f64) -> f64 {
    if sum.abs() <= CANCEL_TOL * mag {
        0.0
    } else {
        sum
    }
}

/// [`merge_sort_coeffs`] for a row a substitution has just rewritten:
/// duplicate columns are merged, and a merged entry that cancels to within
/// [`CANCEL_TOL`] of the terms summed into it is dropped as an exact zero
/// (gh#1355). A column that appears once is never touched.
pub(crate) fn merge_sort_coeffs_cancelling(coeffs: &mut Vec<(usize, f64)>) {
    coeffs.sort_by_key(|&(c, _)| c);
    let mut merged: Vec<(usize, f64, f64)> = Vec::with_capacity(coeffs.len());
    for &(c, v) in coeffs.iter() {
        if let Some(last) = merged.last_mut()
            && last.0 == c
        {
            last.1 += v;
            last.2 += v.abs();
            continue;
        }
        merged.push((c, v, v.abs()));
    }
    coeffs.clear();
    coeffs.extend(
        merged
            .into_iter()
            .map(|(c, v, mag)| (c, snap_cancelled(v, mag)))
            .filter(|&(_, v)| v != 0.0),
    );
}

/// Sort coefficients by column and merge any duplicate columns (a
/// variable appearing twice in one row). Drops entries that cancel to 0.
pub(crate) fn merge_sort_coeffs(coeffs: &mut Vec<(usize, f64)>) {
    coeffs.sort_by_key(|&(c, _)| c);
    let mut merged: Vec<(usize, f64)> = Vec::with_capacity(coeffs.len());
    for &(c, v) in coeffs.iter() {
        if let Some(last) = merged.last_mut() {
            if last.0 == c {
                last.1 += v;
                continue;
            }
        }
        merged.push((c, v));
    }
    merged.retain(|&(_, v)| v != 0.0);
    *coeffs = merged;
}

/// Relative tolerance for confirming two rows are scalar multiples.
const PARALLEL_TOL: f64 = 1e-9;

/// Canonical pivot used to normalize a row for *parallel* (scalar-
/// multiple) detection: its first coefficient (the rows' coeffs are
/// sorted by column). For inequalities we divide by the pivot's
/// **magnitude** so only *positive* multiples — same inequality direction
/// — normalize alike; for equalities we divide by the **signed** pivot so
/// `±` multiples (the same constraint either way) match.
fn pivot_divisor(coeffs: &[(usize, f64)], is_equality: bool) -> f64 {
    // Empty (coupled cone) rows are never grouped/merged, so any nonzero
    // divisor is fine; guard the index to keep normalization panic-free.
    let p = coeffs.first().map_or(1.0, |&(_, v)| v);
    if is_equality { p } else { p.abs() }
}

/// Hash a row's normalized coefficient pattern, `coeffs / divisor`. Values
/// are quantized so exact scalar multiples hash together; the hash is only a
/// *filter* (a quantize boundary can split a true pair into different
/// buckets, which merely misses a reduction — never a wrong merge, since
/// membership is confirmed by [`approx_parallel`]).
///
/// The normalized values are computed on the fly rather than stored: keeping
/// them was a second copy of every row's coefficients, alive through the
/// whole pass (gh#1246).
fn parallel_signature(coeffs: &[(usize, f64)], is_equality: bool) -> u64 {
    let d = pivot_divisor(coeffs, is_equality);
    let mut h = DefaultHasher::new();
    coeffs.len().hash(&mut h);
    for &(c, v) in coeffs {
        c.hash(&mut h);
        ((v / d / PARALLEL_TOL).round() as i64).hash(&mut h);
    }
    h.finish()
}

/// Confirm two rows' normalized patterns are equal to `PARALLEL_TOL` (same
/// columns, matching values). Conservative: only true scalar multiples
/// pass, so a wrong merge is impossible.
fn approx_parallel(a: &[(usize, f64)], b: &[(usize, f64)], is_equality: bool) -> bool {
    let (da, db) = (pivot_divisor(a, is_equality), pivot_divisor(b, is_equality));
    a.len() == b.len()
        && a.iter().zip(b).all(|(&(ca, va), &(cb, vb))| {
            let (va, vb) = (va / da, vb / db);
            ca == cb && (va - vb).abs() <= PARALLEL_TOL * (1.0 + va.abs().max(vb.abs()))
        })
}

/// Remove **parallel** rows (scalar multiples of one another), the
/// generalization of exact-duplicate removal (PaPILO's parallel-row
/// reduction). Normalized signatures are computed in parallel (rayon);
/// grouping and the per-group decision are serial and cheap.
///
/// Dual recovery stays trivial because we always keep an *original* row in
/// its own frame and set every dropped row's multiplier to 0 (the kept row
/// carries the constraint):
/// - equalities — all scalar multiples represent one constraint; their
///   *normalized* right-hand sides must agree, else the system is
///   infeasible. Keep the first; drop the rest.
/// - inequalities — positive multiples of one direction; keep the **most
///   restrictive** original row (smallest normalized rhs `h / |pivot|`)
///   and drop the looser ones, which it implies.
fn dedup_rows(
    set: RowSet,
    is_equality: bool,
    protected: &[bool],
) -> Result<RowSet, InfeasibleTrigger> {
    if set.rows.len() < 2 {
        return Ok(set);
    }
    let rows = &set.rows;
    let co = |i: usize| set.coeffs(&rows[i]);
    // A row is protected (never merged) when its *original* index is marked
    // — used to keep coupled cone rows verbatim.
    let is_protected = |i: usize| protected.get(rows[i].orig).copied().unwrap_or(false);

    // Parallel: hash each row's normalized pattern (PaPILO-style
    // hashing-based pairing, generalized to scalar multiples).
    //
    // Rows are grouped by sorting `(signature, index)` pairs, so a bucket is a
    // run of equal signatures with its rows in index order — the order a
    // `HashMap<u64, Vec<usize>>` built by a forward scan gave them, without
    // one `Vec` per row (gh#1246). Protected rows are excluded from grouping,
    // so they are never dropped and never drop others.
    assert!(u32::try_from(rows.len()).is_ok(), "row index exceeds u32");
    let mut sigs: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|&(i, _)| !is_protected(i))
        .map(|(i, r)| (parallel_signature(set.coeffs(r), is_equality), i as u32))
        .collect();
    sigs.par_sort_unstable();

    // Normalized rhs of a row, for the tightness / consistency decisions.
    let norm_rhs = |i: usize| rows[i].rhs / pivot_divisor(co(i), is_equality);

    let mut keep = vec![true; rows.len()];
    let mut idxs: Vec<usize> = Vec::new();
    for bucket in sigs.chunk_by(|p, q| p.0 == q.0) {
        if bucket.len() < 2 {
            continue;
        }
        idxs.clear();
        idxs.extend(bucket.iter().map(|&(_, i)| i as usize));
        // Within a signature bucket, partition into confirmed-parallel
        // groups (guards against quantization collisions).
        let mut handled = vec![false; idxs.len()];
        for a in 0..idxs.len() {
            if handled[a] {
                continue;
            }
            let mut group = vec![idxs[a]];
            handled[a] = true;
            for b in (a + 1)..idxs.len() {
                if !handled[b] && approx_parallel(co(idxs[a]), co(idxs[b]), is_equality) {
                    handled[b] = true;
                    group.push(idxs[b]);
                }
            }
            if group.len() < 2 {
                continue;
            }
            if is_equality {
                // Parallel equalities: normalized rhs must agree, else the
                // two scaled-identical constraints are contradictory.
                let r0 = norm_rhs(group[0]);
                for &g in &group[1..] {
                    if (norm_rhs(g) - r0).abs() > PARALLEL_TOL * (1.0 + r0.abs()) {
                        return Err(InfeasibleTrigger {
                            screen: "parallel equalities disagree",
                            detail: format!(
                                "equality rows {} and {} are scalar multiples with \
                                 normalized right-hand sides {r0:e} and {:e}",
                                rows[group[0]].orig,
                                rows[g].orig,
                                norm_rhs(g)
                            ),
                        });
                    }
                }
                for &g in &group[1..] {
                    keep[g] = false;
                }
            } else {
                // Parallel inequalities: keep the most restrictive original
                // row (smallest normalized rhs); it implies the rest.
                let tightest = *group
                    .iter()
                    .min_by(|&&p, &&q| norm_rhs(p).partial_cmp(&norm_rhs(q)).unwrap())
                    .unwrap();
                for &g in &group {
                    if g != tightest {
                        keep[g] = false;
                    }
                }
            }
        }
    }

    let RowSet { coeffs, rows } = set;
    let rows = rows
        .into_iter()
        .zip(keep)
        .filter_map(|(r, k)| if k { Some(r) } else { None })
        .collect();
    Ok(RowSet { coeffs, rows })
}

/// Summary of what presolve removed, for logging and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PresolveStats {
    /// Variables in the original problem.
    pub orig_vars: usize,
    /// Variables in the reduced problem.
    pub reduced_vars: usize,
    /// Equality + inequality rows in the original problem.
    pub orig_rows: usize,
    /// Equality + inequality rows in the reduced problem.
    pub reduced_rows: usize,
    /// Variables fixed by a singleton equality row.
    pub fixed_vars: usize,
    /// Free / linear-only columns pinned to a bound and dropped.
    pub free_cols_fixed: usize,
    /// Free column singletons substituted out (each also removes a row).
    pub free_col_singletons: usize,
    /// Forcing rows: each pins all its variables to a bound and is dropped.
    pub forcing_rows: usize,
    /// Dominated columns fixed to a bound and dropped.
    pub dominated_cols: usize,
    /// Columns fixed at their lower bound because a convex combination of
    /// two others with the same support costs strictly less (gh#1246).
    pub convex_dominated_cols: usize,
    /// Implied-free columns substituted out of an equality row, each also
    /// removing that row (gh#1246).
    pub implied_free_cols: usize,
    /// Variable bounds tightened by domain propagation.
    pub tightened_bounds: usize,
    /// Finite bound sides removed from the problem handed to the solver
    /// because the remaining rows imply them (gh#1246). Counts both tightened
    /// sides presolve derived itself and declared ones.
    pub relaxed_bounds: usize,
    /// Variables folded onto another by a two-variable equality row
    /// (doubleton aggregation). Each also consumes its row.
    pub aggregated_vars: usize,
    /// Columns removed by LP folding: merged into a class of interchangeable
    /// columns that the solver sees as one (gh#1246).
    pub folded_cols: usize,
    /// Rows removed by LP folding, likewise.
    pub folded_rows: usize,
    /// Layers in the reduction chain — how many passes the fixpoint took.
    /// One round contributes one or two (the catalog pass, and an
    /// aggregation when one fired). `1` whenever the handle *is* a single
    /// layer, which covers the conic path, a no-op presolve, and a fixpoint
    /// that converged in one round alike — those are the same object here.
    pub rounds: usize,
    /// Why the fixpoint iteration stopped (gh #527). [`FixpointExit::RoundCap`]
    /// means the reduction below is a **truncation**, not the fixpoint
    /// presolve documents — reductions were still firing when the layer cap
    /// stopped them, and a different cap would have handed the solver a
    /// different problem.
    pub exit: FixpointExit,
}

impl PresolveStats {
    /// Did presolve remove anything?
    pub fn reduced_anything(&self) -> bool {
        self.reduced_vars < self.orig_vars || self.reduced_rows < self.orig_rows
    }
}

impl Presolve {
    /// The presolve that leaves `prob` as it is.
    fn of_nothing(prob: &QpProblem) -> Presolve {
        Presolve {
            reduced: prob.clone(),
            layer_obj_offset: 0.0,
            orig_n: prob.n,
            orig_m_eq: prob.m_eq(),
            orig_m_ineq: prob.m_ineq(),
            kept_cols: (0..prob.n).collect(),
            kept_eq: (0..prob.m_eq()).collect(),
            kept_ineq: (0..prob.m_ineq()).collect(),
            tightened: Vec::new(),
            undo: None,
            tail: None,
            orig: Orig::Owned(prob.clone()),
            red_shape: None,
            stack: Vec::new(),
            chain: Vec::new(),
            discarded_infeasibility: None,
            exit: FixpointExit::Fixpoint,
            ray: false,
        }
    }

    /// An infeasibility claim the full catalog raised that the confirming
    /// re-derivation would not reproduce, so [`presolve`] discarded it and
    /// returned this reduction instead (gh #523).
    ///
    /// `None` on every normal solve. When it is `Some`, presolve came within
    /// one speculative fixing of answering `Infeasible_Problem_Detected` on a
    /// problem it could not otherwise prove infeasible — worth surfacing,
    /// because the guard turns that into a few lost eliminations rather than
    /// a wrong answer, and nobody finds the underlying bug if the near-miss
    /// is silent.
    pub fn discarded_infeasibility(&self) -> Option<&InfeasibleTrigger> {
        self.discarded_infeasibility.as_ref()
    }

    /// The cone partition of the *reduced* inequality block, given the
    /// original `cones`. Walks the kept inequality rows (a cone-aware
    /// presolve never drops or reorders a second-order-cone block, so each
    /// cone's surviving rows stay contiguous) and run-length-encodes them by
    /// source cone. Orthant blocks may shrink (or vanish); SOC blocks keep
    /// their full dimension. Use after [`presolve_conic`] (a single pass).
    pub fn reduced_cones(&self, cones: &[ConeSpec]) -> Vec<ConeSpec> {
        // Original inequality row → cone index.
        let mut row_cone = vec![usize::MAX; self.orig_m_ineq];
        let mut r = 0;
        for (ci, spec) in cones.iter().enumerate() {
            for _ in 0..spec.dim() {
                if r < row_cone.len() {
                    row_cone[r] = ci;
                }
                r += 1;
            }
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.kept_ineq.len() {
            let ci = row_cone[self.kept_ineq[i]];
            let mut j = i;
            while j < self.kept_ineq.len() && row_cone[self.kept_ineq[j]] == ci {
                j += 1;
            }
            let count = j - i;
            out.push(match cones[ci] {
                ConeSpec::Nonneg(_) => ConeSpec::Nonneg(count),
                ConeSpec::SecondOrder(_) => ConeSpec::SecondOrder(count),
                // Non-symmetric cones are fixed at 3 rows and are not split or
                // merged by presolve.
                ConeSpec::Exponential => ConeSpec::Exponential,
                ConeSpec::Power(a) => ConeSpec::Power(a),
                // PSD blocks are structurally coupled (svec of a fixed n×n)
                // and likewise pass through unchanged.
                ConeSpec::Psd(n) => ConeSpec::Psd(n),
            });
            i = j;
        }
        out
    }

    /// Is this the implied-bound layer [`relax_implied_bounds`] builds?
    fn is_relax_layer(&self) -> bool {
        !self.stack.is_empty()
            && self
                .stack
                .iter()
                .all(|r| matches!(r, Reduction::RedundantBound { .. }))
    }

    /// Move this layer's reduced problem out, leaving a shell that keeps
    /// what a layer still reads of it once the next layer exists (gh#1243).
    ///
    /// In a fixpoint chain the reduced problem of layer `k` is, byte for
    /// byte, the `orig` of layer `k + 1` (and the last layer's is the
    /// wrapper's `reduced`), so holding it in both places doubled every
    /// intermediate problem for the life of the solve. A layer reads its own
    /// `reduced` only for its dimensions ([`Self::changed`],
    /// [`Self::stats_once`]) and its box ([`Self::project_warm_once`]);
    /// postsolve reads `orig`, never `reduced`. Since gh#1246 the dimensions
    /// come from [`RedShape`] and a chain's projection walks the boxes from
    /// the [`Undo`] records, so the shell keeps nothing but `n`.
    fn take_reduced(&mut self) -> QpProblem {
        let shell = QpProblem {
            n: self.reduced.n,
            p_lower: Vec::new(),
            c: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            g: Vec::new(),
            h: Vec::new(),
            lb: Vec::new(),
            ub: Vec::new(),
        };
        self.red_shape = Some(RedShape {
            n: self.reduced.n,
            m_eq: self.reduced.m_eq(),
            m_ineq: self.reduced.m_ineq(),
        });
        std::mem::replace(&mut self.reduced, shell)
    }

    /// `kept_cols` (`0`), `kept_eq` (`1`) or `kept_ineq` (`2`), rebuilt when
    /// it was dropped as the identity.
    fn kept(&self, which: usize) -> std::borrow::Cow<'_, [usize]> {
        let v = match which {
            0 => &self.kept_cols,
            1 => &self.kept_eq,
            _ => &self.kept_ineq,
        };
        match &self.undo {
            None => std::borrow::Cow::Borrowed(v),
            Some(u) => std::borrow::Cow::Owned(match which {
                0 => complement(self.orig_n, &u.gone_cols),
                1 => complement(self.orig_m_eq, &u.gone_eq),
                _ => complement(self.orig_m_ineq, &u.gone_ineq),
            }),
        }
    }

    /// The reduced problem's dimensions, whether or not it has moved on.
    fn red_dims(&self) -> (usize, usize, usize) {
        match &self.red_shape {
            Some(r) => (r.n, r.m_eq, r.m_ineq),
            None => (self.reduced.n, self.reduced.m_eq(), self.reduced.m_ineq()),
        }
    }

    /// Did this single pass change anything (a reduction, or a dropped
    /// row)? Used by [`presolve`] to detect the fixpoint.
    fn changed(&self) -> bool {
        !self.stack.is_empty()
            || !self.tightened.is_empty()
            || self.red_dims().0 < self.orig_n
            || self.red_dims().1 + self.red_dims().2 < self.orig_m_eq + self.orig_m_ineq
    }

    /// Reduction summary (sizes before/after and counts by reduction). For
    /// an iterated presolve, counts aggregate over the rounds.
    pub fn stats(&self) -> PresolveStats {
        if self.chain.is_empty() {
            return self.stats_once();
        }
        let mut s = PresolveStats {
            orig_vars: self.orig_n,
            reduced_vars: self.reduced.n,
            orig_rows: self.orig_m_eq + self.orig_m_ineq,
            reduced_rows: self.reduced.m_eq() + self.reduced.m_ineq(),
            exit: self.exit,
            rounds: self.chain.len(),
            ..Default::default()
        };
        for layer in &self.chain {
            let ls = layer.stats_once();
            s.fixed_vars += ls.fixed_vars;
            s.free_cols_fixed += ls.free_cols_fixed;
            s.free_col_singletons += ls.free_col_singletons;
            s.forcing_rows += ls.forcing_rows;
            s.dominated_cols += ls.dominated_cols;
            s.convex_dominated_cols += ls.convex_dominated_cols;
            s.implied_free_cols += ls.implied_free_cols;
            s.tightened_bounds += ls.tightened_bounds;
            s.relaxed_bounds += ls.relaxed_bounds;
            s.aggregated_vars += ls.aggregated_vars;
            s.folded_cols += ls.folded_cols;
            s.folded_rows += ls.folded_rows;
        }
        // The implied-bound pass is a layer of the chain but not a round of
        // the fixpoint: `rounds` is what the `cap-truncated after N layers`
        // and deadline messages report, and it should not move by one
        // because a bound was found redundant at the end, or the result
        // folded.
        let relax = self
            .chain
            .iter()
            .filter(|l| {
                l.is_relax_layer() || matches!(l.stack.as_slice(), [Reduction::Fold { .. }])
            })
            .count();
        s.rounds = (self.chain.len() - relax).max(1);
        s
    }

    fn stats_once(&self) -> PresolveStats {
        let mut s = PresolveStats {
            orig_vars: self.orig_n,
            reduced_vars: self.red_dims().0,
            orig_rows: self.orig_m_eq + self.orig_m_ineq,
            reduced_rows: self.red_dims().1 + self.red_dims().2,
            exit: self.exit,
            // This handle is exactly one layer, however it was reached.
            rounds: 1,
            ..Default::default()
        };
        s.tightened_bounds = self.tightened.len();
        for r in &self.stack {
            match r {
                Reduction::FixedVar { .. } => s.fixed_vars += 1,
                Reduction::FreeColumnFixed { .. } => s.free_cols_fixed += 1,
                Reduction::FreeColSingleton { .. } => s.free_col_singletons += 1,
                Reduction::ForcingRow { .. } => s.forcing_rows += 1,
                Reduction::DominatedColumn { .. } => s.dominated_cols += 1,
                Reduction::ConvexDominated { .. } => s.convex_dominated_cols += 1,
                Reduction::ImpliedFreeSub { .. } => s.implied_free_cols += 1,
                Reduction::RedundantBound { .. } => s.relaxed_bounds += 1,
                // A whole pass in one entry: report what its plan achieved.
                Reduction::Aggregate { plan } => {
                    s.aggregated_vars += plan.report.n_aggregated_vars;
                    // A singleton row the aggregation's fixed point reached
                    // is the same reduction `FixedVar` performs, so it is
                    // counted in the same column.
                    s.fixed_vars += plan.report.n_constant_vars;
                }
                Reduction::Fold { plan } => {
                    let (n, m_eq, m_ineq) = plan.dims();
                    s.folded_cols += plan.col_class.len() - n;
                    s.folded_rows += plan.eq_class.len() + plan.ineq_class.len() - m_eq - m_ineq;
                }
            }
        }
        s
    }

    /// Constant the whole reduction moved into the objective: adding this
    /// to the reduced problem's objective gives the original problem's.
    ///
    /// For an iterated presolve that is the **sum over the chain**, one term
    /// per layer, because layer `k+1` reduces layer `k`'s reduced problem:
    /// `obj_orig = obj_reduced + Σₖ offsetₖ`. The wrapper object itself
    /// substitutes nothing, so reading a stored field instead reported `0.0`
    /// for every multi-layer reduction — which this repo's own CHANGELOG
    /// calls the common case (gh #697). Computed here so it cannot go stale.
    pub fn obj_offset(&self) -> f64 {
        if self.chain.is_empty() {
            return self.layer_obj_offset;
        }
        self.chain.iter().map(|l| l.obj_offset()).sum()
    }

    /// Map an original-space [`QpWarmStart`](crate::ipm::QpWarmStart) into
    /// reduced space (gather survivors, clamp the primal, drop and report
    /// eliminated-row dual mass — re-derived from stationarity at postsolve).
    ///
    /// `None` on a shape mismatch (caller goes cold). Chained layers fold in
    /// order.
    pub fn project_warm(
        &self,
        warm: &crate::ipm::QpWarmStart,
    ) -> Option<(crate::ipm::QpWarmStart, ConvexWarmReport)> {
        if self.chain.is_empty() {
            let (lb, ub) = (&self.reduced.lb, &self.reduced.ub);
            return self.project_warm_once(warm, lb, ub).map(|(w, mut r)| {
                r.layers = 1;
                (w, r)
            });
        }
        // Each layer clamps to its own reduced box. A chain keeps those boxes
        // only as `Undo` records (gh#1246), so walk back to the input box once
        // and then forward through the layers.
        let mut boxes = Vec::with_capacity(self.chain.len());
        let (mut lb, mut ub) = (self.reduced.lb.clone(), self.reduced.ub.clone());
        let mut st = self.tail_state();
        for layer in self.chain.iter().rev() {
            boxes.push((lb.clone(), ub.clone()));
            if let Some(u) = &layer.undo {
                st = u.backward(&st, (layer.orig_n, layer.orig_m_eq, layer.orig_m_ineq));
                lb = st.lb.clone();
                ub = st.ub.clone();
            }
        }
        boxes.reverse();
        let mut cur = warm.clone();
        let mut rep = ConvexWarmReport::default();
        for (layer, (lb, ub)) in self.chain.iter().zip(&boxes) {
            let (next, r) = layer.project_warm_once(&cur, lb, ub)?;
            rep.dropped_eq_l1 += r.dropped_eq_l1;
            rep.dropped_ineq_l1 += r.dropped_ineq_l1;
            rep.x_clamped += r.x_clamped;
            rep.layers += 1;
            cur = next;
        }
        Some((cur, rep))
    }

    /// One layer of [`Self::project_warm`].
    fn project_warm_once(
        &self,
        warm: &crate::ipm::QpWarmStart,
        red_lb: &[f64],
        red_ub: &[f64],
    ) -> Option<(crate::ipm::QpWarmStart, ConvexWarmReport)> {
        let red_lb_of = |i: usize| red_lb.get(i).copied().unwrap_or(crate::qp::NEG_INF);
        let red_ub_of = |i: usize| red_ub.get(i).copied().unwrap_or(crate::qp::POS_INF);
        if warm.x.len() != self.orig_n
            || warm.y.len() != self.orig_m_eq
            || warm.z.len() != self.orig_m_ineq
            || warm.z_lb.len() != self.orig_n
            || warm.z_ub.len() != self.orig_n
        {
            return None;
        }
        let mut x = vec![0.0; self.red_dims().0];
        for (newc, &oldc) in self.kept(0).iter().enumerate() {
            if oldc < warm.x.len() && newc < x.len() {
                x[newc] = warm.x[oldc];
            }
        }
        let mut x_clamped = 0usize;
        for (i, v) in x.iter_mut().enumerate() {
            if let Some(c) = pounce_presolve::clamp_seed(*v, red_lb_of(i), red_ub_of(i)) {
                x_clamped += 1;
                *v = c;
            }
        }
        let mut y = vec![0.0; self.red_dims().1];
        for (newr, &oldr) in self.kept(1).iter().enumerate() {
            if oldr < warm.y.len() && newr < y.len() {
                y[newr] = warm.y[oldr];
            }
        }
        let mut z = vec![0.0; self.red_dims().2];
        for (newr, &oldr) in self.kept(2).iter().enumerate() {
            if oldr < warm.z.len() && newr < z.len() {
                z[newr] = warm.z[oldr];
            }
        }
        let mut z_lb = vec![0.0; self.red_dims().0];
        let mut z_ub = vec![0.0; self.red_dims().0];
        for (newc, &oldc) in self.kept(0).iter().enumerate() {
            if oldc < warm.z_lb.len() && newc < z_lb.len() {
                // A side the reduced problem does not carry (an implied bound
                // relaxed away, gh#1246) has no multiplier to seed.
                if red_lb_of(newc) > -BOUND_INF {
                    z_lb[newc] = warm.z_lb[oldc];
                }
                if red_ub_of(newc) < BOUND_INF {
                    z_ub[newc] = warm.z_ub[oldc];
                }
            }
        }
        // A fold's reduced multiplier is the sum over its class, which lifts
        // back to the class's members when they share it (gh#1246).
        if let [Reduction::Fold { plan }] = self.stack.as_slice() {
            let (n, m_eq, m_ineq) = plan.dims();
            y = crate::fold::gather_sum(&warm.y, &plan.eq_class, m_eq);
            z = crate::fold::gather_sum(&warm.z, &plan.ineq_class, m_ineq);
            let zl = crate::fold::gather_sum(&warm.z_lb, &plan.col_class, n);
            let zu = crate::fold::gather_sum(&warm.z_ub, &plan.col_class, n);
            for k in 0..n {
                z_lb[k] = if red_lb_of(k) > -BOUND_INF {
                    zl[k]
                } else {
                    0.0
                };
                z_ub[k] = if red_ub_of(k) < BOUND_INF { zu[k] } else { 0.0 };
            }
        }
        let kept_eq = {
            let mut kept = vec![false; self.orig_m_eq];
            for &o in self.kept(1).iter() {
                if o < kept.len() {
                    kept[o] = true;
                }
            }
            kept
        };
        let kept_ineq = {
            let mut kept = vec![false; self.orig_m_ineq];
            for &o in self.kept(2).iter() {
                if o < kept.len() {
                    kept[o] = true;
                }
            }
            kept
        };
        let dropped_eq_l1: f64 = warm
            .y
            .iter()
            .enumerate()
            .filter(|(i, _)| !kept_eq[*i])
            .map(|(_, &v)| v.abs())
            .sum();
        let dropped_ineq_l1: f64 = warm
            .z
            .iter()
            .enumerate()
            .filter(|(i, _)| !kept_ineq[*i])
            .map(|(_, &v)| v.abs())
            .sum();
        // A fold drops no row's multiplier: it is summed into its class.
        let folds = matches!(self.stack.as_slice(), [Reduction::Fold { .. }]);
        let (dropped_eq_l1, dropped_ineq_l1) = if folds {
            (0.0, 0.0)
        } else {
            (dropped_eq_l1, dropped_ineq_l1)
        };
        Some((
            crate::ipm::QpWarmStart {
                x,
                y,
                z,
                z_lb,
                z_ub,
            },
            ConvexWarmReport {
                dropped_eq_l1,
                dropped_ineq_l1,
                x_clamped,
                layers: 0,
            },
        ))
    }

    /// Lift a **Farkas ray** `(y, z)` of the reduced problem to the original
    /// rows (gh#1181), for an infeasibility certificate.
    ///
    /// [`Self::postsolve`] lifts *optimal* duals: every multiplier it has to
    /// reconstruct — a fixing row's, a free-column singleton's consumed row's
    /// (`−c_col/a_col`), a forcing row's, and every tightened bound's
    /// re-attribution to the row that implied it — is read off the
    /// stationarity residual `Px + c + Aᵀy + Gᵀz` at the lifted point. A
    /// Farkas ray satisfies the *homogeneous* condition `Aᵀy + Gᵀz − z_lb +
    /// z_ub = 0` instead, so lifting it through that recovery adds `Px + c`
    /// terms that do not belong to it, and the lifted ray stops being a ray
    /// of the original problem. Measured on the 14 NETLIB-infeas models this
    /// path certifies after presolve has reduced them: 8 of the 14 lifted
    /// rays failed an independent Farkas check.
    ///
    /// The same recovery with the objective removed is the ray recovery, so
    /// this runs [`Self::postsolve`] on a copy of every layer with `c`, `P`
    /// and each stored `c_col` zeroed, from the reduced ray with `x = 0`.
    ///
    /// That alone is not enough, because postsolve also decides *which bound
    /// a multiplier belongs to* by where the lifted `x` sits: a tightened
    /// bound's multiplier moves to the row that implied it only if `x` is on
    /// the tightened bound and off the original one; the global recovery
    /// gives a column a bound multiplier only at a bound `x` is on; an
    /// aggregation hands a survivor's leftover to whichever cluster member
    /// `x` puts on a bound. A ray has no point to be on anything, so on this
    /// copy (`ray = true`) each of those tests becomes "the bound is finite",
    /// and the aggregation hands the leftover to the column whose bound the
    /// reduced one was transferred from (`x_l_src` / `x_u_src`). Re-attributing
    /// a tightened bound's whole multiplier to its implying row is exact for a
    /// ray: `μ/coef` on the row, with the other columns' multipliers at the
    /// bounds the implied bound was computed from, contributes the same `μ·u'`
    /// to the Farkas value.
    /// Only the duals are returned; the lifted point means nothing for a ray.
    /// Nothing here changes what [`Self::postsolve`] returns, so no solve's
    /// reported point, objective or multipliers move.
    pub fn postsolve_farkas(&self, red: &QpSolution) -> (Vec<f64>, Vec<f64>) {
        let mut view = self.clone();
        view.drop_objective();
        let red = QpSolution {
            x: vec![0.0; red.x.len()],
            iterates: Vec::new(),
            ..red.clone()
        };
        let lifted = view.postsolve(&red);
        (lifted.y, lifted.z)
    }

    /// Zero the objective this presolve recovers duals against, in every
    /// layer. See [`Self::postsolve_farkas`].
    fn drop_objective(&mut self) {
        self.ray = true;
        // A chain layer's input is materialized with the objective dropped
        // whenever `ray` is set (`Self::postsolve`).
        if let Orig::Owned(p) = &mut self.orig {
            p.c.iter_mut().for_each(|c| *c = 0.0);
            p.p_lower.clear();
        }
        for r in &mut self.stack {
            if let Reduction::FreeColSingleton { c_col, .. } = r {
                *c_col = 0.0;
            }
        }
        for layer in &mut self.chain {
            layer.drop_objective();
        }
    }

    /// Expand a reduced-problem solution back to the original space,
    /// recovering primal `x` and duals `(y, z)`. The `x` of a `DualInfeasible`
    /// is a ray, which no constant of a substitution is part of.
    pub fn postsolve(&self, red: &QpSolution) -> QpSolution {
        let mut sol = self.postsolve_point(red);
        if red.status == QpStatus::DualInfeasible {
            sol.x = self.postsolve_ray(red);
        }
        sol
    }

    /// The direction the lifted point moves in along the ray `red.x`: the
    /// difference of two, the second as far out as the constants are large.
    fn postsolve_ray(&self, red: &QpSolution) -> Vec<f64> {
        let size = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let at = |by: f64| {
            let x = red.x.iter().map(|v| by * v).collect();
            self.postsolve_point(&QpSolution { x, ..red.clone() }).x
        };
        let from = at(0.0);
        let length = size(&red.x);
        if !(length > 0.0 && length.is_finite() && size(&from).is_finite()) {
            return vec![0.0; from.len()];
        }
        let to = at(size(&from).max(1.0) / length);
        to.iter().zip(&from).map(|(to, from)| to - from).collect()
    }

    /// [`Self::postsolve`] of a point. For an iterated presolve, folds the
    /// per-round postsolves in reverse.
    fn postsolve_point(&self, red: &QpSolution) -> QpSolution {
        if self.chain.is_empty() {
            return match &self.orig {
                Orig::Owned(p) => self.postsolve_once(p, red),
                Orig::Unset => unreachable!("a standalone layer owns its input"),
            };
        }
        // Walk back from the final reduced problem, rebuilding each layer's
        // input from its `Undo` record and materializing one at a time
        // (gh#1246).
        let mut st = self.tail_state();
        let mut sol = red.clone();
        for layer in self.chain.iter().rev() {
            let undo = layer
                .undo
                .as_ref()
                .expect("a chain layer keeps its undo record");
            st = undo.backward(&st, (layer.orig_n, layer.orig_m_eq, layer.orig_m_ineq));
            let orig = View::materialize(&st, layer.ray);
            sol = layer.postsolve_once(&orig, &sol);
        }
        sol
    }

    /// The final reduced problem as a [`State`]: where a backward walk starts.
    fn tail_state(&self) -> State {
        State {
            c: self.reduced.c.clone(),
            b: self.reduced.b.clone(),
            h: self.reduced.h.clone(),
            lb: self.reduced.lb.clone(),
            ub: self.reduced.ub.clone(),
            view: self
                .tail
                .clone()
                .expect("a fixpoint wrapper keeps its tail view"),
        }
    }

    /// Expand a single pass's reduced solution back to its original space.
    fn postsolve_once(&self, orig: &QpProblem, red: &QpSolution) -> QpSolution {
        // An aggregation layer is a whole pass in one entry, with its own
        // primal lift and dual sweep; it never shares a layer with the
        // single-elimination catalog.
        let mut out = if let [Reduction::Aggregate { plan }] = self.stack.as_slice() {
            crate::aggregate::postsolve(orig, plan, red, self.ray)
        } else if let [Reduction::Fold { plan }] = self.stack.as_slice() {
            // Every column of a fold is the solver's own value, copied to its
            // class: none is computed, so none is clamped, and the lifted
            // multipliers already satisfy the original stationarity.
            return crate::fold::postsolve(plan, red);
        } else {
            self.postsolve_catalog(orig, red)
        };
        // [`QpIterate::objective`] is documented to be in the original
        // problem's coordinates, but the trace comes back from a solve of
        // the *reduced* problem — which differs by exactly the constant any
        // substitution moved into the objective. Put it back, per layer, so
        // the chain composes to the user's objective.
        if self.layer_obj_offset != 0.0 {
            for it in &mut out.iterates {
                it.objective += self.layer_obj_offset;
            }
        }
        // An eliminated column's primal is *computed* — a free-column
        // singleton back-substitutes its consumed row, an aggregation
        // evaluates `x = α·y + β` — so roundoff can leave it a few ulps
        // outside the box it is supposed to sit on, and a variable that far
        // outside a bound it is *pinned to* carries that bound's full
        // multiplier. On gh #745's `problem.nl` that is `1.2e-11` outside a
        // bound whose multiplier is `1e7`, i.e. `1.2e-4` of complementarity
        // reported on an otherwise converged solve. The box is part of the
        // model; put the value back inside it and let the excursion show up
        // where it belongs, as the row residual it actually is.
        //
        // Only the columns this layer *computed*. A kept column's value is the
        // reduced solve's own, and an unreduced solve's point is not clamped
        // either. Clamping it anyway moves its excursion into every row the
        // column sits in (gh#1246 finding 5): on proteindesign122trx11p8,
        // 52 363 columns at most `5.2e-15` below their zero lower bound, in
        // 254 dense rows, turned a postsolved point with a `1.1e-11` primal
        // residual into one at `2.1e-7`; it failed the KKT check and the whole
        // model was solved again without presolve, doubling the solve time.
        //
        // The reduced solve did not necessarily see this layer's box. Where
        // `relax_implied_bounds` dropped a side as implied by the rows
        // ([`Reduction::RedundantBound`]), the solve held the column to that
        // side only through the rows, so the returned point can sit outside it
        // by the rows' feasibility tolerance, not just by ulps: measured on 300
        // random LPs with a dropped side, up to `2.1e-9` outside, against
        // `1.1e-9` for an unreduced solve of the same models. That is accepted
        // for the same reason: clamping those columns puts the excursion into
        // the rows instead.
        let mut computed = vec![true; orig.n];
        for &c in self.kept(0).iter() {
            if c < orig.n {
                computed[c] = false;
            }
        }
        for i in 0..out.x.len().min(orig.n) {
            if computed[i] {
                out.x[i] = clamp_into_box(out.x[i], orig.lb_of(i), orig.ub_of(i));
            }
        }
        // Per layer, not once at the end: a bound can exist in *this* layer's
        // space and not survive outward (an aggregation pins a column to a
        // constant, a tightening turns a free column into a fixed one), and
        // the multiplier it carries is what the next layer out re-attributes
        // to the row that implied it. Repair here and that chain holds;
        // repair only at the end and the leftover has nowhere left to go.
        polish_bound_multipliers(orig, &mut out);
        out
    }

    /// [`Self::postsolve_once`] for a layer built by [`presolve_once`] —
    /// every reduction in the catalog except the aggregation, which has its
    /// own recovery.
    fn postsolve_catalog(&self, orig: &QpProblem, red: &QpSolution) -> QpSolution {
        let mut x = vec![0.0; self.orig_n];
        let mut y = vec![0.0; self.orig_m_eq];
        let mut z = vec![0.0; self.orig_m_ineq];

        // Primal: kept columns from the reduced solution.
        for (newc, &oldc) in self.kept(0).iter().enumerate() {
            x[oldc] = red.x[newc];
        }
        // Duals: kept rows from the reduced solution. Dropped rows
        // (empty / duplicate) stay 0, which is their correct multiplier.
        for (newr, &oldr) in self.kept(1).iter().enumerate() {
            y[oldr] = red.y[newr];
        }
        for (newr, &oldr) in self.kept(2).iter().enumerate() {
            z[oldr] = red.z[newr];
        }

        // Restore eliminated primals in two passes, ordered by dependency.
        //
        // A free-column-singleton recovers `x_col = (b_r − Σ_{j≠col} a_jr
        // x_j) / a_col`, so it *reads* the values of the other variables in
        // its consumed row. Those neighbours may themselves have been
        // eliminated by a **constant-valued** reduction (a fixed / free-fixed
        // / dominated / forced variable) earlier in the same pass — earlier,
        // hence *lower* on the stack. A plain reverse-LIFO replay would
        // restore the singleton (higher on the stack) before its constant
        // neighbour, reading a stale 0 for it and producing an infeasible
        // recovered point (the capri LP wrong-answer bug). The neighbours are
        // never themselves singletons (a free-column-singleton variable
        // appears in exactly one equality row — its own consumed row — so it
        // cannot appear in another singleton's row), so two passes suffice:
        //   1. all constant-valued primal restorations (any order — they
        //      depend on nothing); then
        //   2. the formula-based free-column-singletons, which now read fully
        //      restored neighbours.
        for r in self.stack.iter().rev() {
            match r {
                Reduction::FixedVar { col, value, .. } => x[*col] = *value,
                Reduction::FreeColumnFixed { col, value } => x[*col] = *value,
                Reduction::ForcingRow { cols, .. } => {
                    // Each forced variable sits at the stored bound value.
                    for &(col, _, value, _) in cols {
                        x[col] = value;
                    }
                }
                Reduction::DominatedColumn { col, value, .. } => x[*col] = *value,
                Reduction::ConvexDominated { col, value } => x[*col] = *value,
                // Restored in the second pass (depends on its neighbours).
                Reduction::FreeColSingleton { .. } | Reduction::ImpliedFreeSub { .. } => {}
                // The variable is kept; only its box changed, so its primal
                // comes from the reduced solution (already mapped above).
                Reduction::RedundantBound { .. } => {}
                // Unreachable: an aggregation layer returned above, before
                // any of this. Left as a no-op rather than a panic so the
                // arm can never be the thing that fails a solve.
                Reduction::Aggregate { .. } | Reduction::Fold { .. } => {}
            }
        }
        for r in &self.stack {
            if let Reduction::FreeColSingleton {
                col,
                eq_row,
                a_coef,
                ..
            } = r
            {
                // x_col = (b_r − Σ_{j≠col} a_jr x_j) / a_col.
                let mut acc = orig.b[*eq_row];
                for t in &orig.a {
                    if t.row == *eq_row && t.col != *col {
                        acc -= t.val * x[t.col];
                    }
                }
                x[*col] = acc / a_coef;
            }
        }
        // Implied-free substitutions: the same expression. Their rows are
        // grouped once, because a layer may hold thousands of them and the
        // loop above scans every triplet per entry. The pivot rows of one
        // layer contain no other column it eliminates, so order is free.
        if self
            .stack
            .iter()
            .any(|r| matches!(r, Reduction::ImpliedFreeSub { .. }))
        {
            let rows = group_by_row(&orig.a, orig.m_eq());
            for r in &self.stack {
                if let Reduction::ImpliedFreeSub {
                    col,
                    eq_row,
                    a_coef,
                } = r
                {
                    let mut acc = orig.b[*eq_row];
                    for &(k, v) in &rows[*eq_row] {
                        if k != *col {
                            acc -= v * x[k];
                        }
                    }
                    x[*col] = acc / a_coef;
                }
            }
        }

        // Free-column-singleton consumed-row multipliers have the unique
        // value y_r = −c_col / a_col (from stationarity of the eliminated
        // free variable, which has no P/G terms).
        for r in &self.stack {
            if let Reduction::FreeColSingleton {
                eq_row,
                a_coef,
                c_col,
                ..
            } = r
            {
                y[*eq_row] = -c_col / a_coef;
            }
        }

        // Recover each fixing row's multiplier from stationarity for its
        // variable: with all primals and other duals known,
        //   (Px)_k + c_k + (Aᵀy)_k + (Gᵀz)_k + a·y_fix = 0
        //   ⇒ y_fix = −[(Px)_k + c_k + (Aᵀy)_k + (Gᵀz)_k] / a.
        let n = self.orig_n;
        let mut grad = vec![0.0; n];
        grad[..n].copy_from_slice(&orig.c[..n]);
        orig.p_mul(&x, &mut grad);
        orig.at_mul(&y, &mut grad);
        orig.gt_mul(&z, &mut grad);
        for r in &self.stack {
            match r {
                Reduction::FixedVar {
                    col,
                    eq_row,
                    a_coef,
                    ..
                }
                // The consumed row of an implied-free substitution: the
                // column's stationarity with its bound multipliers at zero.
                | Reduction::ImpliedFreeSub {
                    col,
                    eq_row,
                    a_coef,
                } => y[*eq_row] = -grad[*col] / a_coef,
                _ => {}
            }
        }

        // Forcing-row multipliers. `grad` (above, = grad0) is each pinned
        // variable's reduced cost *excluding* the forcing row (its
        // multiplier is still 0). The row multiplier is the tightest value
        // making every pinned variable's bound multiplier correctly signed:
        //   min-vertex  ⇒ mult = maxⱼ(−gradⱼ/coefⱼ)  (clamped ≥ 0 if ≤-row);
        //   max-vertex  ⇒ mult = minⱼ(−gradⱼ/coefⱼ)  (equalities only).
        // (The pinned variables' bound multipliers themselves come out of
        // the global recovery below.)
        for r in &self.stack {
            if let Reduction::ForcingRow {
                row,
                is_equality,
                at_max,
                cols,
            } = r
            {
                let mut mult = if *at_max {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                for &(col, coef, _, _) in cols {
                    let t = -grad[col] / coef;
                    mult = if *at_max { mult.min(t) } else { mult.max(t) };
                }
                if !*is_equality {
                    mult = mult.max(0.0); // inequality multiplier ≥ 0
                }
                if !mult.is_finite() {
                    mult = 0.0;
                }
                if *is_equality {
                    y[*row] = mult;
                } else {
                    z[*row] = mult;
                }
            }
        }

        // Re-attribute active tightened-bound multipliers to their source
        // rows. A tightened bound that is active in the reduced solve while
        // the *original* bound is slack is not a real bound — its
        // multiplier belongs to the row that implied it. Because tightening
        // sources are column-disjoint, these moves are independent.
        let mut col_reduced = vec![usize::MAX; n];
        for (newc, &oldc) in self.kept(0).iter().enumerate() {
            col_reduced[oldc] = newc;
        }
        for t in &self.tightened {
            let (col, row, coef) = (t.col(), t.row(), t.coef);
            let newc = col_reduced[col];
            if newc == usize::MAX {
                continue;
            }
            let delta = if t.is_upper() {
                let m = red.z_ub.get(newc).copied().unwrap_or(0.0);
                if m > 0.0 && (self.ray || x[col] < orig.ub_of(col) - BOUND_FEAS_TOL) {
                    m / coef
                } else {
                    0.0
                }
            } else {
                let m = red.z_lb.get(newc).copied().unwrap_or(0.0);
                if m > 0.0 && (self.ray || x[col] > orig.lb_of(col) + BOUND_FEAS_TOL) {
                    -m / coef
                } else {
                    0.0
                }
            };
            if t.is_equality() {
                y[row] += delta;
            } else {
                z[row] += delta;
            }
        }

        // Global bound-multiplier recovery. With every row multiplier now in
        // place, recompute the full reduced cost and read off each
        // variable's bound multipliers by complementarity against its
        // *original* box: at the lower bound `z_lb = max(0, grad)`, at the
        // upper `z_ub = max(0, −grad)`, interior ⇒ both 0. This single rule
        // subsumes the per-reduction bound recovery (fixed, free-fixed,
        // forcing, dominated — each lands at a real bound or interior with
        // the right reduced cost) and correctly zeroes a tightened
        // variable's bound dual (it sits interior to its real box, the force
        // having moved to the source row above).
        let mut grad = vec![0.0; n];
        grad[..n].copy_from_slice(&orig.c[..n]);
        orig.p_mul(&x, &mut grad);
        orig.at_mul(&y, &mut grad);
        orig.gt_mul(&z, &mut grad);
        let mut z_lb = vec![0.0; n];
        let mut z_ub = vec![0.0; n];
        for i in 0..n {
            let lb = orig.lb_of(i);
            let ub = orig.ub_of(i);
            let at_lb = lb > -BOUND_INF && (self.ray || at_bound(x[i], lb));
            let at_ub = ub < BOUND_INF && (self.ray || at_bound(x[i], ub));
            if at_lb && grad[i] > 0.0 {
                z_lb[i] = grad[i];
            } else if at_ub && grad[i] < 0.0 {
                z_ub[i] = -grad[i];
            }
        }

        // Objective in the original problem.
        let mut px = vec![0.0; n];
        orig.p_mul(&x, &mut px);
        let mut obj = 0.0;
        for i in 0..n {
            obj += 0.5 * x[i] * px[i] + orig.c[i] * x[i];
        }

        QpSolution {
            status: red.status,
            x,
            y,
            z,
            z_lb,
            z_ub,
            obj,
            iters: red.iters,
            iterates: red.iterates.clone(),
        }
    }
}

/// Put `x` back inside `[lo, hi]`, tolerating a box the arithmetic crossed.
///
/// A tightening can overshoot by an ulp and leave `lo > hi` — netlib `model3`
/// and `model7` reach `lo = 1.0`, `hi = 0.9999999999999999`, `nesm` a crossed
/// pair at `-3.1754` — without tripping the infeasibility test, which has a
/// tolerance. [`f64::clamp`] *panics* on `min > max`, and on a crossed box
/// there is no side for this repair to prefer anyway, so leave the value
/// alone and let the excursion be reported as the bound violation it is.
fn clamp_into_box(x: f64, lo: f64, hi: f64) -> f64 {
    if lo <= hi { x.clamp(lo, hi) } else { x }
}

/// Attribute any leftover reduced cost to the bound that can carry it.
///
/// Postsolve *re-derives* each variable's bound multipliers rather than
/// carrying the reduced solve's through, because most of the columns it
/// restores were eliminated and have no multiplier of their own. The rule it
/// uses is a hard classification — [`at_bound`] says active, so `z = grad`;
/// otherwise `z = 0` — and that has a cliff exactly where an interior-point
/// solve likes to stop.
///
/// gh #745: on the netlib LP `problem` a variable sat `1.55e-6` off a zero
/// lower bound carrying `z_lb = 1.25e-3`. Their product, `1.9e-9`, *is* the
/// barrier's complementarity, so the pair is a perfectly good certificate —
/// but `1.55e-6` is outside the `1e-6` window, so the multiplier was dropped
/// and the entire reduced cost `1.25e-3` was reported as dual infeasibility,
/// on a solve that still exited `Solve_Succeeded`. Widening the window only
/// moves the cliff, and the same model has a second variable `1.2e-13` off a
/// bound whose multiplier is `1e7`, so no fixed window serves both.
///
/// So attribute continuously instead. A leftover `r` on a variable sitting a
/// distance `d ≥ 0` from the bound that could carry it can be split: adding
/// `θ·|r|` to that bound's multiplier leaves `(1−θ)·|r|` of dual
/// infeasibility and `θ·|r|·d` of complementarity. Those are the two halves
/// of the same KKT error, so take the `θ` that equalizes them —
/// `θ = 1/(1+d)`, leaving `|r|·d/(1+d)` of each. That is never worse than
/// either endpoint (`θ = 0` leaves `|r|`, `θ = 1` leaves `|r|·d`) and
/// strictly better than both for any `0 < d < ∞`, it reproduces the old
/// full attribution as `d → 0`, and it decays to zero attribution as
/// `d → ∞` — so a genuinely dual-infeasible point stays flagged rather than
/// being papered over with a multiplier no bound could justify.
///
/// Only the *bound* duals move; `y`, `z` and `x` are untouched, so primal
/// feasibility and the row complementarities are exactly as postsolve left
/// them.
fn polish_bound_multipliers(orig: &QpProblem, sol: &mut QpSolution) {
    let n = orig.n;
    if sol.x.len() < n || sol.z_lb.len() < n || sol.z_ub.len() < n {
        return;
    }
    let mut grad = orig.c.clone();
    grad.resize(n, 0.0);
    orig.p_mul(&sol.x, &mut grad);
    orig.at_mul(&sol.y, &mut grad);
    orig.gt_mul(&sol.z, &mut grad);
    for i in 0..n {
        // Stationarity residual with the multipliers postsolve produced.
        let leftover = grad[i] - sol.z_lb[i] + sol.z_ub[i];
        if leftover == 0.0 || !leftover.is_finite() {
            continue;
        }
        // Only the sign-compatible side can carry it, and only if declared.
        let to_lower = leftover > 0.0;
        let bound = if to_lower {
            orig.lb_of(i)
        } else {
            orig.ub_of(i)
        };
        if (to_lower && bound <= -BOUND_INF) || (!to_lower && bound >= BOUND_INF) {
            continue;
        }
        // Clamp: a variable a hair *outside* its box is a primal-feasibility
        // question, reported separately; for this purpose it is at the bound.
        let dist = if to_lower {
            (sol.x[i] - bound).max(0.0)
        } else {
            (bound - sol.x[i]).max(0.0)
        };
        let share = leftover.abs() / (1.0 + dist);
        if to_lower {
            sol.z_lb[i] += share;
        } else {
            sol.z_ub[i] += share;
        }
    }
}

/// `prob` without its objective: the same rows and the same box. It is
/// infeasible exactly when `prob` is, its Farkas rays are `prob`'s, and with
/// `c = 0`, `P = 0` it can never be unbounded.
pub fn objective_free_twin(prob: &QpProblem) -> QpProblem {
    QpProblem {
        p_lower: Vec::new(),
        c: vec![0.0; prob.n],
        ..prob.clone()
    }
}

/// What [`confirm_unbounded`] found.
#[derive(Debug, Clone)]
pub struct UnboundedCheck {
    /// The answer to report, in the original space. `DualInfeasible` when the
    /// unboundedness stands, `PrimalInfeasible` when no point is feasible, or
    /// `TimeLimit` when the budget ran out before that was settled. The point
    /// is zero, as for every presolve verdict; an infeasible answer the engine
    /// proved carries its Farkas ray in `(y, z, z_lb, z_ub)`. `iters` counts
    /// the feasibility solve, if one ran.
    pub sol: QpSolution,
    /// Why the problem is infeasible; `None` unless `sol` says it is.
    pub infeasible: Option<String>,
}

/// Settle [`PresolveOutcome::Unbounded`]: is `prob` feasible? (gh#1410)
///
/// A free improving column proves unboundedness only over a nonempty feasible
/// set. On `min −w  s.t.  x + y ≥ 2, x + y ≤ 1` the column `w` improves
/// forever and there is no point to improve from; the answer is infeasible,
/// as the engines report it without presolve.
///
/// The question is asked of the [`objective_free_twin`]. `presolve` reduces it
/// and `solve(problem, ps)` runs the caller's engine: on the reduction, with
/// `ps = Some(_)`, only if presolve left rows to decide. A problem with no
/// rows over a nonempty box is feasible and costs no solve.
///
/// The reduction's word for *feasible* is checked, not taken: the postsolved
/// point must satisfy the rows and box of `prob`. When it does not, `solve`
/// runs on the unreduced twin, with `ps = None`. Presolve can discard an
/// infeasibility trigger its confirming pass does not reproduce
/// ([`Presolve::discarded_infeasibility`]) and reduce an infeasible problem to
/// an empty one.
///
/// Anything but a proof of infeasibility leaves the verdict unbounded, except
/// a time limit, which is reported as one.
pub fn confirm_unbounded<P, S>(prob: &QpProblem, presolve: P, mut solve: S) -> UnboundedCheck
where
    P: FnOnce(&QpProblem) -> PresolveOutcome,
    S: FnMut(&QpProblem, Option<&Presolve>) -> QpSolution,
{
    let empty = |p: &QpProblem, status| {
        crate::active_set::empty_solution(p.n, p.m_eq(), p.m_ineq(), status)
    };
    let feasible_so_unbounded = |iters| UnboundedCheck {
        sol: QpSolution {
            iters,
            ..empty(prob, QpStatus::DualInfeasible)
        },
        infeasible: None,
    };
    // A presolve verdict has no HSDE run behind it; `solve` may record one.
    crate::hsde_scalars::clear();
    let twin = objective_free_twin(prob);
    let ps = match presolve(&twin) {
        PresolveOutcome::Infeasible(trigger) => {
            return UnboundedCheck {
                sol: empty(prob, QpStatus::PrimalInfeasible),
                infeasible: Some(trigger.to_string()),
            };
        }
        // Not reachable with `c = 0`; nothing was learned about feasibility.
        PresolveOutcome::Unbounded => return feasible_so_unbounded(0),
        PresolveOutcome::Reduced(ps) => ps,
    };
    let r = &ps.reduced;
    let no_rows = r.m_eq() == 0 && r.m_ineq() == 0;
    let red = if no_rows && (0..r.n).all(|j| r.lb_of(j) <= r.ub_of(j)) {
        QpSolution {
            x: (0..r.n)
                .map(|j| 0.0_f64.max(r.lb_of(j)).min(r.ub_of(j)))
                .collect(),
            ..empty(r, QpStatus::Optimal)
        }
    } else {
        solve(r, Some(&ps))
    };
    let mut iters = red.iters;
    let mut last = red.status;
    let mut ray = None;
    if last == QpStatus::PrimalInfeasible {
        let (y, z) = ps.postsolve_farkas(&red);
        ray = Some((y, z, red.iterates));
    } else if last != QpStatus::TimeLimit && !satisfies_rows_and_box(&twin, &ps.postsolve(&red).x) {
        let full = solve(&twin, None);
        iters += full.iters;
        last = full.status;
        if last == QpStatus::PrimalInfeasible {
            ray = Some((full.y, full.z, full.iterates));
        }
    }
    if let Some((y, z, iterates)) = ray {
        let (z_lb, z_ub) = crate::certificate::farkas_bound_multipliers(prob, &y, &z);
        return UnboundedCheck {
            sol: QpSolution {
                y,
                z,
                z_lb,
                z_ub,
                iters,
                iterates,
                ..empty(prob, QpStatus::PrimalInfeasible)
            },
            infeasible: Some("the rows and bounds admit no point, whatever the objective".into()),
        };
    }
    // The feasibility solve's `tau`/`kappa` say nothing about unboundedness.
    crate::hsde_scalars::clear();
    if last == QpStatus::TimeLimit {
        return UnboundedCheck {
            sol: QpSolution {
                iters,
                ..empty(prob, QpStatus::TimeLimit)
            },
            infeasible: None,
        };
    }
    feasible_so_unbounded(iters)
}

/// Whether `x` satisfies the orthant rows and box of `prob` to
/// `1e-6 · (1 + |rhs| + Σ|aᵢⱼxⱼ|)` per row. Rows of a non-orthant cone are read
/// as orthant rows, so a cone-feasible point can be refused; the cost is the
/// unreduced solve in [`confirm_unbounded`], not a verdict.
fn satisfies_rows_and_box(prob: &QpProblem, x: &[f64]) -> bool {
    const TOL: f64 = 1e-6;
    let activity = |entries: &[Triplet], m: usize| {
        let mut sums = vec![(0.0_f64, 0.0_f64); m];
        for t in entries {
            let v = t.val * x[t.col];
            sums[t.row].0 += v;
            sums[t.row].1 += v.abs();
        }
        sums
    };
    x.iter().enumerate().all(|(j, &v)| {
        let tol = TOL * (1.0 + v.abs());
        v >= prob.lb_of(j) - tol && v <= prob.ub_of(j) + tol
    }) && activity(&prob.a, prob.m_eq())
        .iter()
        .zip(&prob.b)
        .all(|(&(s, mag), &b)| (s - b).abs() <= TOL * (1.0 + b.abs() + mag))
        && activity(&prob.g, prob.m_ineq())
            .iter()
            .zip(&prob.h)
            .all(|(&(s, mag), &h)| s - h <= TOL * (1.0 + h.abs() + mag))
}

/// Convenience: presolve, solve the reduced problem with `solve`, and
/// postsolve — returning a solution in the *original* problem space. On a
/// presolve-detected infeasibility, returns the matching status without
/// invoking the solver. On a presolve-detected unboundedness `solve` runs at
/// most once, on the feasibility question ([`confirm_unbounded`]).
///
/// The closure's options are not visible here, so an LP is never folded: the
/// closure may return a vertex (crossover, or an active-set engine), and the
/// fold's lift would average it away (gh#1395). [`crate::solve_presolved`]
/// takes the options, and folds when they do not ask for crossover.
pub fn solve_with_presolve<S>(prob: &QpProblem, mut solve: S) -> QpSolution
where
    S: FnMut(&QpProblem) -> QpSolution,
{
    let trivial = |status| QpSolution {
        status,
        x: vec![0.0; prob.n],
        y: vec![0.0; prob.m_eq()],
        z: vec![0.0; prob.m_ineq()],
        z_lb: vec![0.0; prob.n],
        z_ub: vec![0.0; prob.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    };
    match presolve_rederiving(prob, None, ImpliedBounds::Drop, false) {
        PresolveOutcome::Infeasible(_) => trivial(QpStatus::PrimalInfeasible),
        PresolveOutcome::Unbounded => confirm_unbounded(prob, presolve, |p, _| solve(p)).sol,
        PresolveOutcome::Reduced(ps) => {
            let red = solve(&ps.reduced);
            ps.postsolve(&red)
        }
    }
}

#[cfg(test)]
mod issue745_polish_tests {
    //! gh #745 — postsolve must not manufacture a KKT residual.
    //!
    //! End-to-end coverage of the netlib model that filed the issue lives in
    //! `pounce-cli`'s `issue_745_postsolve_dual_residual`. What is pinned
    //! here is the arithmetic of the two repairs, at the numbers the model
    //! actually produced, because both are one-line rules that read as
    //! arbitrary without them.

    use super::*;

    /// A one-variable problem with the box `[lb, ub]` and linear cost `c`.
    fn boxed(c: f64, lb: f64, ub: f64) -> QpProblem {
        QpProblem {
            n: 1,
            p_lower: vec![],
            c: vec![c],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    fn sol(x: f64) -> QpSolution {
        QpSolution {
            status: QpStatus::Optimal,
            x: vec![x],
            y: vec![],
            z: vec![],
            z_lb: vec![0.0],
            z_ub: vec![0.0],
            obj: 0.0,
            iters: 0,
            iterates: vec![],
        }
    }

    /// The residual left on the bound after attribution: `|r|·d/(1+d)` of
    /// dual infeasibility, and the same again of complementarity.
    fn residuals(p: &QpProblem, s: &QpSolution) -> (f64, f64) {
        let g = p.c[0] - s.z_lb[0] + s.z_ub[0];
        let comp = s.z_lb[0] * (s.x[0] - p.lb[0]).abs() + s.z_ub[0] * (p.ub[0] - s.x[0]).abs();
        (g.abs(), comp)
    }

    /// gh#1246 finding 5: postsolve clamps into the box only the columns it
    /// computed. `x0` is fixed by `3·x0 = 0.3`, recovered as `0.3 / 3`, one
    /// ulp below its lower bound `0.1`, and clamped. `x1` is kept: the value
    /// the reduced solve returned, `-1e-15` against a zero lower bound, is the
    /// solver's own and passes through, as an unreduced solve's would.
    #[test]
    fn only_computed_columns_are_clamped() {
        let prob = QpProblem {
            n: 4,
            // A Hessian on x1..x3 keeps the column-removing rules off them.
            p_lower: (1..4).map(|j| Triplet::new(j, j, 1.0)).collect(),
            c: vec![0.0, 1.0, 2.0, 3.0],
            a: vec![
                Triplet::new(0, 0, 3.0),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 2, 1.0),
                Triplet::new(1, 3, 1.0),
            ],
            b: vec![0.3, 1.0],
            g: vec![],
            h: vec![],
            lb: vec![0.1, 0.0, 0.0, 0.0],
            ub: vec![BOUND_INF; 4],
        };
        assert!(
            0.3 / 3.0 < 0.1,
            "the recovered value must fall below the bound"
        );
        let ps = match presolve(&prob) {
            PresolveOutcome::Reduced(ps) => ps,
            _ => panic!("feasible and bounded"),
        };
        assert_eq!(ps.reduced.n, 3, "x0 eliminated, x1..x3 kept");
        let red = QpSolution {
            status: QpStatus::Optimal,
            x: vec![-1e-15, 0.5, 0.5],
            y: vec![0.0; ps.reduced.m_eq()],
            z: vec![0.0; ps.reduced.m_ineq()],
            z_lb: vec![0.0; 3],
            z_ub: vec![0.0; 3],
            obj: 0.0,
            iters: 0,
            iterates: vec![],
        };
        let sol = ps.postsolve(&red);
        assert_eq!(sol.x[0], 0.1, "a computed column is clamped into its box");
        assert_eq!(sol.x[1], -1e-15, "a kept column is the solver's, untouched");
    }

    /// The filed numbers: a variable `1.5531e-6` off a zero lower bound whose
    /// reduced cost is `1.2486e-3`. `at_bound`'s `1e-6` window calls that
    /// interior, drops the multiplier, and reports the whole reduced cost as
    /// dual infeasibility — which is what the issue saw.
    #[test]
    fn a_variable_just_outside_the_window_still_gets_its_multiplier() {
        let d = 1.5531e-6;
        let r = 1.2486e-3;
        let p = boxed(r, 0.0, BOUND_INF);
        let mut s = sol(d);
        // Precondition: this is exactly the case the hard rule mishandles.
        assert!(!at_bound(d, 0.0), "window widened; pick a farther point");
        let (dual_before, comp_before) = residuals(&p, &s);
        assert!((dual_before - r).abs() < 1e-12, "{dual_before}");

        polish_bound_multipliers(&p, &mut s);

        let (dual, comp) = residuals(&p, &s);
        let want = r * d / (1.0 + d);
        assert!(
            (dual - want).abs() <= 1e-12 * r,
            "dual {dual:.6e}, want {want:.6e}"
        );
        assert!(
            (comp - want).abs() <= 1e-12 * r,
            "comp {comp:.6e}, want {want:.6e}"
        );
        // The point of equalizing: both halves are ~`d`-times smaller than
        // the residual either endpoint would have left.
        assert!(dual < 1e-8, "dual {dual:.6e} (was {dual_before:.6e})");
        assert!(comp < 1e-8, "comp {comp:.6e} (was {comp_before:.6e})");
    }

    /// The other endpoint must stay honest: a reduced cost with no bound that
    /// can carry it is real dual infeasibility, and attribution must leave it
    /// alone rather than invent a multiplier.
    #[test]
    fn a_free_variable_keeps_its_dual_infeasibility() {
        let p = boxed(1.0, -BOUND_INF, BOUND_INF);
        let mut s = sol(0.0);
        polish_bound_multipliers(&p, &mut s);
        assert_eq!(s.z_lb[0], 0.0);
        assert_eq!(s.z_ub[0], 0.0);
        assert!((residuals(&p, &s).0 - 1.0).abs() < 1e-15);
    }

    /// A variable far from the only bound of the right sign is the same case
    /// in slow motion: attribution decays as `1/(1+d)`, so a genuinely
    /// dual-infeasible point is still flagged.
    #[test]
    fn attribution_decays_with_distance() {
        for d in [1.0e-3, 1.0, 1.0e3] {
            let p = boxed(1.0, 0.0, BOUND_INF);
            let mut s = sol(d);
            polish_bound_multipliers(&p, &mut s);
            let want = d / (1.0 + d);
            assert!(
                (residuals(&p, &s).0 - want).abs() <= 1e-12,
                "d={d}: {:?}",
                residuals(&p, &s)
            );
        }
    }

    /// Only the sign-compatible side can carry the leftover: a *negative*
    /// reduced cost needs an upper bound, and adding it to `z_lb` would make
    /// a multiplier negative.
    #[test]
    fn the_sign_picks_the_bound() {
        let p = boxed(-1.0, 0.0, 2.0);
        let mut s = sol(2.0);
        polish_bound_multipliers(&p, &mut s);
        assert_eq!(s.z_lb[0], 0.0, "wrong side");
        assert!((s.z_ub[0] - 1.0).abs() < 1e-15, "{}", s.z_ub[0]);
    }

    /// The primal repair, at the magnitudes that motivated it: `problem`'s
    /// column 0 sits `1.17e-11` below a relaxed lower bound of `-1e-8`, and
    /// the multiplier it is pinned to is `1e7`, so the excursion is worth
    /// `1.17e-4` of complementarity until it is put back.
    #[test]
    fn a_primal_a_few_ulps_outside_its_box_is_put_back() {
        let (lo, hi) = (-1e-8, BOUND_INF);
        let outside = lo - 1.1717677116394e-11;
        assert!(outside < lo);
        assert_eq!(clamp_into_box(outside, lo, hi), lo);
        // Interior values and values on the bound are untouched.
        assert_eq!(clamp_into_box(1.0, lo, hi), 1.0);
        assert_eq!(clamp_into_box(lo, lo, hi), lo);
    }

    /// Bound tightening can overshoot by an ulp and cross a box without
    /// tripping the (toleranced) infeasibility test — netlib `model3` and
    /// `model7` reach `lo = 1.0`, `hi = 0.9999999999999999`, `nesm` a crossed
    /// pair at `-3.1754`. `f64::clamp` panics outright on `min > max`, so all
    /// three aborted the process once the repair was added.
    #[test]
    fn a_box_crossed_by_an_ulp_leaves_the_value_alone() {
        let (lo, hi) = (1.0f64, 1.0f64 - f64::EPSILON / 2.0);
        assert!(lo > hi, "pick a genuinely crossed pair");
        assert_eq!(clamp_into_box(0.5, lo, hi), 0.5);
        assert_eq!(clamp_into_box(2.0, lo, hi), 2.0);
        // And `nesm`'s pair, which crosses in the negatives.
        assert_eq!(
            clamp_into_box(0.0, -3.175399491935991, -3.175399491936332),
            0.0
        );
    }
}

#[cfg(test)]
mod dedup_memo_tests {
    //! gh #527 — the duplicate-row memoization must not change a reduction.
    //!
    //! Skipping `dedup_rows` on a structure-stable round is sound only because
    //! a stack holding nothing but tightenings (which live apart from it, in
    //! `Presolve::tightened`) implies no column was fixed or
    //! substituted, so the rows this pass builds are byte-for-byte the rows
    //! the previous pass already deduped. That argument depends on every
    //! column-removing reduction pushing a stack entry, and on the two
    //! `*_dropped` flags covering the row removals that push none — an
    //! exhaustiveness claim over the whole catalog that a reduction added
    //! later can break from anywhere. Running both ways and comparing is what
    //! turns it from a reading into a check.

    use super::*;

    /// Everything about a reduced problem that a wrongly-skipped dedup could
    /// disturb: its shape, its coefficients, and its boxes.
    fn fingerprint(p: &QpProblem) -> String {
        let trips = |t: &[Triplet]| {
            let mut v: Vec<(usize, usize, u64)> =
                t.iter().map(|t| (t.row, t.col, t.val.to_bits())).collect();
            v.sort_unstable();
            format!("{v:?}")
        };
        let floats = |f: &[f64]| format!("{:?}", f.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        format!(
            "n={} m_eq={} m_ineq={} P={} c={} A={} b={} G={} h={} lb={} ub={}",
            p.n,
            p.m_eq(),
            p.m_ineq(),
            trips(&p.p_lower),
            floats(&p.c),
            trips(&p.a),
            floats(&p.b),
            trips(&p.g),
            floats(&p.h),
            floats(&p.lb),
            floats(&p.ub),
        )
    }

    fn reduce(prob: &QpProblem, memo: DedupMemo) -> Option<(String, PresolveStats)> {
        match presolve_fixpoint(prob, Catalog::Full, memo, None, ImpliedBounds::Drop, true) {
            PresolveOutcome::Reduced(ps) => Some((fingerprint(&ps.reduced), ps.stats())),
            _ => None,
        }
    }

    /// Compare the two builds on `prob`, naming `label` if they diverge.
    fn assert_same(label: &str, prob: &QpProblem) {
        let on = reduce(prob, DedupMemo::Enabled);
        let off = reduce(prob, DedupMemo::Disabled);
        match (on, off) {
            (Some((f_on, s_on)), Some((f_off, s_off))) => {
                assert_eq!(f_on, f_off, "{label}: reduced problems differ");
                // The stats too: a skipped merge that dropped a different row
                // could leave the same shape by coincidence.
                assert_eq!(
                    (s_on.fixed_vars, s_on.aggregated_vars, s_on.forcing_rows),
                    (s_off.fixed_vars, s_off.aggregated_vars, s_off.forcing_rows),
                    "{label}: reduction counts differ"
                );
            }
            (None, None) => {} // both proved infeasible / unbounded — agreed
            (a, b) => panic!(
                "{label}: outcomes differ ({:?})",
                (a.is_some(), b.is_some())
            ),
        }
    }

    /// A deterministic stand-in for a random generator, so a failure is
    /// reproducible from the seed alone.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
        fn coef(&mut self) -> f64 {
            // Small integers keep duplicate/parallel rows genuinely reachable
            // — the whole point is to give dedup something to find.
            [-2.0, -1.0, 1.0, 2.0, 3.0][self.below(5)]
        }
    }

    /// Random bounded LPs with **deliberately duplicated and scaled rows**, so
    /// the memoized pass has real merges to get wrong, and with boxes wide
    /// enough that bound propagation runs for several rounds and the skip
    /// actually engages.
    #[test]
    fn the_dedup_memoization_never_changes_the_reduction() {
        let mut rng = Lcg(0x527);
        for case in 0..200 {
            let n = 4 + rng.below(8);
            let m_eq = 1 + rng.below(4);
            let m_ineq = 2 + rng.below(5);
            let mut a = Vec::new();
            for r in 0..m_eq {
                for _ in 0..2 + rng.below(2) {
                    a.push(Triplet::new(r, rng.below(n), rng.coef()));
                }
            }
            let mut g = Vec::new();
            for r in 0..m_ineq {
                for _ in 0..2 + rng.below(2) {
                    g.push(Triplet::new(r, rng.below(n), rng.coef()));
                }
            }
            // Duplicate one inequality row, and add a positive multiple of
            // another — the two shapes `dedup_rows` merges.
            let dup_src = rng.below(m_ineq);
            let scale = [1.0, 2.0, 0.5][rng.below(3)];
            let extra: Vec<Triplet> = g
                .iter()
                .filter(|t| t.row == dup_src)
                .map(|t| Triplet::new(m_ineq, t.col, t.val * scale))
                .collect();
            g.extend(extra);
            let mut h: Vec<f64> = (0..m_ineq).map(|_| 1.0 + rng.below(20) as f64).collect();
            h.push(h[dup_src] * scale);

            let prob = QpProblem {
                n,
                p_lower: vec![],
                c: (0..n).map(|_| rng.coef()).collect(),
                a,
                b: (0..m_eq).map(|_| rng.below(5) as f64).collect(),
                g,
                h,
                lb: vec![0.0; n],
                ub: vec![1e5; n],
            };
            assert_same(&format!("case {case}"), &prob);
        }
    }

    /// The case that gives this test its teeth: a fixing whose **substitution
    /// creates a duplicate pair that did not exist before**, on a round after
    /// the first.
    ///
    /// `x₃ = 1` fixes in round 1, which turns `x₂ − x₃ = −1` into a singleton
    /// that fixes `x₂ = 0` in round 2. Substituting `x₂` out collapses
    /// `x₀ + x₁ + x₂ ≤ 10` onto `x₀ + x₁ ≤ 5`, and only then are the two rows
    /// parallel — dedup must run on that round and drop the looser one.
    ///
    /// This is the failure the gate's stack check is written to prevent. Worth
    /// recording what trying to *provoke* it showed, because it changes where
    /// the safety actually comes from: weakening the gate all the way to
    /// `rows_unchanged = structure_stable` does **not** make this diverge. The
    /// round trace says why — the aggregation collapses the `x₃ → x₂` chain in
    /// round 1, so the substitution and the merge both land in round 2, whose
    /// predecessor was a *structural* round and which therefore never had
    /// `structure_stable` set in the first place.
    ///
    /// That appears to be general: a column removal is always preceded by a
    /// round that changed the shape, so the `bounds_only` dimension check is
    /// what carries the argument and the stack/`*_dropped` conjuncts are belt
    /// and braces. They are kept — being conservative here costs one boolean —
    /// but this test is a *guard against future divergence*, not a
    /// demonstration of a caught bug, and no weakening tried so far makes it
    /// fail. See the PR thread on #530.
    #[test]
    fn a_substitution_that_creates_a_duplicate_still_gets_deduped() {
        let prob = QpProblem {
            n: 5,
            p_lower: vec![],
            // x₀/x₁ carry a negative cost so they are not dominated columns
            // (which would fix them at their lower bound and erase the rows).
            c: vec![-1.0, -1.0, 0.0, 0.0, 1.0],
            a: vec![
                Triplet::new(0, 3, 1.0),
                Triplet::new(1, 2, 1.0),
                Triplet::new(1, 3, -1.0),
            ],
            b: vec![1.0, -1.0],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, 1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, 1.0),
                Triplet::new(2, 4, -1.0),
            ],
            h: vec![10.0, 5.0, -10.0],
            lb: vec![0.0, 0.0, 0.0, 0.0, f64::NEG_INFINITY],
            ub: vec![100.0, 100.0, 100.0, 100.0, f64::INFINITY],
        };
        assert_same("substitution-created duplicate", &prob);

        // And the merge really happens, or the comparison above is vacuous:
        // the looser of the two parallel rows must be gone.
        let PresolveOutcome::Reduced(ps) = presolve_fixpoint(
            &prob,
            Catalog::Full,
            DedupMemo::Enabled,
            None,
            ImpliedBounds::Drop,
            true,
        ) else {
            panic!("feasible bounded problem");
        };
        let kept: Vec<f64> = ps.reduced.h.clone();
        assert!(
            !kept.contains(&10.0),
            "the looser parallel row survived — dedup did not run on the \
             substitution round; reduced h = {kept:?}"
        );
    }

    /// The shape the skip is actually built for: many consecutive rounds whose
    /// only change is a narrowed box, with duplicate rows present throughout.
    /// If the memoization is going to drop a merge, it is here.
    #[test]
    fn a_long_bounds_only_cascade_reduces_identically_either_way() {
        // x₀ − 0.999·x₁ ≤ 1 and its mirror: one refinement per round for as
        // many rounds as the budget allows. Rows 2 and 3 duplicate row 0
        // exactly and at a positive multiple.
        let prob = QpProblem {
            n: 3,
            p_lower: vec![],
            c: vec![0.0, 0.0, 1.0],
            a: vec![],
            b: vec![],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, -0.999),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 0, -0.999),
                Triplet::new(2, 0, 1.0),
                Triplet::new(2, 1, -0.999),
                Triplet::new(3, 0, 2.0),
                Triplet::new(3, 1, -1.998),
                Triplet::new(4, 2, -1.0),
            ],
            h: vec![1.0, 1.0, 1.0, 2.0, -10.0],
            lb: vec![0.0, 0.0, f64::NEG_INFINITY],
            ub: vec![1e6, 1e6, f64::INFINITY],
        };
        assert_same("contracting pair with duplicate rows", &prob);

        // And the skip must really be engaging, or the test proves nothing.
        let PresolveOutcome::Reduced(ps) = presolve_fixpoint(
            &prob,
            Catalog::Full,
            DedupMemo::Enabled,
            None,
            ImpliedBounds::Drop,
            true,
        ) else {
            panic!("feasible bounded problem");
        };
        assert!(
            ps.stats().rounds > 4,
            "expected several bounds-only rounds for the skip to apply to, \
             got {} layers",
            ps.stats().rounds
        );
    }
}

#[cfg(test)]
mod chain_memory_tests {
    //! gh#1246: a fixpoint chain retains what its rounds changed, not a copy
    //! of the problem per round, and stops at its memory budget.
    use super::*;
    use crate::qp::QpStatus;

    /// `blocks` independent chains `x₀ ≥ x₁ ≥ … ≥ x₃₉` with `x₀ ≤ 1`. Bound
    /// propagation moves one link per round, so the fixpoint runs to its layer
    /// cap, and each round changes a handful of bounds out of the whole box.
    fn cascade(blocks: usize) -> QpProblem {
        let chain = 40;
        let n = blocks * chain;
        let (mut g, mut h) = (Vec::new(), Vec::new());
        for b in 0..blocks {
            for i in 0..chain - 1 {
                let r = h.len();
                g.push(Triplet::new(r, b * chain + i + 1, 1.0));
                g.push(Triplet::new(r, b * chain + i, -1.0));
                h.push(0.0);
            }
        }
        let mut ub = vec![f64::INFINITY; n];
        for b in 0..blocks {
            ub[b * chain] = 1.0;
        }
        QpProblem {
            n,
            p_lower: (0..n).map(|j| Triplet::new(j, j, 1.0)).collect(),
            c: (0..n).map(|j| -1.0 - (j % 3) as f64).collect(),
            a: vec![],
            b: vec![],
            g,
            h,
            lb: vec![0.0; n],
            ub,
        }
    }

    fn fixpoint(prob: &QpProblem, budget: usize) -> Presolve {
        match presolve_fixpoint_within(
            prob,
            Catalog::Full,
            DedupMemo::Enabled,
            None,
            ImpliedBounds::Drop,
            true,
            budget,
        ) {
            PresolveOutcome::Reduced(ps) => ps,
            _ => panic!("the cascade is feasible and bounded"),
        }
    }

    /// The retained records stay within a small multiple of one copy of the
    /// problem, whatever the layer count. Before gh#1246 every layer held a
    /// full copy, so the ratio was the layer count.
    #[test]
    fn a_long_chain_retains_its_changes_not_its_copies() {
        let prob = cascade(200);
        let ps = fixpoint(&prob, usize::MAX);
        assert!(
            ps.chain.len() >= 20,
            "the cascade must run long: {}",
            ps.chain.len()
        );
        let retained: usize = ps
            .chain
            .iter()
            .map(|l| {
                l.undo.as_ref().map_or(0, |u| u.bytes())
                    + l.stack.len() * std::mem::size_of::<Reduction>()
                    + l.tightened.len() * std::mem::size_of::<Tightening>()
                    + (l.kept_cols.len() + l.kept_eq.len() + l.kept_ineq.len()) * 8
            })
            .sum();
        let one_copy = problem_bytes(&prob);
        // Measured: 33 layers retain 1.27 copies' worth here (each round
        // tightens 200 bounds of 8 000, plus the implied-bound layer's 8 000
        // dropped sides). The old design retained 33 copies.
        assert!(
            retained < 2 * one_copy,
            "{} layers retain {retained} B against {one_copy} B for one copy",
            ps.chain.len()
        );
        // And the chain still postsolves: the backward walk is exercised.
        let o = crate::QpOptions::default();
        let backend = || -> Box<dyn pounce_linsol::SparseSymLinearSolverInterface> {
            Box::new(pounce_feral::FeralSolverInterface::new())
        };
        let plain = crate::solve_qp_ipm(&prob, &o, backend);
        let red = crate::solve_qp_ipm(&ps.reduced, &o, backend);
        let sol = ps.postsolve(&red);
        assert_eq!(plain.status, QpStatus::Optimal);
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!((plain.obj - sol.obj).abs() <= 1e-6 * (1.0 + plain.obj.abs()));
    }

    /// A coefficient-rewriting layer retains the rows it rewrote, not a copy
    /// of the matrices. `pairs` doubleton equalities `x_{2k} = x_{2k+1}` are
    /// aggregated away, rewriting only the few inequality rows that hold an
    /// eliminated column; the many other rows are left alone.
    fn mostly_untouched(rows: usize, pairs: usize) -> QpProblem {
        let n = 3 * rows;
        let (mut a, mut b, mut g, mut h) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for k in 0..pairs {
            a.push(Triplet::new(k, 2 * k, 1.0));
            a.push(Triplet::new(k, 2 * k + 1, -1.0));
            b.push(0.0);
        }
        for r in 0..rows {
            for j in 0..3 {
                g.push(Triplet::new(r, 3 * r + j, 1.0 + j as f64));
            }
            h.push(4.0);
        }
        QpProblem {
            n,
            p_lower: (0..n).map(|j| Triplet::new(j, j, 1.0)).collect(),
            c: (0..n).map(|j| -1.0 - (j % 5) as f64).collect(),
            a,
            b,
            g,
            h,
            lb: vec![0.0; n],
            // No row implies a tighter box (the best is 4/3), so bound
            // tightening does not fire and the budget meets the aggregation.
            ub: vec![1.0; n],
        }
    }

    /// Under a budget with no room for a second copy of the problem, a chain
    /// with an aggregation layer still reaches its fixpoint. Before gh#1246's
    /// patches the aggregation started a new base, a full copy, and this
    /// stopped at `MemoryCap`.
    #[test]
    fn a_rewriting_layer_retains_its_rows_not_a_copy() {
        let prob = mostly_untouched(3000, 20);
        let budget = problem_bytes(&prob) + problem_bytes(&prob) / 4;
        let ps = fixpoint(&prob, budget);
        let st = ps.stats();
        assert!(st.aggregated_vars > 0, "the aggregation must fire: {st:?}");
        assert_ne!(st.exit, FixpointExit::MemoryCap, "{st:?}");
        let o = crate::QpOptions::default();
        let backend = || -> Box<dyn pounce_linsol::SparseSymLinearSolverInterface> {
            Box::new(pounce_feral::FeralSolverInterface::new())
        };
        let plain = crate::solve_qp_ipm(&prob, &o, backend);
        let sol = ps.postsolve(&crate::solve_qp_ipm(&ps.reduced, &o, backend));
        assert_eq!(plain.status, QpStatus::Optimal);
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!((plain.obj - sol.obj).abs() <= 1e-6 * (1.0 + plain.obj.abs()));
    }

    /// The per-entry records a long chain retains stay compact: a tightening
    /// is 16 bytes, not the 40 of a `Reduction`, and the packed row and flags
    /// round-trip.
    #[test]
    fn tightening_records_are_compact_and_round_trip() {
        assert_eq!(std::mem::size_of::<Tightening>(), 16);
        for (row, eq, up) in [
            (0, false, false),
            (7, true, false),
            ((1 << 30) - 1, true, true),
        ] {
            let t = Tightening::new(3, row, eq, -2.5, up);
            assert_eq!(
                (t.col(), t.row(), t.is_equality(), t.is_upper()),
                (3, row, eq, up)
            );
            assert_eq!(t.coef, -2.5);
        }
    }

    /// Past its budget the loop stops with `MemoryCap`, and what it hands back
    /// is a sound, less reduced problem that still postsolves to the answer.
    #[test]
    fn the_budget_stops_the_chain_and_the_reduction_still_holds() {
        let prob = cascade(50);
        let full = fixpoint(&prob, usize::MAX);
        // Room for the base copy and a few rounds, not for 32.
        let tight = problem_bytes(&prob) + 2_000;
        let capped = fixpoint(&prob, tight);
        assert_eq!(capped.stats().exit, FixpointExit::MemoryCap);
        assert!(capped.chain.len() < full.chain.len());
        let o = crate::QpOptions::default();
        let backend = || -> Box<dyn pounce_linsol::SparseSymLinearSolverInterface> {
            Box::new(pounce_feral::FeralSolverInterface::new())
        };
        let plain = crate::solve_qp_ipm(&prob, &o, backend);
        let sol = capped.postsolve(&crate::solve_qp_ipm(&capped.reduced, &o, backend));
        assert_eq!(sol.status, QpStatus::Optimal);
        assert!((plain.obj - sol.obj).abs() <= 1e-6 * (1.0 + plain.obj.abs()));
    }
}

#[cfg(test)]
mod flat_rows_tests {
    //! gh#1246: the flat row storage that replaced a `Vec` per row must hand
    //! every pass exactly what the per-row form did, to the bit — the
    //! reduction, and so the solver's trajectory, is not meant to move.
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Triplets in a scrambled order, with duplicate entries, exact zeros
    /// and pairs that cancel to zero, over rows of varying length (some
    /// empty).
    fn triplets(seed: u64, m: usize, n: usize) -> Vec<Triplet> {
        let mut s = seed;
        let mut out = Vec::new();
        for _ in 0..m * 4 {
            let r = (lcg(&mut s) % m as u64) as usize;
            let c = (lcg(&mut s) % n as u64) as usize;
            let v = match lcg(&mut s) % 6 {
                0 => 0.0,
                1 => 0.1,
                2 => -0.1,
                _ => (lcg(&mut s) % 1000) as f64 / 7.0 - 70.0,
            };
            out.push(Triplet::new(r, c, v));
        }
        out
    }

    #[test]
    fn row_lists_match_group_by_row() {
        for seed in 0..20 {
            let (m, n) = (1 + seed as usize % 13, 9);
            let t = triplets(seed, m, n);
            let flat = RowLists::of(&t, m);
            let nested = group_by_row(&t, m);
            for r in 0..m {
                assert_eq!(&flat[r], nested[r].as_slice(), "seed {seed} row {r}");
            }
        }
    }

    #[test]
    fn merge_sort_slice_matches_merge_sort_coeffs() {
        for seed in 0..200 {
            let mut s = seed;
            let len = (lcg(&mut s) % 12) as usize;
            let row: Vec<(usize, f64)> = (0..len)
                .map(|_| {
                    let c = (lcg(&mut s) % 5) as usize;
                    let v = match lcg(&mut s) % 4 {
                        0 => 0.1,
                        1 => -0.1,
                        _ => (lcg(&mut s) % 100) as f64 / 3.0 - 16.0,
                    };
                    (c, v)
                })
                .collect();
            let mut want = row.clone();
            merge_sort_coeffs(&mut want);
            let mut got = row.clone();
            let k = merge_sort_slice(&mut got);
            assert_eq!(k, want.len(), "seed {seed}");
            for (g, w) in got[..k].iter().zip(&want) {
                assert_eq!(g.0, w.0, "seed {seed}");
                assert_eq!(g.1.to_bits(), w.1.to_bits(), "seed {seed}");
            }
        }
    }

    /// `build_rows` against the per-row construction it replaced: each row's
    /// entries pushed in triplet order, fixed columns folded into the
    /// right-hand side, then sorted and merged.
    #[test]
    fn build_rows_matches_per_row_construction() {
        for seed in 0..40 {
            let (m, n) = (2 + seed as usize % 9, 8);
            let t = triplets(seed, m, n);
            let mut s = seed + 1000;
            let dropped: Vec<bool> = (0..m).map(|_| lcg(&mut s) % 5 == 0).collect();
            let rhs: Vec<f64> = (0..m).map(|_| (lcg(&mut s) % 50) as f64).collect();
            let fixed: Vec<Option<f64>> = (0..n)
                .map(|_| (lcg(&mut s) % 4 == 0).then(|| (lcg(&mut s) % 7) as f64 - 3.0))
                .collect();
            let mut col_new = vec![usize::MAX; n];
            let mut k = 0;
            for c in 0..n {
                if fixed[c].is_none() {
                    col_new[c] = k;
                    k += 1;
                }
            }
            for is_eq in [false, true] {
                let mut want: Vec<(usize, f64, f64, Vec<(usize, f64)>)> = Vec::new();
                let mut acc: Vec<(f64, f64, Vec<(usize, f64)>)> =
                    (0..m).map(|r| (rhs[r], rhs[r].abs(), Vec::new())).collect();
                for tr in &t {
                    if dropped[tr.row] || tr.val == ZERO_TOL {
                        continue;
                    }
                    let a = &mut acc[tr.row];
                    if let Some(v) = fixed[tr.col] {
                        let term = tr.val * v;
                        a.0 -= term;
                        a.1 = a.1.max(term.abs());
                    } else {
                        a.2.push((col_new[tr.col], tr.val));
                    }
                }
                let mut infeasible = false;
                for (r, (rh, sc, mut co)) in acc.into_iter().enumerate() {
                    if dropped[r] {
                        continue;
                    }
                    merge_sort_coeffs(&mut co);
                    if co.is_empty() {
                        let tol = EMPTY_ROW_TOL * (1.0 + sc);
                        if (is_eq && rh.abs() > tol) || (!is_eq && rh < -tol) {
                            infeasible = true;
                            break;
                        }
                        continue;
                    }
                    want.push((r, rh, sc, co));
                }
                let got = build_rows(&t, m, &dropped, &rhs, &fixed, &col_new, is_eq, &[]);
                match got {
                    Err(_) => assert!(infeasible, "seed {seed}: spurious infeasibility"),
                    Ok(set) => {
                        assert!(!infeasible, "seed {seed}: missed infeasibility");
                        assert_eq!(set.rows.len(), want.len(), "seed {seed}");
                        for (row, (r, rh, sc, co)) in set.rows.iter().zip(&want) {
                            assert_eq!(row.orig, *r);
                            assert_eq!(row.rhs.to_bits(), rh.to_bits());
                            assert_eq!(row.scale.to_bits(), sc.to_bits());
                            let g = set.coeffs(row);
                            assert_eq!(g.len(), co.len());
                            for (x, y) in g.iter().zip(co) {
                                assert_eq!(x.0, y.0);
                                assert_eq!(x.1.to_bits(), y.1.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod aggregation_skip_tests {
    //! gh#1246: the fixpoint skips the doubleton-aggregation planner on a round
    //! that only narrowed boxes, after an attempt that found nothing. The
    //! argument is that such a round leaves the equality rows the planner
    //! reads alone and can change its answer only by collapsing a box (which
    //! it then pins); `collapses_a_box` catches that. As with the dedup memo
    //! (`dedup_memo_tests`), the check is to run both ways and compare, on
    //! fixtures where the skip is shown to fire.
    //!
    //! Each conjunct was broken in turn to see what notices:
    //! - dropping the reset after a substitution, or carrying the idle flag
    //!   across a dominance stage, fails the random corpus;
    //! - dropping `!bounds_only` fails only
    //!   `a_column_removal_after_an_idle_attempt_reopens_the_aggregation`,
    //!   which exists for it.
    //!
    //! Dropping the collapsed-box check fails nothing, and no fixture tried
    //! makes it change a result. A cascade that collapses a box makes the row
    //! that implied it forcing in the next round. That round removes columns,
    //! so `!bounds_only` reopens the planner one round later, on the same
    //! problem. The check is kept as a guard, as the dedup memo keeps its
    //! redundant conjuncts, and `only_a_collapsed_box_reopens_the_aggregation`
    //! tests the predicate itself.

    use super::*;

    /// Reduce `prob` with the skip on or off; the reduced problem (exactly,
    /// via `Debug`, which prints every float round-trip exact), the
    /// aggregation count, and how often the skip fired.
    fn reduce(prob: &QpProblem, skip: bool) -> Option<(String, usize, usize)> {
        AGG_SKIP_OFF.with(|c| c.set(!skip));
        AGG_SKIPPED.with(|c| c.set(0));
        let out = match presolve_fixpoint(
            prob,
            Catalog::Full,
            DedupMemo::Enabled,
            None,
            ImpliedBounds::Drop,
            true,
        ) {
            PresolveOutcome::Reduced(ps) => Some((
                format!("{:?}", ps.reduced),
                ps.stats().aggregated_vars,
                AGG_SKIPPED.with(|c| c.get()),
            )),
            _ => None,
        };
        AGG_SKIP_OFF.with(|c| c.set(false));
        out
    }

    /// Both ways agree on `prob`; returns how often the skip fired.
    fn assert_same(label: &str, prob: &QpProblem) -> usize {
        match (reduce(prob, true), reduce(prob, false)) {
            (Some((on, agg_on, skipped)), Some((off, agg_off, never))) => {
                assert_eq!(never, 0, "{label}: the switch did not turn the skip off");
                assert_eq!(on, off, "{label}: reduced problems differ");
                assert_eq!(agg_on, agg_off, "{label}: aggregation counts differ");
                skipped
            }
            (None, None) => 0,
            (a, b) => panic!(
                "{label}: outcomes differ ({:?})",
                (a.is_some(), b.is_some())
            ),
        }
    }

    /// The shape the skip is for: a bound cascade that runs one refinement
    /// a round (`x₀ − 0.999·x₁ ≤ 1` and its mirror), beside an equality
    /// block of three-term rows the planner reads every round and never
    /// consumes. The skip must fire, and change nothing.
    #[test]
    fn a_bounds_only_cascade_reduces_identically_with_the_skip() {
        let prob = QpProblem {
            n: 6,
            p_lower: vec![],
            c: vec![0.0, 0.0, 1.0, 1.0, -1.0, 2.0],
            a: vec![
                Triplet::new(0, 3, 1.0),
                Triplet::new(0, 4, 1.0),
                Triplet::new(0, 5, 1.0),
                Triplet::new(1, 3, 1.0),
                Triplet::new(1, 4, -1.0),
                Triplet::new(1, 5, 2.0),
            ],
            b: vec![3.0, 1.0],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, -0.999),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 0, -0.999),
                Triplet::new(2, 2, -1.0),
            ],
            h: vec![1.0, 1.0, -1.0],
            lb: vec![0.0; 6],
            ub: vec![1e6, 1e6, f64::INFINITY, 10.0, 10.0, 10.0],
        };
        let skipped = assert_same("cascade beside an equality block", &prob);
        assert!(skipped > 0, "the skip never fired, so this checked nothing");
    }

    /// Random small LPs with equality rows of two and three terms, so some
    /// aggregate and some leave the planner idle; the skip must fire on
    /// some of them and never change a reduction.
    #[test]
    fn the_aggregation_skip_never_changes_the_reduction() {
        const COEF: [f64; 6] = [1.0, -1.0, 0.999, -0.999, 2.0, 0.5];
        let mut s: u64 = 0x1246;
        let mut next = |k: usize| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % k
        };
        let mut fired = 0;
        for case in 0..300 {
            let n = 4 + next(8);
            let m_eq = 1 + next(4);
            let m_ineq = 2 + next(5);
            let mut a = Vec::new();
            for r in 0..m_eq {
                for _ in 0..2 + next(2) {
                    a.push(Triplet::new(r, next(n), COEF[next(6)]));
                }
            }
            let mut g = Vec::new();
            for r in 0..m_ineq {
                for _ in 0..2 + next(2) {
                    g.push(Triplet::new(r, next(n), COEF[next(6)]));
                }
            }
            let prob = QpProblem {
                n,
                p_lower: vec![],
                c: (0..n).map(|_| COEF[next(6)]).collect(),
                a,
                b: (0..m_eq).map(|_| next(5) as f64).collect(),
                g,
                h: (0..m_ineq).map(|_| 1.0 + next(20) as f64).collect(),
                lb: vec![0.0; n],
                ub: vec![1e5; n],
            };
            fired += assert_same(&format!("case {case}"), &prob);
        }
        assert!(fired > 0, "the skip never fired over the whole corpus");
    }

    /// The `bounds_only` conjunct. `x₀ + x₁ + x₂ = 3` is a three-term row the
    /// planner leaves alone, and `x₂ + x₃ ≤ 0` becomes forcing only once a
    /// chain of rounds has lifted `x₃`'s lower bound to 0 (`z₂ ≥ 0` pushes up
    /// through `z₁`, `z₀` and on to `x₃`). The round that forces `x₂ = 0`
    /// removes a column, not just a bound, and leaves `x₀ + x₁ = 3`: a
    /// doubleton the planner must get to see, though its last attempt found
    /// nothing. Skipping on that round would lose the aggregation.
    #[test]
    fn a_column_removal_after_an_idle_attempt_reopens_the_aggregation() {
        let k = 3;
        let n = 4 + k;
        let mut g = vec![Triplet::new(0, 2, 1.0), Triplet::new(0, 3, 1.0)];
        let mut h = vec![0.0];
        let mut prev = 3;
        for i in 0..k {
            let z = 4 + i;
            g.push(Triplet::new(1 + i, z, 1.0));
            g.push(Triplet::new(1 + i, prev, -1.0));
            h.push(0.0);
            prev = z;
        }
        let mut lb = vec![0.0, 0.0, 0.0, -5.0];
        let mut ub = vec![10.0; 4];
        for i in 0..k {
            lb.push(if i == k - 1 { 0.0 } else { -5.0 });
            ub.push(10.0);
        }
        let prob = QpProblem {
            n,
            p_lower: vec![],
            c: (0..n).map(|j| [1.0, 2.0, -1.0, 1.0][j % 4]).collect(),
            a: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, 1.0),
            ],
            b: vec![3.0],
            g,
            h,
            lb,
            ub,
        };
        let skipped = assert_same("forcing row after an idle attempt", &prob);
        assert!(skipped > 0, "the skip never fired, so this checked nothing");
        let (_, aggregated, _) = reduce(&prob, true).expect("reduces");
        assert_eq!(
            aggregated, 1,
            "the doubleton the forcing row leaves is aggregated"
        );
    }
    /// The exception, tested directly: a box the planner would pin keeps the
    /// planner running; one wider than its tolerance, or open on a side,
    /// does not.
    #[test]
    fn only_a_collapsed_box_reopens_the_aggregation() {
        let tol = pounce_presolve::linear_eq_plan::PlanConfig::default().eq_tol;
        let prob = QpProblem {
            n: 5,
            p_lower: vec![],
            c: vec![0.0; 5],
            a: vec![],
            b: vec![],
            g: vec![],
            h: vec![],
            lb: vec![2.0, 2.0, 1e6, f64::NEG_INFINITY, 0.0],
            ub: vec![2.0, 2.0 + 1e-9, 1e6 * (1.0 + 0.5 * tol), 3.0, 0.5 * tol],
        };
        // Exactly pinned; pinned within the planner's relative tolerance at
        // scale 1e6; and within its absolute floor at zero.
        for j in [0, 2, 4] {
            assert!(
                collapses_a_box(&prob, std::iter::once(j), tol),
                "column {j}"
            );
        }
        // Narrow but wider than the tolerance; and open below.
        for j in [1, 3] {
            assert!(
                !collapses_a_box(&prob, std::iter::once(j), tol),
                "column {j}"
            );
        }
        assert!(collapses_a_box(&prob, [1, 3, 4].into_iter(), tol));
        assert!(!collapses_a_box(&prob, std::iter::empty(), tol));
    }
}

#[cfg(test)]
mod substitution_skip_tests {
    //! gh#1407: the fixpoint skips the implied-free substitution on a round
    //! that only narrowed boxes, after an attempt that found no entry able to
    //! be a pivot in any box. Checked as the aggregation's skip is
    //! (`aggregation_skip_tests`): run both ways and compare.
    //!
    //! Each condition was broken in turn. Dropping `bounds_only` fails
    //! `a_column_removal_after_an_idle_attempt_reopens_the_substitution`;
    //! reading "none in this box" as "no pivot" fails
    //! `a_narrower_box_that_frees_a_pivot_is_not_skipped` and the random
    //! corpus. Dropping `!aggregated` fails nothing: an aggregation after a
    //! bounds-only round takes a collapsed box, which the next round removes
    //! as a column. It is kept as a guard.

    use super::*;

    /// The reduced problem exactly, how many columns were substituted out,
    /// and how often the skip fired.
    fn reduce(prob: &QpProblem, skip: bool) -> Option<(String, usize, usize)> {
        SUB_SKIP_OFF.with(|c| c.set(!skip));
        SUB_SKIPPED.with(|c| c.set(0));
        let out = match presolve_fixpoint(
            prob,
            Catalog::Full,
            DedupMemo::Enabled,
            None,
            ImpliedBounds::Drop,
            true,
        ) {
            PresolveOutcome::Reduced(ps) => Some((
                format!("{:?}", ps.reduced),
                ps.stats().implied_free_cols,
                SUB_SKIPPED.with(|c| c.get()),
            )),
            _ => None,
        };
        SUB_SKIP_OFF.with(|c| c.set(false));
        out
    }

    /// Both ways agree on `prob`; returns the columns substituted out and how
    /// often the skip fired.
    fn assert_same(label: &str, prob: &QpProblem) -> (usize, usize) {
        match (reduce(prob, true), reduce(prob, false)) {
            (Some((on, sub_on, skipped)), Some((off, sub_off, never))) => {
                assert_eq!(never, 0, "{label}: the switch did not turn the skip off");
                assert_eq!(on, off, "{label}: reduced problems differ");
                assert_eq!(sub_on, sub_off, "{label}: substitution counts differ");
                (sub_on, skipped)
            }
            (None, None) => (0, 0),
            (a, b) => panic!(
                "{label}: outcomes differ ({:?})",
                (a.is_some(), b.is_some())
            ),
        }
    }

    /// `x₀ − 0.999·x₁ ≤ 1` and its mirror, one refinement a round, beside two
    /// dense rows over the same 14 columns: every entry's Markowitz count is
    /// 13, over the limit, so nothing can be a pivot.
    #[test]
    fn a_cascade_beside_rows_without_a_pivot_skips_and_changes_nothing() {
        let k = IMPLIED_FREE_MAX_MARKOWITZ + 2;
        let mut a = Vec::new();
        for j in 0..k {
            a.push(Triplet::new(0, 2 + j, 1.0));
            a.push(Triplet::new(1, 2 + j, 1.0 + (j % 3) as f64));
        }
        let mut ub = vec![1e6, 1e6];
        ub.resize(2 + k, 10.0);
        let prob = QpProblem {
            n: 2 + k,
            p_lower: vec![],
            c: (0..2 + k).map(|j| [0.0, 1.0, -1.0, 2.0][j % 4]).collect(),
            a,
            b: vec![20.0, 38.0],
            g: vec![
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, -0.999),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 0, -0.999),
            ],
            h: vec![1.0, 1.0],
            lb: vec![0.0; 2 + k],
            ub,
        };
        let (_, skipped) = assert_same("cascade", &prob);
        assert!(skipped > 0, "the skip never fired, so this checked nothing");
    }

    /// The other answer: entries that could be pivots but are not implied free
    /// yet. `x₀ + x₁ + x₂ = 3` implies `x₂ ≥ 0` only once a chain of rounds
    /// has brought `x₀ ≤ 1` down from `z₂`. Treating "none in this box" as "no
    /// pivot" would skip the round that finds it.
    #[test]
    fn a_narrower_box_that_frees_a_pivot_is_not_skipped() {
        let k = 3;
        let mut g = Vec::new();
        let mut prev = 0;
        for i in 0..k {
            g.push(Triplet::new(i, prev, 1.0));
            g.push(Triplet::new(i, 3 + i, -1.0));
            prev = 3 + i;
        }
        let mut ub = vec![10.0, 1.0, 10.0, 10.0, 10.0, 1.0];
        ub.truncate(3 + k);
        let prob = QpProblem {
            n: 3 + k,
            p_lower: vec![],
            c: vec![-1.0, -2.0, 1.0, 1.0, 1.0, 1.0],
            a: (0..3).map(|j| Triplet::new(0, j, 1.0)).collect(),
            b: vec![3.0],
            g,
            h: vec![0.0; k],
            lb: vec![0.0; 3 + k],
            ub,
        };
        let (substituted, _) = assert_same("chain", &prob);
        assert!(substituted > 0, "nothing was ever implied free");
    }

    /// The `bounds_only` conjunct. Nothing in the 14-column row can be a pivot
    /// until a chain of rounds lifts `w`'s lower bound to 0 and makes
    /// `x₀ + w ≤ 0` forcing. That round removes `x₀`, which leaves 13 columns:
    /// a Markowitz count at the limit, and a free column to take as the pivot.
    #[test]
    fn a_column_removal_after_an_idle_attempt_reopens_the_substitution() {
        let k = IMPLIED_FREE_MAX_MARKOWITZ + 2;
        let chain = 3;
        let n = k + 1 + chain;
        let w = k;
        let a = (0..k).map(|j| Triplet::new(0, j, 1.0)).collect();
        // Row 0 is dense and loose, so that every column is in two rows.
        let mut g: Vec<Triplet> = (0..k)
            .map(|j| Triplet::new(0, j, 1.0 + (j % 3) as f64))
            .collect();
        g.push(Triplet::new(1, 0, 1.0));
        g.push(Triplet::new(1, w, 1.0));
        let mut h = vec![1e4, 0.0];
        let mut prev = w;
        for i in 0..chain {
            let z = w + 1 + i;
            g.push(Triplet::new(2 + i, z, 1.0));
            g.push(Triplet::new(2 + i, prev, -1.0));
            h.push(0.0);
            prev = z;
        }
        let mut lb = vec![0.0; n];
        let mut ub = vec![10.0; n];
        lb[1] = f64::NEG_INFINITY;
        ub[1] = f64::INFINITY;
        for l in &mut lb[w..n - 1] {
            *l = -5.0;
        }
        let prob = QpProblem {
            n,
            p_lower: vec![],
            c: (0..n).map(|j| [1.0, 2.0, -1.0, 1.5][j % 4]).collect(),
            a,
            b: vec![20.0],
            g,
            h,
            lb,
            ub,
        };
        let (substituted, skipped) = assert_same("forcing row", &prob);
        assert!(skipped > 0, "the skip never fired, so this checked nothing");
        assert!(substituted > 0, "the free column was never substituted");
    }

    /// Random small LPs, a third of them with a Hessian entry on every column
    /// so that no pivot exists; the skip never changes a reduction.
    #[test]
    fn random_lps_reduce_identically_with_the_skip() {
        const COEF: [f64; 6] = [1.0, -1.0, 2.0, -2.0, 0.5, 3.0];
        let mut s = 11u64;
        let mut next = |k: usize| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % k
        };
        let (mut fired, mut substituted) = (0, 0);
        for case in 0..300 {
            let n = 4 + next(8);
            let (m_eq, m_ineq) = (1 + next(4), 2 + next(5));
            let mut rows = |m: usize, len: usize| {
                let mut t = Vec::new();
                for r in 0..m {
                    for _ in 0..2 + next(len) {
                        t.push(Triplet::new(r, next(n), COEF[next(6)]));
                    }
                }
                t
            };
            let (a, g) = (rows(m_eq, 4), rows(m_ineq, 2));
            let p_lower = match case % 3 {
                0 => (0..n).map(|j| Triplet::new(j, j, 1.0)).collect(),
                _ => vec![],
            };
            let prob = QpProblem {
                n,
                p_lower,
                c: (0..n).map(|_| COEF[next(6)]).collect(),
                a,
                b: (0..m_eq).map(|_| next(5) as f64).collect(),
                g,
                h: (0..m_ineq).map(|_| 1.0 + next(20) as f64).collect(),
                lb: vec![0.0; n],
                ub: vec![1e5; n],
            };
            let (sub, skipped) = assert_same(&format!("case {case}"), &prob);
            fired += skipped;
            substituted += sub;
        }
        assert!(fired > 0 && substituted > 0, "{fired} {substituted}");
    }
}
