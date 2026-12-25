//! gh#1450: the parametric step and its corrections do not depend on the
//! units the model is written in.
//!
//! Each leg solves the `parametric` model as it stands and again in other
//! units, through a substitution the solver cannot see
//! (`common/change_of_variables.rs`), maps the estimates back, and compares
//! them. The substituted model is the same problem, so any difference is a
//! rule that compares a quantity in the model's units with a bare number.
//!
//! `x1` is on its upper bound with a multiplier of order `sqrt(mu)`, a kink,
//! and between them the perturbations keep it there, take it off, and bring
//! the `cap` row onto its limit. `the_units_reach_both_classes` pins that the
//! units move `x1` out of the classifier's weakly active class, so both of
//! the ways a kink is recognized are run.
//!
//! One kink leaves the directional decision a program in one unknown, whose
//! scaling cannot matter, so `two_kinks_in_different_units` runs it over a
//! model with two coupled ones.
//!
//! `parametric` has five variables of about the same size. `recycle` has
//! thirteen, from 0.004 to 530, and a constraint row held harder than the
//! factorization can represent, which reaches the ceiling on a row's
//! stiffness, the correction's repair of it, and the choice between two
//! crossings that cannot both be held.
//!
//! In both of those every equation the solution depends on has a multiplier.
//! `unseen_state` has one whose multiplier is zero.
//!
//! Which rule each leg holds, by undoing the rule and running the file:
//!
//! | Undone | Goes red |
//! |---|---|
//! | corrector stops, or keeps its result, on the largest entry alone | `a_process_model_is_corrected_onto_the_resolve_in_any_units`, `a_correction_that_helps_is_kept_in_any_units` |
//! | what the equations still ask for left out of the loop, out of `reduction`, or read only where the largest entry rose | `a_state_the_objective_does_not_see_is_not_carried_off` |
//! | put-back margin `1e-10 (1 + abs(x))` | `a_process_model_is_corrected_onto_the_resolve_in_any_units` |
//! | `follow_held_rows` left out | `a_process_model_is_corrected_onto_the_resolve_in_any_units` |
//! | `row_pin_caps` at a unit coefficient | `a_process_model_steps_the_same_in_any_units` |
//! | the crossing furthest past kept, not the first reached | `a_process_model_steps_the_same_in_any_units` |
//! | any multiplier may release, held or not | `a_one_sided_refinement_releases_the_same_bounds` |
//! | a pass refused on its largest entry alone | `a_corrected_estimate_is_the_resolve_in_any_units`, `an_uncorrected_estimate_moves_no_further_than_the_base_point` |
//!
//! Not held here but by unit tests in `boundcheck.rs` and `corrector.rs`: an
//! absolute release margin, which multiplier a release batch backs off to,
//! and a new pin that lands past its limit by roundoff.
//!
//! What this file is not evidence about: a kink on a constraint row rather
//! than a variable, and an engine other than pounce's
//! (`notebook_calcs_over_engines.rs` covers those in the model's own units).

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nl::nl_reader::{NlTnlp, read_nl_file};
use pounce_nlp::TNLP;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
};
use pounce_sens_core::activity::{UNIDENTIFIED, WEAKLY_ACTIVE};
use pounce_sens_core::backsolver::SensBacksolver;
use pounce_sens_core::barrier::BarrierIterate;
use pounce_sens_core::step::{self, Degeneracy, Mode, StepFinding, StepOptions};
use pounce_sensitivity::Solver;

mod common;
use common::change_of_variables::ChangeOfVariables;
use common::model_functions::TnlpModel;
use common::outside_engine::recorded_solve;

type Model = ChangeOfVariables<NlTnlp>;

/// The rows that hold the parameters.
const PINS: [Index; 2] = [0, 1];

/// The perturbations of `a_correction_starts_from_the_modes_own_multipliers`
/// in `notebook_calcs_over_engines.rs`.
const PERTURBATIONS: [[Number; 2]; 5] = [
    [0.6, 3.0],
    [0.3, 1.5],
    [0.05, 0.4],
    [-0.3, 1.0],
    [0.2, -1.0],
];

const X1: usize = 0;
const CAP: usize = 2;

fn fixture(stem: &str) -> Model {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/notebook_calcs")
        .join(format!("{stem}.nl"));
    ChangeOfVariables::new(NlTnlp::new(read_nl_file(&p).expect("the fixture reads")))
}

fn parametric() -> Model {
    fixture("parametric")
}

/// One model in several units, by name.
type Units = Vec<(String, Box<dyn Fn() -> Model>)>;

/// `parametric` in other units.
fn units() -> Units {
    let mut v: Units = Vec::new();
    for c in [1.0, 1e-6, 1e-3, 1e3, 1e6] {
        // the issue's own substitution, which turns the bound around
        v.push((
            format!("x1 = 1 - w/{c:e}"),
            Box::new(move || parametric().variable(X1, 1.0, -1.0 / c)),
        ));
        v.push((
            format!("x1 = w/{c:e}"),
            Box::new(move || parametric().variable(X1, 0.0, 1.0 / c)),
        ));
    }
    for c in [1e-3, 1e3, 1e6] {
        v.push((
            format!("every other variable by {c:e}"),
            Box::new(move || (1..5).fold(parametric(), |m, i| m.variable(i, 0.0, 1.0 / c))),
        ));
        v.push((
            format!("the objective by {c:e}"),
            Box::new(move || parametric().objective(c)),
        ));
        v.push((
            format!("the cap row by {c:e}"),
            Box::new(move || parametric().row(CAP, c)),
        ));
    }
    v
}

fn app(tol: Option<Number>) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    let o = app.options_mut();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    o.set_string_value("sb", "yes", true, false).unwrap();
    o.set_numeric_value("bound_relax_factor", 0.0, true, false)
        .unwrap();
    if let Some(t) = tol {
        o.set_numeric_value("tol", t, true, false).unwrap();
    }
    app.initialize().unwrap();
    app
}

/// The model at the perturbed parameters, solved again.
fn resolved(d: [Number; 2]) -> Vec<Number> {
    solved_again(parametric().move_row(0, d[0]).move_row(1, d[1]), 1e-12)
}

fn solved_again(m: Model, tol: Number) -> Vec<Number> {
    let (s, _, status) = recorded_solve(app(Some(tol)), m);
    s.converged()
        .unwrap_or_else(|| panic!("the re-solve ended {status:?}"))
        .x
        .clone()
}

struct Base {
    name: String,
    make: Box<dyn Fn() -> Model>,
    solver: Solver,
    w: Vec<Number>,
}

fn bases() -> Vec<Base> {
    solved_in(units())
}

fn solved_in(units: Units) -> Vec<Base> {
    units
        .into_iter()
        .map(|(name, make)| {
            let (solver, _, status) = recorded_solve(app(None), make());
            let w = solver
                .converged()
                .unwrap_or_else(|| panic!("{name}: {status:?}"))
                .x
                .clone();
            Base {
                name,
                make,
                solver,
                w,
            }
        })
        .collect()
}

impl Base {
    /// The estimate at `d`, in the model's own units.
    fn estimate(&self, d: [Number; 2], mode: Mode, corrector_iter: usize) -> Vec<Number> {
        self.estimate_with(
            d,
            StepOptions {
                mode,
                corrector_iter,
                ..StepOptions::default()
            },
        )
    }

    fn estimate_with(&self, d: [Number; 2], o: StepOptions) -> Vec<Number> {
        self.estimate_at(&PINS, &d, o)
    }

    fn estimate_at(&self, pins: &[Index], d: &[Number], o: StepOptions) -> Vec<Number> {
        self.outcome_at(pins, d, o).0
    }

    /// The estimate, and whether it came with the finding that the correction
    /// was weak.
    fn outcome_at(&self, pins: &[Index], d: &[Number], o: StepOptions) -> (Vec<Number>, bool) {
        let model: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new((self.make)()));
        let f = TnlpModel::new(model);
        let est = self
            .solver
            .with_converged(|c| Ok(step::solution(c, &f, &self.w, pins, d, &o, true)))
            .expect("converged");
        let w = est
            .result
            .unwrap_or_else(|e| panic!("{} at {d:?}, {o:?}: {e:?}", self.name));
        let weak = |f: &StepFinding| matches!(f, StepFinding::CorrectorWeak { .. });
        ((self.make)().x_of(&w), est.findings.iter().any(weak))
    }
}

fn apart(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// The issue's own statement. In any units, one correction from the modes
/// that decide the active set lands on the re-solve, and so do eight from
/// the linear step.
///
/// A correction aims at the barrier point of the level the base solve
/// stopped at, and at `(0.05, 0.4)` that is up to 100 times the level from
/// the re-solve in every units. Measured: `8.9e-8` as the model stands and
/// `3.5e-6` at `x1 = 1 - w/1e-6`, whose solve stops 40 times higher.
#[test]
fn a_corrected_estimate_is_the_resolve_in_any_units() {
    let bases = bases();
    for d in PERTURBATIONS {
        let truth = resolved(d);
        for b in &bases {
            for (mode, k) in [(Mode::FixRelax, 1), (Mode::Path, 1), (Mode::Linear, 8)] {
                let off = apart(&b.estimate(d, mode, k), &truth);
                assert!(
                    off < 5e-6,
                    "{} at {d:?}, {mode:?}/{k}: off by {off:e}",
                    b.name
                );
            }
        }
    }
}

/// An uncorrected estimate starts from the base point, which sits
/// `O(sqrt(mu))` off the kink by an amount that does depend on the units,
/// since the solver scales each version of the model for itself. That is all
/// an estimate may move by.
#[test]
fn an_uncorrected_estimate_moves_no_further_than_the_base_point() {
    let bases = bases();
    let base_of = |b: &Base| (b.make)().x_of(&b.w);
    for d in PERTURBATIONS {
        for mode in [Mode::Linear, Mode::FixRelax, Mode::Path] {
            let own = bases[0].estimate(d, mode, 0);
            for b in &bases[1..] {
                let moved = apart(&b.estimate(d, mode, 0), &own);
                let base_moved = apart(&base_of(b), &base_of(&bases[0]));
                assert!(
                    moved <= 1.5 * base_moved + 1e-8,
                    "{} at {d:?}, {mode:?}: the estimate moved {moved:e} and the base \
                     point {base_moved:e}",
                    b.name
                );
            }
        }
    }
}

/// One iteration from the linear step at `(0, 1)`, which takes `x1` off its
/// bound, cuts the error from `0.48` to `1.9e-4`. The largest residual entry
/// alone sees that only in some units: at `x1 = 1 - w/1e6` it reads `38` in
/// a stationarity row after the iteration, against `0.95` in a feasibility
/// row before it.
#[test]
fn a_correction_that_helps_is_kept_in_any_units() {
    let d = [0.0, 1.0];
    let truth = resolved(d);
    for b in &bases() {
        let before = apart(&b.estimate(d, Mode::Linear, 0), &truth);
        let after = apart(&b.estimate(d, Mode::Linear, 1), &truth);
        assert!(before > 0.4, "{}: the step is off by {before:e}", b.name);
        assert!(after < 1e-3, "{}: and corrected by {after:e}", b.name);
    }
}

/// At `(0.6, 0)` the linear step carries the slack of the `cap` row past its
/// limit. The multiplier the corrector gives a bound it pins is its own
/// choice, far above the answer, and the first iteration has to be able to
/// bring it down: error `6.1e-2` before it and `3.8e-6` after, in every
/// units. At `(0.6, -1)` a stationarity row whose unit is small may not end
/// the iterations early.
#[test]
fn a_bound_the_step_brings_in_is_settled_in_any_units() {
    let first = resolved([0.6, 0.0]);
    for d in [[0.6, 0.0], [0.6, -1.0]] {
        let truth = resolved(d);
        for b in &bases() {
            let off = apart(&b.estimate(d, Mode::Linear, 8), &truth);
            assert!(off < 5e-6, "{} at {d:?}: off by {off:e}", b.name);
            let off = apart(&b.estimate([0.6, 0.0], Mode::Linear, 1), &first);
            assert!(off < 1e-5, "{}: one iteration ends off by {off:e}", b.name);
        }
    }
}

/// At `(-1.2, 5)` the corrector brings the `cap` row onto its limit, and
/// eight iterations settle there. With `x1` in units `1e6` times smaller the
/// slack that row ends at is below the spacing of the numbers at its limit,
/// so a step onto it reads as past it, and that may not cut the step.
#[test]
fn a_landing_on_a_limit_is_not_a_crossing() {
    let d = [-1.2, 5.0];
    let truth = resolved(d);
    for b in &bases() {
        let off = apart(&b.estimate(d, Mode::FixRelax, 8), &truth);
        assert!(off < 1e-6, "{}: off by {off:e}", b.name);
    }
}

/// Without the directional decision, `fix_relax` releases a bound itself,
/// off the sign its multiplier takes. In units where every multiplier is
/// small, a fixed margin below zero is one no multiplier reaches. Measured:
/// the estimates agree to `5.3e-6`.
#[test]
fn a_one_sided_refinement_releases_the_same_bounds() {
    let bases = bases();
    for d in PERTURBATIONS.into_iter().chain([[0.0, 1.0], [-0.2, 0.5]]) {
        let own = |b: &Base| {
            b.estimate_with(
                d,
                StepOptions {
                    mode: Mode::FixRelax,
                    degeneracy: Degeneracy::OneSided,
                    ..StepOptions::default()
                },
            )
        };
        // The bounds it pinned and the bounds it released. `x1` on its
        // lower side in one arm is on its upper side in another, so the
        // released ones are counted.
        let decided = |b: &Base| {
            let (dx, rows, stop) = b
                .solver
                .parametric_step_bounded(&PINS, &d, 16, None)
                .expect("the step refines");
            let mut pinned = rows.clone();
            pinned.retain(|&r| (r as usize) < dx.len());
            (rows.len() - pinned.len(), pinned, stop)
        };
        let (first, rows) = (own(&bases[0]), decided(&bases[0]));
        for b in &bases[1..] {
            let moved = apart(&own(b), &first);
            assert!(moved < 1e-5, "{} at {d:?}: moved {moved:e}", b.name);
            assert_eq!(decided(b), rows, "{} at {d:?}", b.name);
        }
    }
}

/// The rows of `recycle` that hold `F_max`, `Q_max` and `pur_min`, and the
/// ones that write their limits.
const FEED: Index = 6;
const COOLING: Index = 7;
const PURITY: Index = 8;
const LIMITS: [usize; 3] = [10, 11, 12];

/// `recycle` with each variable in turn, each limit row and the objective in
/// other units.
fn recycle_units() -> Units {
    let mut v: Units = vec![("its own units".into(), Box::new(|| fixture("recycle")))];
    for c in [1e-3, 1e3] {
        for i in 0..13 {
            v.push((
                format!("variable {i} by {c:e}"),
                Box::new(move || fixture("recycle").variable(i, 0.0, 1.0 / c)),
            ));
        }
        for r in LIMITS {
            v.push((
                format!("row {r} by {c:e}"),
                Box::new(move || fixture("recycle").row(r, c)),
            ));
        }
        v.push((
            format!("the objective by {c:e}"),
            Box::new(move || fixture("recycle").objective(c)),
        ));
    }
    v
}

/// The largest difference relative to each variable's size, which runs from
/// 0.004 to 530.
fn relative(a: &[Number], b: &[Number]) -> Number {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, Number::max)
}

/// A model with thirteen variables of very different size, and two limits
/// that bind at the solve.
///
/// `purity_spec` binds with a multiplier of 3600 and a slack of `7e-13`,
/// a stiffness 70 times what the factorization can represent, which is a
/// branch `parametric` does not reach: the coordinate then moves too far
/// and the correction has to undo that (`follow_held_rows`). At a cooling
/// limit 3 lower the largest residual entry falls from 11.6 to 11.1 on the
/// second iteration in the model's own units and rises in others, so the
/// iterations may not end on it. Measured: `1.0e-7` at most.
///
/// `COOLING` at `+1` is left out: it takes `purity_spec` off its limit and
/// `known-limitations.md` has what each mode makes of that.
#[test]
fn a_process_model_is_corrected_onto_the_resolve_in_any_units() {
    let bases = solved_in(recycle_units());
    let base = |mode, corrector_iter| StepOptions {
        mode,
        corrector_iter,
        ..StepOptions::default()
    };
    for (row, d) in [
        (COOLING, -0.5),
        (COOLING, -2.0),
        (COOLING, -3.0),
        (PURITY, 0.003),
        (FEED, -10.0),
    ] {
        let truth = solved_again(fixture("recycle").move_row(row as usize, d), 1e-11);
        for b in &bases {
            for mode in [Mode::Linear, Mode::FixRelax, Mode::Path] {
                let off = relative(&b.estimate_at(&[row], &[d], base(mode, 12)), &truth);
                assert!(
                    off < 1e-6,
                    "{}, row {row} {d:+}, {mode:?}: off by {off:e}",
                    b.name
                );
            }
        }
    }
}

/// The same model uncorrected, for two rules no other fixture here reaches.
///
/// With `purity_spec` in units `1e3` times larger its stiffness is `1e6`
/// times larger, and the ceiling on it has to follow (`row_pin_caps`). Held
/// to the one for a row with unit coefficients, the bound gave way and the
/// linear step moved by `4.7e-3`.
///
/// `COOLING` at `+1` carries both the feed and the temperature past their
/// limits with one degree of freedom left for the two. The one reached
/// first is held. When it was the one furthest past, that was the
/// temperature in kelvin and the feed in kilokelvin, and the estimate moved
/// by `8.6e-2`.
///
/// Measured: `6.7e-5` at most.
#[test]
fn a_process_model_steps_the_same_in_any_units() {
    let bases = solved_in(recycle_units());
    for (row, d) in [
        (COOLING, -0.5),
        (COOLING, 1.0),
        (PURITY, 0.003),
        (FEED, -10.0),
    ] {
        for mode in [Mode::Linear, Mode::FixRelax, Mode::Path] {
            let own = |b: &Base| {
                let o = StepOptions {
                    mode,
                    ..StepOptions::default()
                };
                b.estimate_at(&[row], &[d], o)
            };
            let first = own(&bases[0]);
            for b in &bases[1..] {
                let moved = relative(&own(b), &first);
                assert!(
                    moved < 1e-3,
                    "{}, row {row} {d:+}, {mode:?}: moved {moved:e}",
                    b.name
                );
            }
        }
    }
}

/// `unseen_state` in other units: each variable, each row and the objective.
/// Its variables are `u`, `x` and `p`, and its rows the one that defines `u`
/// and the one that holds `p`.
fn unseen_units() -> Units {
    let mut v: Units = vec![("its own units".into(), Box::new(|| fixture("unseen_state")))];
    for c in [1e-6, 1e-3, 1e3, 1e6] {
        for i in 0..3 {
            v.push((
                format!("variable {i} by {c:e}"),
                Box::new(move || fixture("unseen_state").variable(i, 0.0, 1.0 / c)),
            ));
        }
        v.push((
            format!("the state's row by {c:e}"),
            Box::new(move || fixture("unseen_state").row(0, c)),
        ));
        v.push((
            format!("the objective by {c:e}"),
            Box::new(move || fixture("unseen_state").objective(c)),
        ));
    }
    v
}

/// `u^3 = p` defines a state the objective does not see, so its row has a
/// multiplier of zero and weighs nothing in the objective's units, while `x`
/// converges. Two things follow from `p = 1` down.
///
/// The step ends near `u = 0` for `p` at `-1` and below, where the row is
/// nearly flat, and an iteration from there throws `u` off: to `-2.8` at
/// `p = -1` and to `-1e19` after eight. It has to be refused, and the caller
/// told. In the row's own units the residual shows it, and with the row
/// multiplied by `1e-6` it does not.
///
/// At `p = -0.5` the first two iterations bring `u` from 1.3 to 0.16 of its
/// answer and the third would take it away again. `x` is exact by then, and
/// that may not hide a state that is not.
///
/// At `p = -0.7` the second iteration is already one too many, and leaves `u`
/// off by 0.23 and not 0.065. With the row multiplied by `1e-6` the largest
/// entry is `x`'s and falls there, so the refusal cannot wait for it to rise.
#[test]
fn a_state_the_objective_does_not_see_is_not_carried_off() {
    let (u, x) = (0, 1);
    let bases = solved_in(unseen_units());
    let at = |b: &Base, d: Number, corrector_iter| {
        let o = StepOptions {
            corrector_iter,
            ..StepOptions::default()
        };
        b.outcome_at(&[1], &[d], o)
    };
    for b in &bases {
        for d in [-3.5, -2.9, -2.5, -2.0] {
            let (step, _) = at(b, d, 0);
            for k in [1, 8] {
                let (e, weak) = at(b, d, k);
                let moved = apart(&e, &step);
                assert!(moved < 1e-9, "{} at {d}/{k}: moved {moved:e}", b.name);
                assert!(weak, "{} at {d}/{k}: refused without a word", b.name);
            }
        }
        // the state's error after eight iterations, and whether they were weak
        for (d, most, want) in [
            (-1.7, 0.1, false),
            (-1.5, 0.2, true),
            (-0.5, 1e-6, false),
            (2.0, 1e-5, false),
        ] {
            let truth = solved_again(fixture("unseen_state").move_row(1, d), 1e-12);
            let (e, weak) = at(b, d, 8);
            let (off_u, off_x) = ((e[u] - truth[u]).abs(), (e[x] - truth[x]).abs());
            assert!(off_u < most, "{} at {d}: u is off by {off_u:e}", b.name);
            assert!(off_x < 1e-5, "{} at {d}: x is off by {off_x:e}", b.name);
            assert_eq!(weak, want, "{} at {d}", b.name);
        }
    }
}

/// Which bounds the directional decision holds depends on the direction of
/// the perturbation. Its size and the units say nothing.
#[test]
fn the_bounds_held_depend_on_the_direction_alone() {
    for b in &bases() {
        for d in [[0.2, -1.0], [0.05, 0.4]] {
            for size in [1.0, 1e-4, 1e-8, 1e-12] {
                for (sign, want) in [(1.0, vec![X1]), (-1.0, vec![])] {
                    let (_, held, _) = b
                        .solver
                        .parametric_step_directional(&PINS, &d.map(|v| sign * size * v), 16)
                        .expect("the decision");
                    assert_eq!(held, want, "{} at {sign} * {size:e} * {d:?}", b.name);
                }
            }
        }
    }
}

/// The classifier calls `x1` weakly active in most of these units and
/// unidentified in some, and the bounds the directional decision releases
/// are found by a different rule in each.
#[test]
fn the_units_reach_both_classes() {
    let mut seen = Vec::new();
    for b in &bases() {
        let status = b.solver.classify_activity().expect("classified").var_status[X1];
        assert!(
            [WEAKLY_ACTIVE, UNIDENTIFIED].contains(&status),
            "{}: x1 is {status}",
            b.name
        );
        let weak = b.solver.weakly_active_bounds().expect("weak bounds");
        assert!(
            weak.iter().map(|w| w.var_row).eq([X1]),
            "{}: the weak bounds are {weak:?}",
            b.name
        );
        seen.push(status);
    }
    assert!(seen.contains(&WEAKLY_ACTIVE) && seen.contains(&UNIDENTIFIED));
}

/// `natural_mu` is the level the solve left every product `s · z` at, in the
/// units of the model it was given. `barrier_mu` is that level in the
/// solver's own scaling, up to `5e9` times away here.
#[test]
fn the_natural_barrier_level_is_the_products_own() {
    let mut furthest = 1.0_f64;
    for b in &bases() {
        b.solver
            .with_converged(|c| {
                let e = c.engine();
                let mut at = vec![0.0; e.dim()];
                e.converged_iterate(&mut at).expect("iterate");
                if let Some(f) = e.natural_units_factor() {
                    at.iter_mut().zip(f).for_each(|(v, f)| *v *= f);
                }
                let (lo, hi) = e.primal_bounds().expect("bounds");
                let f = |i: usize| e.natural_units_factor().map_or(1.0, |f| f[i]);
                for row in e.bound_rows().expect("bound rows") {
                    let i = row.var_row;
                    let s = if row.lower {
                        at[i] - lo[i] * f(i)
                    } else {
                        hi[i] * f(i) - at[i]
                    };
                    let mu = e.natural_mu(row.row);
                    let r = s * at[row.row] / mu;
                    assert!((0.1..10.0).contains(&r), "{}: row {i} reads {r:e}", b.name);
                    furthest = furthest.max(e.barrier_mu() / mu);
                }
                Ok(())
            })
            .expect("converged");
    }
    assert!(
        furthest > 1e9,
        "the two levels are {furthest:e} apart at most"
    );
}

/// `min ½ xᵀHx` over `x1, x2 ≥ 0` with `x3` held at the parameter by the one
/// row. At a parameter of zero both bounds are at a kink, and the two are
/// coupled.
struct TwoKinks;

const H: [[Number; 3]; 3] = [[1.0, 0.5, -1.0], [0.5, 1.0, -0.2], [-1.0, -0.2, 2.0]];

impl TNLP for TwoKinks {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 3,
            m: 1,
            nnz_jac_g: 1,
            nnz_h_lag: 6,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.copy_from_slice(&[0.0, 0.0, -1e20]);
        b.x_u.fill(1e20);
        b.g_l.fill(0.0);
        b.g_u.fill(0.0);
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[1.0, 1.0, 0.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _: bool) -> Option<Number> {
        Some(
            (0..3)
                .map(|i| (0..3).map(|j| 0.5 * x[i] * H[i][j] * x[j]).sum::<Number>())
                .sum(),
        )
    }
    fn eval_grad_f(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        for (g, h) in g.iter_mut().zip(&H) {
            *g = h.iter().zip(x).map(|(h, x)| h * x).sum();
        }
        true
    }
    fn eval_g(&mut self, x: &[Number], _: bool, g: &mut [Number]) -> bool {
        g[0] = x[2];
        true
    }
    fn eval_jac_g(&mut self, _: Option<&[Number]>, _: bool, mode: SparsityRequest<'_>) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => (irow[0], jcol[0]) = (0, 2),
            SparsityRequest::Values { values } => values[0] = 1.0,
        }
        true
    }
    fn eval_h(
        &mut self,
        _: Option<&[Number]>,
        _: bool,
        obj_factor: Number,
        _: Option<&[Number]>,
        _: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let lower = (0..3).flat_map(|i| (0..=i).map(move |j| (i, j)));
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for (k, (i, j)) in lower.enumerate() {
                    (irow[k], jcol[k]) = (i as Index, j as Index);
                }
            }
            SparsityRequest::Values { values } => {
                for (k, (i, j)) in lower.enumerate() {
                    values[k] = obj_factor * H[i][j];
                }
            }
        }
        true
    }
    fn finalize_solution(&mut self, _: Solution<'_>, _: &IpoptData, _: &IpoptCq) {}
}

/// Two coupled kinks, each in its own units. A positive parameter takes `x1`
/// off its bound and holds `x2`, which the direction with both released
/// already shows: it moves by `(1.2, -0.4)`. A negative one holds both, and
/// only the second pass shows `x2`: that direction moves `x1` into its bound
/// and `x2` away, and holding `x1` turns `x2` around.
#[test]
fn two_kinks_in_different_units() {
    let units: [(Number, Number); 6] = [
        (1.0, 1.0),
        (1.0, 1e6),
        (1e6, 1.0),
        (1e-3, 1e3),
        (1e3, 1e-3),
        (1e-6, 1.0),
    ];
    for (c1, c2) in units {
        let make = || {
            ChangeOfVariables::new(TwoKinks)
                .variable(0, 0.0, 1.0 / c1)
                .variable(1, 0.0, 1.0 / c2)
        };
        let (s, _, status) = recorded_solve(app(None), make());
        let w = s
            .converged()
            .unwrap_or_else(|| panic!("{status:?}"))
            .x
            .clone();
        let weak = s.weakly_active_bounds().expect("weak bounds");
        assert!(
            weak.iter().map(|w| w.var_row).eq([0, 1]),
            "({c1:e}, {c2:e}): the weak bounds are {weak:?}"
        );
        for size in [1.0, 1e-4, 1e-8, 1e-12] {
            for (d, want_held, want) in [
                (size, vec![1], [size, 0.0, size]),
                (-size, vec![0, 1], [0.0, 0.0, -size]),
            ] {
                let at = format!("({c1:e}, {c2:e}) at {d:e}");
                let (step, mut held, _) = s
                    .parametric_step_directional(&[0], &[d], 16)
                    .unwrap_or_else(|e| panic!("{at}: {e:?}"));
                held.sort_unstable();
                assert_eq!(held, want_held, "{at}");
                let to: Vec<Number> = w.iter().zip(&step).map(|(a, b)| a + b).collect();
                // the base point is off the kink by its own slack
                let base = apart(&make().x_of(&w), &[0.0; 3]);
                let off = apart(&make().x_of(&to), &want);
                assert!(
                    off <= 2.0 * base + 1e-8,
                    "{at}: off by {off:e}, base {base:e}"
                );
            }
        }
    }
}
