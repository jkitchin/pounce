//! A walked step ends at the re-solve, or says that there is none, whether
//! the solve minimized or maximized.
//!
//! For a QP the walk is exact: between two breakpoints the solution is
//! affine in the parameter. What it has to get right is every breakpoint,
//! and the ones here are the kind the other fixtures do not have: a bound
//! reached where the bounds already held and the equality rows leave the
//! coordinate no room. One of those has to leave as the new one enters, and
//! where none can, the target is infeasible.
//!
//! Every model is solved twice. The second solve states the negated
//! objective and maximizes it with `obj_scaling_factor = -1`, which is the
//! same optimum with every bound multiplier's sign turned, and the walk, the
//! bounded step and the corrector all read those signs.
//!
//! `pounce-convex/tests/path_ends_at_the_resolve.rs` is the same file for
//! the convex arm's factorization.

use std::cell::RefCell;
use std::rc::Rc;

use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::{Index, Number};
use pounce_nlp::TNLP;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, NlpInfo, Solution, SparsityRequest, StartingPoint,
};
use pounce_sensitivity::Solver;
use pounce_sensitivity::boundcheck::PathSegment;

const INF: Number = Number::INFINITY;
/// The two senses a model is solved in, as its `obj_scaling_factor`.
const SENSES: [Number; 2] = [1.0, -1.0];

/// `min 1/2 x'Hx + c'x` over `A x = b`, `G x <= h` and a box. The pins are
/// the rows of `A`.
#[derive(Clone)]
struct Model {
    h: Vec<Vec<Number>>,
    c: Vec<Number>,
    a: Vec<Vec<Number>>,
    b: Vec<Number>,
    g: Vec<Vec<Number>>,
    cap: Vec<Number>,
    lb: Vec<Number>,
    ub: Vec<Number>,
}

fn dot(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn diag(d: &[Number]) -> Vec<Vec<Number>> {
    (0..d.len())
        .map(|i| {
            (0..d.len())
                .map(|j| if i == j { d[i] } else { 0.0 })
                .collect()
        })
        .collect()
}

fn owned(m: &[&[Number]]) -> Vec<Vec<Number>> {
    m.iter().map(|r| r.to_vec()).collect()
}

/// The bound multipliers the solve ended with, `[z_l, z_u, lambda]`.
type Multipliers = Rc<RefCell<[Vec<Number>; 3]>>;

struct Stated {
    model: Model,
    sense: Number,
    multipliers: Multipliers,
}

impl Stated {
    fn rows(&self) -> impl Iterator<Item = &Vec<Number>> {
        self.model.a.iter().chain(&self.model.g)
    }
}

impl TNLP for Stated {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let (n, m) = (self.model.c.len(), self.rows().count());
        Some(NlpInfo {
            n: n as Index,
            m: m as Index,
            nnz_jac_g: (n * m) as Index,
            nnz_h_lag: (n * (n + 1) / 2) as Index,
            index_style: IndexStyle::C,
        })
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        let m = &self.model;
        let finite = |v: &Number| v.clamp(-1e20, 1e20);
        let fill = |out: &mut [Number], v: &[Number]| {
            out.iter_mut().zip(v).for_each(|(o, v)| *o = finite(v));
        };
        fill(b.x_l, &m.lb);
        fill(b.x_u, &m.ub);
        fill(b.g_l, &[m.b.clone(), vec![-INF; m.cap.len()]].concat());
        fill(b.g_u, &[m.b.clone(), m.cap.clone()].concat());
        true
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.fill(0.0);
        true
    }

    fn eval_f(&mut self, x: &[Number], _new_x: bool) -> Option<Number> {
        Some(self.sense * self.model.objective(x))
    }

    fn eval_grad_f(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        for (i, g) in g.iter_mut().enumerate() {
            *g = self.sense * (dot(&self.model.h[i], x) + self.model.c[i]);
        }
        true
    }

    fn eval_g(&mut self, x: &[Number], _new_x: bool, g: &mut [Number]) -> bool {
        for (g, r) in g.iter_mut().zip(self.rows()) {
            *g = dot(r, x);
        }
        true
    }

    fn eval_jac_g(&mut self, _x: Option<&[Number]>, _nx: bool, mode: SparsityRequest<'_>) -> bool {
        let n = self.model.c.len();
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for (k, (i, j)) in irow.iter_mut().zip(jcol).enumerate() {
                    (*i, *j) = ((k / n) as Index, (k % n) as Index);
                }
            }
            SparsityRequest::Values { values } => {
                for (v, a) in values.iter_mut().zip(self.rows().flatten()) {
                    *v = *a;
                }
            }
        }
        true
    }

    fn eval_h(
        &mut self,
        _x: Option<&[Number]>,
        _new_x: bool,
        obj_factor: Number,
        _lambda: Option<&[Number]>,
        _new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        let n = self.model.c.len();
        let lower = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j)));
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                for (k, (i, j)) in lower.enumerate() {
                    (irow[k], jcol[k]) = (i as Index, j as Index);
                }
            }
            SparsityRequest::Values { values } => {
                for (v, (i, j)) in values.iter_mut().zip(lower) {
                    *v = obj_factor * self.sense * self.model.h[i][j];
                }
            }
        }
        true
    }

    fn finalize_solution(&mut self, s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {
        *self.multipliers.borrow_mut() = [s.z_l.to_vec(), s.z_u.to_vec(), s.lambda.to_vec()];
    }
}

type Walked = Result<(Vec<Number>, Vec<PathSegment>), String>;

impl Model {
    fn at(&self, db: &[Number]) -> Self {
        let mut m = self.clone();
        m.b.iter_mut().zip(db).for_each(|(b, d)| *b += d);
        m
    }

    /// The model solved in one sense, or `None` where the solve fails.
    fn solve(&self, sense: Number) -> Option<Solver> {
        self.solve_with(sense, None).map(|(s, _)| s)
    }

    /// `relaxed` keeps a fixed variable in the barrier problem, as
    /// `fixed_variable_treatment=relax_bounds` does, and is the
    /// `bound_relax_factor` its two bounds are apart by.
    fn solve_with(&self, sense: Number, relaxed: Option<Number>) -> Option<(Solver, Multipliers)> {
        let mut app = IpoptApplication::new();
        let o = app.options_mut();
        o.set_integer_value("print_level", 0, true, false).unwrap();
        for (k, v) in [
            ("tol", 1e-10),
            ("bound_relax_factor", relaxed.unwrap_or(0.0)),
            ("obj_scaling_factor", sense),
        ] {
            o.set_numeric_value(k, v, true, false).unwrap();
        }
        o.set_string_value("sb", "yes", true, false).unwrap();
        if relaxed.is_some() {
            let how = ("fixed_variable_treatment", "relax_bounds");
            o.set_string_value(how.0, how.1, true, false).unwrap();
        }
        app.initialize().unwrap();
        let multipliers = Multipliers::default();
        let stated = Stated {
            model: self.clone(),
            sense,
            multipliers: multipliers.clone(),
        };
        let tnlp: Rc<RefCell<dyn TNLP>> = Rc::new(RefCell::new(stated));
        let mut solver = Solver::new(app, tnlp);
        (solver.solve() == ApplicationReturnStatus::SolveSucceeded).then_some((solver, multipliers))
    }

    fn objective(&self, x: &[Number]) -> Number {
        let hx: Vec<Number> = self.h.iter().map(|r| dot(r, x)).collect();
        0.5 * dot(&hx, x) + dot(&self.c, x)
    }

    /// How far outside the constraints `x` is.
    fn outside(&self, x: &[Number]) -> Number {
        let equalities = (self.a.iter().zip(&self.b)).map(|(r, b)| (dot(r, x) - b).abs());
        let rows = (self.g.iter().zip(&self.cap)).map(|(r, cap)| dot(r, x) - cap);
        let lower = self.lb.iter().zip(x).map(|(l, x)| l - x);
        let upper = self.ub.iter().zip(x).map(|(u, x)| x - u);
        (equalities.chain(rows).chain(lower).chain(upper)).fold(0.0, Number::max)
    }

    fn pins(&self) -> Vec<Index> {
        (0..self.b.len() as Index).collect()
    }

    /// The walk from the solution at `b` to `b + db`.
    fn walk(&self, sense: Number, db: &[Number]) -> Walked {
        let s = self.solve(sense).expect("the base solve");
        walked(&s, &self.pins(), db)
    }
}

fn x_of(s: &Solver) -> Vec<Number> {
    s.converged().expect("converged").x.clone()
}

fn walked(s: &Solver, pins: &[Index], db: &[Number]) -> Walked {
    let (dx, segments) = s
        .parametric_step_path(pins, db, 64)
        .map_err(|e| format!("{e:?}"))?;
    Ok((plus(&x_of(s), &dx), segments))
}

fn plus(x: &[Number], dx: &[Number]) -> Vec<Number> {
    x.iter().zip(dx).map(|(x, d)| x + d).collect()
}

fn distance(a: &[Number], b: &[Number]) -> Number {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Walk `m` to `db` in both senses, and require `want` and the re-solve to
/// be where it ends. Returns the events as `(fraction, pinned)`.
fn walks_to(m: &Model, db: &[Number], want: &[Number]) -> Vec<(Number, bool)> {
    let mut events: Vec<(Number, bool)> = Vec::new();
    for sense in SENSES {
        let target = x_of(&m.at(db).solve(sense).expect("the target is feasible"));
        assert!(distance(&target, want) < 1e-6, "{sense}: {target:?}");
        let (x, segments) = m.walk(sense, db).unwrap_or_else(|e| panic!("{sense}: {e}"));
        assert!(distance(&x, want) < 1e-6, "{sense}: {x:?}, {segments:?}");
        let these: Vec<(Number, bool)> = segments.iter().map(|s| (s.at, s.pinned)).collect();
        if sense < 0.0 {
            assert_eq!(these.len(), events.len(), "{segments:?}");
            for (a, b) in these.iter().zip(&events) {
                assert!((a.0 - b.0).abs() < 1e-6 && a.1 == b.1, "{segments:?}");
            }
        }
        events = these;
    }
    events
}

#[track_caller]
fn assert_events(got: &[(Number, bool)], want: &[(Number, bool)]) {
    let same = |(g, w): (&(Number, bool), &(Number, bool))| (g.0 - w.0).abs() < 1e-6 && g.1 == w.1;
    assert!(
        got.len() == want.len() && got.iter().zip(want).all(same),
        "{got:?}, want {want:?}"
    );
}

/// `min 1/20 |x|^2 + x0 + 2 x1 + 3 x2` over `x0 + x1 + x2 = b` in the unit
/// box. The cheap variables fill up first.
fn fill_in_order(b: Number) -> Model {
    Model {
        h: diag(&[0.1; 3]),
        c: vec![1.0, 2.0, 3.0],
        a: owned(&[&[1.0; 3]]),
        b: vec![b],
        g: vec![],
        cap: vec![],
        lb: vec![0.0; 3],
        ub: vec![1.0; 3],
    }
}

#[test]
fn a_bound_enters_as_another_leaves() {
    // At b = 1.5, x = (1, 1/2, 0), and only x1 is free. It is full at
    // t = 1/2, and x2 has to start there.
    let events = walks_to(&fill_in_order(1.5), &[1.0], &[1.0, 1.0, 0.5]);
    assert_events(&events, &[(0.5, false), (0.5, true)]);
}

#[test]
fn bounds_enter_as_others_leave_one_after_the_other() {
    let events = walks_to(&fill_in_order(2.5), &[-2.0], &[0.5, 0.0, 0.0]);
    let want = [(0.25, false), (0.25, true), (0.75, false), (0.75, true)];
    assert_events(&events, &want);
}

#[test]
fn a_bound_enters_as_a_row_leaves() {
    // x0 + 2 x1 = -1/2 - 3t. The row x0 - x1 <= 1 is reached at t = 1/6 and
    // held; with the equality it leaves nothing free, and at t = 1/2 they
    // bring x1 to its bound.
    let m = Model {
        h: diag(&[2.0, 1.0]),
        c: vec![-2.0, -2.0],
        a: owned(&[&[-1.0, -2.0]]),
        b: vec![0.5],
        g: owned(&[&[1.0, -1.0]]),
        cap: vec![1.0],
        lb: vec![-INF, -1.0],
        ub: vec![INF, INF],
    };
    let events = walks_to(&m, &[3.0], &[-1.5, -1.0]);
    assert_events(&events, &[(1.0 / 6.0, true), (0.5, false), (0.5, true)]);
}

#[test]
fn a_limit_written_as_a_bound_and_as_a_row_is_reached_once() {
    // x0 + x1 = 1 + 3t with x1 <= 1 declared twice. The second statement
    // of it is decided by the first, and nothing has to leave for it.
    let m = Model {
        h: diag(&[2.0, 2.0]),
        c: vec![0.0, 0.0],
        a: owned(&[&[1.0, 1.0]]),
        b: vec![1.0],
        g: owned(&[&[0.0, 1.0]]),
        cap: vec![1.0],
        lb: vec![-INF, -INF],
        ub: vec![INF, 1.0],
    };
    walks_to(&m, &[3.0], &[3.0, 1.0]);
}

#[test]
fn a_limit_in_place_twice_leaves_twice() {
    // x0 + x1 = 1/2 - t with x0 <= 1 as a bound and as a row, both active.
    // x1 reaches its lower bound at t = 1/2. One copy of the limit gone
    // leaves x0 where it is, so both go.
    let m = Model {
        h: diag(&[1.0, 2.0]),
        c: vec![-2.0, 2.0],
        a: owned(&[&[1.0, 1.0]]),
        b: vec![0.5],
        g: owned(&[&[1.0, 0.0]]),
        cap: vec![1.0],
        lb: vec![-INF, -1.0],
        ub: vec![1.0, INF],
    };
    let events = walks_to(&m, &[-1.0], &[0.5, -1.0]);
    assert_events(&events, &[(0.5, false), (0.5, false), (0.5, true)]);
}

#[test]
fn a_variable_crosses_from_one_bound_to_the_other() {
    // min x0^2/2 - x0 x1 with x1 = 2 - 3t and 0 <= x0 <= 1. x0 follows x1
    // from its upper bound at t = 1/3 to its lower one at t = 2/3.
    let m = Model {
        h: owned(&[&[1.0, -1.0], &[-1.0, 0.0]]),
        c: vec![0.0, 0.0],
        a: owned(&[&[0.0, 1.0]]),
        b: vec![2.0],
        g: vec![],
        cap: vec![],
        lb: vec![0.0, -INF],
        ub: vec![1.0, INF],
    };
    let events = walks_to(&m, &[-3.0], &[0.0, -1.0]);
    assert_events(&events, &[(1.0 / 3.0, false), (2.0 / 3.0, true)]);
}

#[test]
fn a_target_no_point_reaches_is_an_error() {
    // The unit box holds no point with x0 + x1 + x2 > 3, reached at 3/4.
    let m = fill_in_order(1.5);
    for sense in SENSES {
        assert!(m.at(&[2.0]).solve(sense).is_none());
        let err = match m.walk(sense, &[2.0]) {
            Ok((x, segments)) => panic!("{sense}: returned {x:?}, {segments:?}"),
            Err(e) => e,
        };
        let says = "no point satisfies every bound past fraction 0.7";
        assert!(err.contains(says), "{sense}: {err}");
    }
}

#[test]
fn a_target_the_equalities_alone_rule_out_is_an_error() {
    // The two rows add up to 4 x2 = 1/2 + 4t, which is over 4 at t = 7/8.
    let m = Model {
        h: diag(&[1.0, 1.0, 1.0, 2.0]),
        c: vec![0.0, 1.0, 2.0, -2.0],
        a: owned(&[&[1.0, 1.0, 2.0, -2.0], &[-1.0, -1.0, 2.0, 2.0]]),
        b: vec![0.0, 0.5],
        g: vec![],
        cap: vec![],
        lb: vec![-1.0, -INF, -1.0, -INF],
        ub: vec![1.0; 4],
    };
    for sense in SENSES {
        let err = m.walk(sense, &[3.0, 1.0]).expect_err("out of reach");
        let says = "no point satisfies every bound past fraction 0.875";
        assert!(err.contains(says), "{sense}: {err}");
    }
}

#[test]
fn a_bound_comes_back_at_the_corner_it_left() {
    // At t = 3/4 the row and the bounds of x0, x1 and x3 all meet, two
    // more than there is room for. The row leaves for the bound of x3,
    // that of x1 for that of x0, and that of x0 for the row, which is back
    // at the fraction it left at.
    let m = Model {
        h: diag(&[1.0, 1.0, 2.0, 1.0]),
        c: vec![1.0, 1.0, -2.0, -2.0],
        a: owned(&[&[2.0, -2.0, 1.0, 0.0], &[0.0, 1.0, 1.0, 2.0]]),
        b: vec![0.0, -0.5],
        g: owned(&[&[-2.0, 1.0, 0.0, 0.0]]),
        cap: vec![1.0],
        lb: vec![-1.0; 4],
        ub: vec![1.0, INF, INF, 1.0],
    };
    for sense in SENSES {
        let (x, segments) = m.walk(sense, &[1.0, 3.0]).expect("feasible");
        let want = [-6.0 / 7.0, -31.0 / 42.0, 26.0 / 21.0, 1.0];
        assert!(distance(&x, &want) < 1e-6, "{sense}: {x:?}, {segments:?}");
    }
}

#[test]
fn a_fixed_variable_is_at_one_of_its_bounds() {
    // x0 = 1/2, kept as two bounds. Where they are 2e-8 apart the far one
    // is not what holds it, though its multiplier is over its slack as
    // well. Where they are equal both hold it.
    let m = Model {
        h: diag(&[2.0, 1.0, 2.0]),
        c: vec![-2.0, 2.0, 0.0],
        a: owned(&[&[2.0, -1.0, 1.0], &[-1.0, 2.0, 0.0]]),
        b: vec![1.0, -0.5],
        g: owned(&[&[0.0, 2.0, -2.0]]),
        cap: vec![1.0],
        lb: vec![0.5, -1.0, -1.0],
        ub: vec![0.5, INF, INF],
    };
    for (sense, relaxed) in SENSES.into_iter().flat_map(|s| [(s, 1e-8), (s, 0.0)]) {
        let (s, _) = m.solve_with(sense, Some(relaxed)).expect("the base solve");
        let (x, segments) = walked(&s, &m.pins(), &[3.0, 3.0]).expect("feasible");
        assert!(distance(&x, &[0.5, 1.5, 4.5]) < 1e-6, "{x:?}, {segments:?}");
    }
}

/// `min 1/2 x'Hx + c'x` over one equality row with every variable in
/// [-1, 1] but `fixed`, which is 1/2.
fn one_row(h: &[Number], c: &[Number], a: &[Number], b: Number, fixed: usize) -> Model {
    let side = |s: Number| (0..h.len()).map(move |i| if i == fixed { 0.5 } else { s });
    Model {
        h: diag(h),
        c: c.to_vec(),
        a: owned(&[a]),
        b: vec![b],
        g: vec![],
        cap: vec![],
        lb: side(-1.0).collect(),
        ub: side(1.0).collect(),
    }
}

#[test]
fn a_fixed_variable_stays_where_it_is_under_a_large_objective_factor() {
    // The objective's factor scales the forces and not the barrier, so the
    // two bounds of a fixed variable give way by more than the box check
    // lets pass, or carry a force that is over the one the far of them can.
    let models = [
        // x2 = 1/2 and x0 = -1/2 b - 1/4 down to its bound.
        (
            one_row(
                &[1.0, 2.0, 2.0],
                &[-2.0, -1.0, -2.0],
                &[-2.0, 0.0, -1.0],
                -0.5,
                2,
            ),
            vec![2.0],
            vec![-1.0, 0.5, 0.5],
        ),
        // x0 = 1/2 and x2 = b - 1 up to its bound.
        (
            one_row(
                &[2.0, 1.0, 2.0],
                &[1.0, 0.0, -2.0],
                &[2.0, 0.0, 1.0],
                1.0,
                0,
            ),
            vec![1.0],
            vec![0.5, 0.0, 1.0],
        ),
        // x0 = 1/2, and the target is the one point x1 + |x3| = b - 1/2
        // has in the box.
        (
            one_row(
                &[1.0, 1.0, 2.0, 2.0],
                &[-1.0, -2.0, 0.0, 2.0],
                &[1.0, 1.0, 0.0, -1.0],
                0.5,
                0,
            ),
            vec![2.0],
            vec![0.5, 1.0, 0.0, -1.0],
        ),
        // x2 = 1/2 and x0 = b - 1/2, with no limit on the way.
        (
            Model {
                ub: vec![INF, 1.0, 0.5],
                lb: vec![-1.0, -INF, 0.5],
                ..one_row(&[2.0; 3], &[-2.0, 0.0, -2.0], &[1.0, 0.0, 1.0], 1.0, 2)
            },
            vec![2.0],
            vec![2.5, 0.0, 0.5],
        ),
    ];
    for (k, (m, db, want)) in models.iter().enumerate() {
        for factor in [
            1.0, -1.0, 20.0, -20.0, 300.0, -300.0, 500.0, -500.0, 5e3, -5e3,
        ] {
            for relaxed in [1e-8, 0.0] {
                let (s, _) = m.solve_with(factor, Some(relaxed)).expect("the base solve");
                let (x, segments) = walked(&s, &m.pins(), db)
                    .unwrap_or_else(|e| panic!("model {k}, {factor}, {relaxed}: {e}"));
                assert!(
                    distance(&x, want) < 1e-6,
                    "model {k}, {factor}, {relaxed}: {x:?}, {segments:?}"
                );
            }
        }
    }
}

#[test]
fn a_bound_passed_within_the_margin_does_not_hide_the_next_one() {
    // -x0 - 2 x2 - x3 = -1 - 3t with x0 = 1/2. x2 and x3 are both full at
    // t = 5/6.
    let m = one_row(
        &[2.0, 2.0, 1.0, 2.0],
        &[0.0, -1.0, -2.0, 1.0],
        &[-1.0, 0.0, -2.0, -1.0],
        -1.0,
        0,
    );
    for factor in [1.0, -1.0, 500.0, -500.0] {
        for relaxed in [1e-8, 0.0] {
            let (s, _) = m.solve_with(factor, Some(relaxed)).expect("the base solve");
            let says = "no point satisfies every bound past fraction 0.8333";
            match walked(&s, &m.pins(), &[-3.0]) {
                Err(e) if e.contains(says) => {}
                got => panic!("{factor}, {relaxed}: {got:?}"),
            }
        }
    }
}

#[test]
fn a_target_on_the_last_corner_is_reached() {
    walks_to(&fill_in_order(1.5), &[1.5], &[1.0; 3]);
}

#[test]
fn a_variable_the_equalities_decide_takes_a_force() {
    // Two equality rows decide x0 and x1. A force on either moves nothing
    // in x, so the back-solve's answer there is zero, and it is an answer.
    let m = Model {
        h: diag(&[2.0, 2.0, 1.0]),
        c: vec![-2.0, -1.0, 0.0],
        a: owned(&[&[-1.0, -2.0, 0.0], &[1.0, -1.0, 0.0]]),
        b: vec![1.0, -0.5],
        g: vec![],
        cap: vec![],
        lb: vec![-1.0; 3],
        ub: vec![INF, 1.0, 1.0],
    };
    walks_to(&m, &[-1.0, 0.0], &[-1.0 / 3.0, 1.0 / 6.0, 0.0]);
    for sense in SENSES {
        let s = m.solve(sense).expect("the base solve");
        let dim = s.kkt_dim().expect("converged");
        for i in 0..3 {
            let (mut force, mut out) = (vec![0.0; dim], vec![0.0; dim]);
            force[i] = 1.0;
            s.kkt_solve(&force, &mut out)
                .unwrap_or_else(|e| panic!("{sense}: force on x{i}: {e:?}"));
            let moves = if i == 2 { sense } else { 0.0 };
            assert!((out[i] - moves).abs() < 1e-7, "{sense}: x{i} {}", out[i]);
        }
    }
}

#[test]
fn the_bounded_step_and_the_corrector_read_a_maximized_models_multipliers() {
    // b = 1.5 + 0.4 changes no bound: x1 takes all of it. Each bound in
    // place has a multiplier of order one and none of them may leave.
    let (m, want) = (fill_in_order(1.5), [1.0, 0.9, 0.0]);
    for sense in SENSES {
        let s = m.solve(sense).expect("the base solve");
        let (x, pins, db) = (x_of(&s), m.pins(), [0.4]);
        let (dx, pinned, _) = s.parametric_step_bounded(&pins, &db, 16, None).unwrap();
        assert!(distance(&plus(&x, &dx), &want) < 1e-6, "{sense}: {dx:?}");
        assert!(pinned.is_empty(), "{sense}: {pinned:?}");
        let step = s.parametric_step_full(&pins, &db).unwrap();
        let (dx, report) = s.correct_step(&pins, &db, &step, 12).unwrap();
        let (dx, tail) = dx.split_at(3);
        assert!(distance(&plus(&x, dx), &want) < 1e-6, "{sense}: {report:?}");
        assert!(tail.iter().all(|v| v.is_finite()));
    }
}

/// Rank of `m`, by elimination.
fn rank(mut m: Vec<Vec<Number>>) -> usize {
    let cols = m.first().map_or(0, Vec::len);
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..m.len()).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs())) else {
            break;
        };
        if m[p][c].abs() < 1e-9 {
            continue;
        }
        m.swap(r, p);
        for i in r + 1..m.len() {
            let f = m[i][c] / m[r][c];
            for k in c..cols {
                m[i][k] -= f * m[r][k];
            }
        }
        r += 1;
    }
    r
}

/// Whether the base point has one active set: no bound on a kink, and
/// multipliers that are unique.
fn one_active_set(m: &Model, x: &[Number], multipliers: &Multipliers) -> bool {
    let [z_l, z_u, lambda] = &*multipliers.borrow();
    let n = m.c.len();
    let mut normals: Vec<Vec<Number>> = m.a.clone();
    let mut kink = false;
    let mut side = |slack: Number, z: Number, normal: Vec<Number>| {
        kink |= slack.abs().max(z.abs()) < 1e-3;
        if z.abs() > 1e-3 {
            normals.push(normal);
        }
    };
    for j in 0..n {
        let unit: Vec<Number> = (0..n).map(|i| f64::from(i == j)).collect();
        if m.lb[j] == m.ub[j] {
            side(0.0, 1.0, unit);
            continue;
        }
        side(x[j] - m.lb[j], z_l[j], unit.clone());
        side(m.ub[j] - x[j], z_u[j], unit);
    }
    for (i, r) in m.g.iter().enumerate() {
        let slack = m.cap[i] - dot(r, x);
        side(slack, lambda[m.a.len() + i], r.clone());
    }
    let held = normals.len();
    !kink && rank(normals) == held
}

/// The walk over random models with small integer data, which put
/// breakpoints on top of each other and targets exactly on a bound.
#[test]
fn random_targets_end_at_the_resolve_or_are_infeasible() {
    let mut state = 20270101_u64;
    let mut pick = |lo: i64, hi: i64| {
        // splitmix64
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (lo + (z % (hi - lo + 1) as u64) as i64) as Number
    };
    let (mut reached, mut infeasible, mut exchanged) = ([0; 2], [0; 2], 0);
    let mut wrong = Vec::new();
    for k in 0..COUNT {
        let n = pick(2, 4) as usize;
        let me = pick(1, n.min(3) as i64 - 1) as usize;
        let mi = pick(0, 1) as usize;
        let fixed = (pick(0, 3) == 0.0 && n > 2).then(|| pick(0, n as i64 - 1) as usize);
        // A large factor makes the bounds held stiff ones.
        let sense = SENSES[k % 2] * [1.0, 20.0, 500.0][k % 3];
        let mut vec = |len: usize, lo, hi| (0..len).map(|_| pick(lo, hi)).collect::<Vec<_>>();
        let mut m = Model {
            h: diag(&vec(n, 1, 2)),
            c: vec(n, -2, 2),
            a: (0..me).map(|_| vec(n, -2, 2)).collect(),
            b: vec(me, -2, 2).iter().map(|b| b / 2.0).collect(),
            g: (0..mi).map(|_| vec(n, -2, 2)).collect(),
            cap: vec![1.0; mi],
            lb: vec(n, 0, 3)
                .iter()
                .map(|&s| if s < 3.0 { -1.0 } else { -INF })
                .collect(),
            ub: vec(n, 0, 3)
                .iter()
                .map(|&s| if s < 3.0 { 1.0 } else { INF })
                .collect(),
        };
        let relaxed = fixed.map(|j| {
            (m.lb[j], m.ub[j]) = (0.5, 0.5);
            [1e-8, 0.0][k / 6 % 2]
        });
        let db = vec(me, -3, 3);
        let Some((base, multipliers)) = m.solve_with(sense, relaxed) else {
            continue;
        };
        if !one_active_set(&m, &x_of(&base), &multipliers) {
            continue;
        }
        let goal = m.at(&db);
        let target = goal.solve_with(sense, relaxed).map(|(s, _)| x_of(&s));
        let got = walked(&base, &m.pins(), &db);
        match (&got, &target) {
            // The objective is strictly convex, so a feasible point no
            // worse than the re-solve is the optimum. Where a bound of it
            // has no multiplier the re-solve itself stops 1e-4 short.
            (Ok((x, segments)), Some(want))
                if goal.outside(x) < 1e-7 && goal.objective(x) < goal.objective(want) + 1e-8 =>
            {
                reached[k % 2] += 1;
                let mut pairs = segments.windows(2);
                exchanged +=
                    usize::from(pairs.any(|w| w[0].at == w[1].at && !w[0].pinned && w[1].pinned));
            }
            (Err(e), None) if e.contains("no point satisfies every bound") => {
                infeasible[k % 2] += 1;
            }
            // A target that leaves one point has no interior, and the
            // re-solve can fail on it.
            (Ok((x, _)), None) if goal.outside(x) < 1e-7 => {}
            _ => wrong.push(format!(
                "model {k}, sense {sense}: H {:?} c {:?} A {:?} b {:?} G {:?} box {:?} {:?} \
                 db {db:?}: {got:?}, want {target:?}",
                m.h, m.c, m.a, m.b, m.g, m.lb, m.ub
            )),
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(8)].join("\n")
    );
    // Each outcome is one the sweep is here for.
    assert!(
        reached.iter().all(|&r| r > 50) && infeasible.iter().all(|&r| r > 10) && exchanged > 5,
        "{reached:?} {infeasible:?} {exchanged}"
    );
}

/// Models the sweep draws.
const COUNT: usize = 1000;
