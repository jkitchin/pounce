//! gh#1291 item 3 — POUNCE can run several interior-point trajectories inside
//! one `optimize_tnlp` call (the `mu_strategy_fallback` re-solve, the
//! second-opinion ladder, `dual_divergence_retry`, the scale audit's
//! re-solve), each one restarting the algorithm through the same TNLP. Upstream
//! Ipopt runs one. Before the fix a TNLP could not tell that a new trajectory
//! had started, and getting upstream's one-trajectory behaviour took three
//! options, none documented as the parity setting.
//!
//! Pinned here, on a solve capped by `max_iter` so that the default-on
//! `mu_strategy_fallback` re-solves it:
//!
//! * `pounce_nlp::trajectory::current()` reads `0` in every callback of the
//!   first trajectory and `1` in every callback of the re-solve, and the
//!   re-solve's first intermediate callback is its iteration 0;
//! * `second_opinion=single-trajectory` runs exactly one trajectory, and an
//!   explicit `mu_strategy_fallback=yes` still overrides it;
//! * a second `optimize_tnlp` on the same application counts from 0 again.
use pounce_algorithm::application::IpoptApplication;
use pounce_common::types::Number;
use pounce_nlp::return_codes::ApplicationReturnStatus;
use pounce_nlp::tnlp::{
    BoundsInfo, IndexStyle, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest,
    StartingPoint, TNLP,
};
use std::cell::RefCell;
use std::rc::Rc;

/// `min (x0 - 1)^4 + exp(x1) - 2 x1  s.t.  x0^2 + x1^2 <= 4`. Not a QP, so it
/// stays on the interior-point arm.
#[derive(Default)]
struct Recorder {
    /// `trajectory::current()` at every `eval_f`.
    eval_f: Vec<i32>,
    /// `(trajectory, iter)` at every intermediate callback.
    callbacks: Vec<(i32, i32)>,
}

impl TNLP for Recorder {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        Some(NlpInfo {
            n: 2,
            m: 1,
            nnz_jac_g: 2,
            nnz_h_lag: 2,
            index_style: IndexStyle::C,
        })
    }
    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        b.x_l.fill(-2.0e19);
        b.x_u.fill(2.0e19);
        b.g_l[0] = -2.0e19;
        b.g_u[0] = 4.0;
        true
    }
    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        sp.x.copy_from_slice(&[-1.5, 1.0]);
        true
    }
    fn eval_f(&mut self, x: &[Number], _n: bool) -> Option<Number> {
        self.eval_f.push(pounce_nlp::trajectory::current());
        Some((x[0] - 1.0).powi(4) + x[1].exp() - 2.0 * x[1])
    }
    fn eval_grad_f(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        g[0] = 4.0 * (x[0] - 1.0).powi(3);
        g[1] = x[1].exp() - 2.0;
        true
    }
    fn eval_g(&mut self, x: &[Number], _n: bool, g: &mut [Number]) -> bool {
        g[0] = x[0] * x[0] + x[1] * x[1];
        true
    }
    fn eval_jac_g(&mut self, x: Option<&[Number]>, _n: bool, m: SparsityRequest<'_>) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 0]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                values.copy_from_slice(&[2.0 * x[0], 2.0 * x[1]]);
            }
        }
        true
    }
    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        _n: bool,
        obj: Number,
        l: Option<&[Number]>,
        _nl: bool,
        m: SparsityRequest<'_>,
    ) -> bool {
        match m {
            SparsityRequest::Structure { irow, jcol } => {
                irow.copy_from_slice(&[0, 1]);
                jcol.copy_from_slice(&[0, 1]);
            }
            SparsityRequest::Values { values } => {
                let x = x.unwrap();
                let lam = l.map_or(0.0, |l| l[0]);
                values[0] = obj * 12.0 * (x[0] - 1.0).powi(2) + 2.0 * lam;
                values[1] = obj * x[1].exp() + 2.0 * lam;
            }
        }
        true
    }
    fn intermediate_callback(&mut self, st: IterStats, _d: &IpoptData, _q: &IpoptCq) -> bool {
        self.callbacks
            .push((pounce_nlp::trajectory::current(), st.iter));
        true
    }
    fn finalize_solution(&mut self, _s: Solution<'_>, _d: &IpoptData, _q: &IpoptCq) {}
}

fn solve(app: &mut IpoptApplication) -> (ApplicationReturnStatus, Recorder) {
    let rec = Rc::new(RefCell::new(Recorder::default()));
    let status = app.optimize_tnlp(Rc::clone(&rec) as Rc<RefCell<dyn TNLP>>);
    let out = std::mem::take(&mut *rec.borrow_mut());
    (status, out)
}

fn capped_app(extra: &[(&str, &str)]) -> IpoptApplication {
    let mut app = IpoptApplication::new();
    app.initialize().unwrap();
    let o = app.options_mut();
    o.set_integer_value("max_iter", 3, true, false).unwrap();
    o.set_integer_value("print_level", 0, true, false).unwrap();
    for (k, v) in extra {
        o.set_string_value(k, v, true, false).unwrap();
    }
    app
}

fn distinct(v: &[i32]) -> Vec<i32> {
    let mut d = v.to_vec();
    d.dedup();
    d
}

#[test]
fn a_re_solve_is_visible_as_a_new_trajectory() {
    let mut app = capped_app(&[]);
    let (status, rec) = solve(&mut app);
    assert!(
        app.statistics().mu_strategy_fallback.is_some(),
        "the capped solve must reach the mu_strategy_fallback re-solve ({status:?})"
    );
    // Monotone in time: every trajectory-0 evaluation precedes every
    // trajectory-1 one.
    assert_eq!(distinct(&rec.eval_f), vec![0, 1], "{:?}", rec.eval_f);
    assert_eq!(
        distinct(&rec.callbacks.iter().map(|c| c.0).collect::<Vec<_>>()),
        vec![0, 1]
    );
    // The re-solve restarts the algorithm: its first callback is iteration 0.
    let first_of_retry = rec.callbacks.iter().find(|c| c.0 == 1).unwrap();
    assert_eq!(first_of_retry.1, 0, "{:?}", rec.callbacks);

    // A new run on the same application counts from 0 again.
    let (_, rec2) = solve(&mut app);
    assert_eq!(rec2.eval_f.first(), Some(&0));
    assert_eq!(rec2.callbacks.first().map(|c| c.0), Some(0));
}

#[test]
fn single_trajectory_runs_one_trajectory() {
    let mut app = capped_app(&[("second_opinion", "single-trajectory")]);
    let (status, rec) = solve(&mut app);
    assert_eq!(status, ApplicationReturnStatus::MaximumIterationsExceeded);
    assert!(app.statistics().mu_strategy_fallback.is_none());
    assert_eq!(distinct(&rec.eval_f), vec![0]);
    assert!(rec.callbacks.iter().all(|c| c.0 == 0));
    assert_eq!(rec.callbacks.last().map(|c| c.1), Some(3));
}

#[test]
fn an_explicit_re_solve_still_runs_under_single_trajectory() {
    let mut app = capped_app(&[
        ("second_opinion", "single-trajectory"),
        ("mu_strategy_fallback", "yes"),
    ]);
    let (_, rec) = solve(&mut app);
    assert!(app.statistics().mu_strategy_fallback.is_some());
    assert_eq!(distinct(&rec.eval_f), vec![0, 1]);
}
