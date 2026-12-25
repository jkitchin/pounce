//! # pounce-acopf: a specialized AC optimal power flow solver
//!
//! Solves the polar AC optimal power flow problem with an interior point
//! method built for it: everything but four unknowns per bus is eliminated by
//! formula, and what is left is factored in 4x4 blocks on the network's graph
//! ([`block_ldl`]).
//!
//! The specialized engine is fast and fragile, so it is never the last word:
//!
//! 1. it runs, and gives up if it does not converge;
//! 2. its answer is measured against the original network by [`residuals`],
//!    which shares no convergence test with it;
//! 3. if it has no answer, or not a good enough one, POUNCE solves the same
//!    problem, and that answer is measured the same way.
//!
//! ```
//! use pounce_acopf::{Engine, Network, Options, solve};
//!
//! # let text = include_str!("../tests/data/pglib_opf_case5_pjm.m");
//! let net = Network::from_matpower("case5", text)?;
//! let report = solve(&net, &Options::default())?;
//! assert!(report.solved);
//! assert_eq!(report.engine, Some(Engine::Specialized));
//! assert!((report.cost - 17551.89).abs() < 0.1);
//! # Ok::<(), pounce_acopf::CaseError>(())
//! ```
//!
//! Many similar networks go faster from each other's solutions: set
//! [`Options::start`].
//!
//! Both engines find local solutions; neither proves infeasibility.

pub mod block_ldl;
mod ipm;
mod network;
mod nlp;
mod solution;

pub use network::{Branch, Bus, Case, CaseError, Generator, Network};
pub use solution::{Point, Residuals, residuals};

use pounce_rs::ApplicationReturnStatus;
use std::time::Instant;

/// Which solver an answer came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Specialized,
    Pounce,
}

/// Which engines to use, and what an answer has to satisfy.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Options {
    /// Engines to try, in order.
    pub engines: Vec<Engine>,
    /// Largest [`Residuals::primal`] accepted.
    pub primal_tol: f64,
    /// Largest [`Residuals::dual`] accepted.
    pub dual_tol: f64,
    /// Start the specialized engine here: the solution of a similar network
    /// with as many buses, generators and branches in the same order. If that
    /// run fails, the flat start follows. An unsolved report's point is empty
    /// and is refused.
    pub start: Option<Point>,
    /// Solve on this many threads of its own, instead of rayon's current pool.
    /// To solve many networks at once, call [`solve`] from as many threads
    /// as there are cores, with 1 here: that does more per second than one
    /// network at a time on all cores. At least 1.
    pub threads: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            engines: vec![Engine::Specialized, Engine::Pounce],
            primal_tol: 1e-5,
            dual_tol: 1e-3,
            start: None,
            threads: None,
        }
    }
}

/// One run of one engine.
#[derive(Debug, Clone)]
pub struct Attempt {
    pub engine: Engine,
    /// Whether it started from [`Options::start`].
    pub warm: bool,
    /// What happened, in words.
    pub outcome: String,
    pub iterations: usize,
    pub seconds: f64,
    /// Of the point the run ended at, when it has one.
    pub residuals: Option<Residuals>,
}

/// The result of [`solve`].
#[derive(Debug, Clone)]
pub struct Report {
    /// Whether an answer passed the check. When `false`, `point` is empty.
    pub solved: bool,
    pub engine: Option<Engine>,
    /// Generation cost, in the case file's cost unit per hour.
    pub cost: f64,
    pub point: Point,
    /// Every run, including those that failed.
    pub attempts: Vec<Attempt>,
    /// Wall time of the whole call.
    pub seconds: f64,
}

fn claims_success(status: ApplicationReturnStatus) -> bool {
    use ApplicationReturnStatus::{SolveSucceeded, SolvedToAcceptableLevel};
    matches!(status, SolveSucceeded | SolvedToAcceptableLevel)
}

/// Solve `net`. An unsolved network is not an error: see [`Report::solved`].
pub fn solve(net: &Network, options: &Options) -> Result<Report, CaseError> {
    if let Some(threads) = options.threads {
        // Without threads to spare, the caller's pool still gives the answer.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1));
        if let Ok(pool) = pool.build() {
            return pool.install(|| run(net, options));
        }
    }
    run(net, options)
}

fn run(net: &Network, options: &Options) -> Result<Report, CaseError> {
    net.validate()?;
    if let Some(p) = &options.start {
        p.validate(net)?;
    }
    let start = Instant::now();
    let mut attempts = Vec::new();
    let mut accepted = None;
    // Record a run; keep its point if it passes.
    let mut judge = |(engine, warm),
                     outcome: String,
                     claims: bool,
                     iterations,
                     clock: Instant,
                     point: Option<Point>| {
        let found = point.as_ref().map(|p| residuals(net, p));
        let good = found.is_some_and(|r| r.within(options.primal_tol, options.dual_tol));
        attempts.push(Attempt {
            engine,
            warm,
            outcome: if claims && !good {
                format!("{outcome}, but fails the check")
            } else {
                outcome
            },
            iterations,
            seconds: clock.elapsed().as_secs_f64(),
            residuals: found,
        });
        if good {
            accepted = point.map(|p| (engine, p));
        }
        good
    };
    let runs = options.engines.iter().flat_map(|&engine| {
        let start = options.start.as_ref();
        let warm = start.filter(|_| engine == Engine::Specialized);
        warm.map(|p| (engine, Some(p)))
            .into_iter()
            .chain([(engine, None)])
    });
    for (engine, start) in runs {
        let run = (engine, start.is_some());
        match engine {
            Engine::Specialized => {
                let clock = Instant::now();
                let ipm::Run { iterations, result } = ipm::run(net, start);
                let claims = result.is_ok();
                let (outcome, point) = match result {
                    Ok(p) => ("converged".to_string(), Some(p)),
                    Err(why) => (why, None),
                };
                if judge(run, outcome, claims, iterations, clock, point) {
                    break;
                }
            }
            Engine::Pounce => {
                let clock = Instant::now();
                let (outcome, claims, iterations, point) = match nlp::solve(net) {
                    Ok((status, it, point)) => (
                        format!("{status:?}"),
                        claims_success(status),
                        it.max(0) as usize,
                        point,
                    ),
                    Err(why) => (why, false, 0, None),
                };
                if judge(run, outcome, claims, iterations, clock, point) {
                    break;
                }
            }
        }
    }
    let (engine, point) = accepted.map_or((None, Point::default()), |(e, p)| (Some(e), p));
    Ok(Report {
        solved: engine.is_some(),
        engine,
        cost: if engine.is_some() {
            net.cost(&point.pg)
        } else {
            f64::NAN
        },
        point,
        attempts,
        seconds: start.elapsed().as_secs_f64(),
    })
}
