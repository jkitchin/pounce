//! `pounce.solve-report/v1` JSON types.
//!
//! Schema-compatible with the writer in
//! `crates/pounce-cli/src/solve_report.rs`. Re-defined here (rather than
//! imported) so this crate does not pull in the algorithm/CLI stack —
//! it should compile cleanly to `wasm32-unknown-unknown` for the
//! VS Code webview shell.
//!
//! Drift handling:
//!
//! * **New writer fields**: silently ignored (serde's default
//!   behaviour for unknown JSON keys is to drop them).
//! * **Renamed or removed writer fields**: hard-fails with serde's
//!   "missing field" error during deserialization, unless the field
//!   here is marked `#[serde(default)]`. Additive fields like the
//!   `restoration_*` counters carry the attribute so old reports
//!   written before they existed still load.
//! * **Schema version bump**: caught up front by the schema-tag check
//!   in [`SolveReport::from_json_slice`] before any field-level
//!   deserialization runs.
//!
//! When extending the writer with a non-additive change, bump the
//! `schema` tag (`pounce.solve-report/v2`) and add a new branch here.

use serde::{Deserialize, Serialize};

/// JSON `schema` tag this crate understands. A report carrying any
/// other value is rejected by [`SolveReport::from_json_slice`].
pub const SOLVE_REPORT_SCHEMA: &str = "pounce.solve-report/v1";

#[derive(Debug)]
pub enum Error {
    /// JSON did not parse.
    Json(serde_json::Error),
    /// The top-level `schema` tag was not [`SOLVE_REPORT_SCHEMA`].
    SchemaMismatch { found: String },
    /// A requested iteration index was out of range.
    IterOutOfRange { k: usize, n: usize },
    /// The report carried no per-iteration history (writer ran at
    /// `--json-detail summary`).
    NoIterations,
    /// A binary iter-dump file was malformed (truncated, bad magic,
    /// unsupported version).
    IterDump(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(e) => write!(f, "invalid JSON: {e}"),
            Self::SchemaMismatch { found } => write!(
                f,
                "unexpected schema {found:?} (expected {SOLVE_REPORT_SCHEMA:?})",
            ),
            Self::IterOutOfRange { k, n } => {
                write!(f, "iter {k} out of range; report has {n} iterations")
            }
            Self::NoIterations => write!(
                f,
                "report has no iteration history (rerun with --json-detail full)",
            ),
            Self::IterDump(msg) => write!(f, "iter-dump parse error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveReport {
    pub schema: String,
    pub fair_metadata: FairMetadata,
    pub problem: ProblemInfo,
    pub solution: SolutionInfo,
    pub statistics: StatisticsInfo,
    #[serde(default)]
    pub iterations: Vec<IterRecord>,
    /// Aggregate linear-solver post-mortem (factor counts, fill ratio,
    /// extremal pivots, final inertia). Added in pounce#?? — older
    /// reports loaded with `#[serde(default)] = None`.
    #[serde(default)]
    pub linear_solver: Option<LinearSolverSummaryInfo>,
    /// What the complementarity driver did, for a model with declared
    /// pairs; `None` for every other model and on older reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complementarity: Option<ComplementarityReport>,
}

/// The fields of the report's `complementarity` block that the analyses
/// read. Every field defaults, so a block written by an older or newer
/// solver still parses: this mirror is a reader, not the schema (that is
/// `pounce_solve_report::ComplementarityInfo`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComplementarityReport {
    #[serde(default)]
    pub strategy: String,
    #[serde(default)]
    pub accepted_by: Option<String>,
    #[serde(default)]
    pub fallback: Option<String>,
    /// `answer`, `weak_fallback`, `feasible_uncertified` or `verdict`.
    #[serde(default)]
    pub reported: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub solves: Vec<ComplementaritySolve>,
    #[serde(default)]
    pub total_iterations: usize,
    #[serde(default)]
    pub max_abs_product: Option<f64>,
    #[serde(default)]
    pub certificate: Option<ComplementarityCertificate>,
    #[serde(default)]
    pub natural_residual: Option<f64>,
    #[serde(default)]
    pub polish: Option<ComplementarityPolish>,
    /// The `natural_residual` above which the driver runs the branch
    /// re-solve (`10·tol`); `None` on reports written before the field.
    #[serde(default)]
    pub polish_threshold: Option<f64>,
    #[serde(default)]
    pub escapes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComplementaritySolve {
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub tau: Option<f64>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub iterations: usize,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub objective: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComplementarityCertificate {
    /// `S`, `W`, `none` or `not_searched`.
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub n_pairs: usize,
    #[serde(default)]
    pub n_biactive: usize,
    #[serde(default)]
    pub feasible: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComplementarityPolish {
    #[serde(default)]
    pub taken: bool,
    #[serde(default)]
    pub residual_before: Option<f64>,
    #[serde(default)]
    pub residual_after: Option<f64>,
    #[serde(default)]
    pub reason: Option<String>,
}

impl SolveReport {
    /// Parse a JSON report from bytes. Validates the schema tag *first*
    /// (before full struct deserialization) so a mismatched version
    /// surfaces as [`Error::SchemaMismatch`] rather than a confusing
    /// "missing field" JSON error.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, Error> {
        #[derive(Deserialize)]
        struct SchemaProbe {
            schema: Option<String>,
        }
        let probe: SchemaProbe = serde_json::from_slice(bytes)?;
        let found = probe.schema.unwrap_or_default();
        if found != SOLVE_REPORT_SCHEMA {
            return Err(Error::SchemaMismatch { found });
        }
        Ok(serde_json::from_slice(bytes)?)
    }

    /// Parse a JSON report from a `&str`. Convenience wrapper.
    pub fn from_json_str(s: &str) -> Result<Self, Error> {
        Self::from_json_slice(s.as_bytes())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FairMetadata {
    pub result_id: String,
    pub created_at_iso: String,
    pub created_at_unix_nanos: i128,
    pub elapsed_seconds: f64,
    pub solver: SolverIdentity,
    pub license: String,
    pub input: InputDescriptor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolverIdentity {
    pub name: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    pub target_triple: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum InputDescriptor {
    NlFile {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size_bytes: Option<u64>,
    },
    /// A Conic Benchmark Format (`.cbf`) instance — e.g. a CBLIB problem
    /// solved through the convex conic driver. Mirrors the writer's
    /// `pounce_solve_report::InputDescriptor::CbfFile` (`"kind": "cbf-file"`);
    /// omitting it made serde reject the entire report.
    CbfFile {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size_bytes: Option<u64>,
    },
    Builtin {
        name: String,
    },
    TnlpDirect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemInfo {
    pub n_variables: i32,
    pub n_constraints: i32,
    pub n_objectives: i32,
    pub minimize: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nnz_jac_g: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nnz_h_lag: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolutionInfo {
    /// Status string verbatim from
    /// `pounce_nlp::return_codes::ApplicationReturnStatus` — we keep it
    /// untyped here to avoid pulling in the nlp crate; consumers compare
    /// against known tags (`"SolveSucceeded"`, `"MaximumIterationsExceeded"`,
    /// etc.).
    pub status: String,
    pub solve_result_num: i32,
    pub objective: f64,
    #[serde(default)]
    pub x: Vec<f64>,
    #[serde(default)]
    pub lambda: Vec<f64>,
    #[serde(default)]
    pub suffixes: Vec<SolutionSuffix>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolutionSuffix {
    pub name: String,
    pub target: String,
    pub kind: String,
    #[serde(default)]
    pub values: Vec<f64>,
    #[serde(default)]
    pub int_values: Vec<i32>,
}

/// NaN, for a residual slot that was never filled in.
fn uncomputed() -> f64 {
    f64::NAN
}

/// Accept `null` for a residual the solve never computed.
///
/// The writer defaults these to NaN when the convergence check never ran, and
/// `serde_json` renders a non-finite float as `null`. Mirrors the same helper
/// in `pounce-solve-report`; kept local because this crate is deliberately
/// dependency-light and WASM-clean.
fn null_as_nan<'de, D>(de: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(de)?.unwrap_or_else(uncomputed))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatisticsInfo {
    pub iteration_count: i32,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_objective: f64,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_scaled_objective: f64,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_dual_inf: f64,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_constr_viol: f64,
    /// Primal violation against the model **as declared**, before the convex
    /// arm's `bound_relax_factor` widening (gh #744/#745). `final_constr_viol`
    /// measures the widened model the solver was handed — the right model for
    /// the convergence test, the wrong one to read as the caller's own
    /// feasibility. Reported on every NLP-arm solve, widened or not (gh#987:
    /// it is no longer `NaN` as a "no widening" signal — compare it with
    /// `final_constr_viol` instead); `NaN` only when the path does not compute
    /// it. Under `l1_exact_penalty_barrier` it is the caller's own rows, not
    /// the wrapper's augmented ones. Additive: readers of
    /// `pounce.solve-report/v1` that predate it are unaffected.
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_declared_constr_viol: f64,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_compl: f64,
    #[serde(default = "uncomputed", deserialize_with = "null_as_nan")]
    pub final_kkt_error: f64,
    pub num_obj_evals: i32,
    pub num_constr_evals: i32,
    pub num_obj_grad_evals: i32,
    pub num_constr_jac_evals: i32,
    pub num_hess_evals: i32,
    pub total_wallclock_time_secs: f64,
    // Restoration counters were added to the writer in pounce#12 — let
    // older reports written before that load with zeros rather than
    // hard-failing with "missing field".
    #[serde(default)]
    pub restoration_calls: i32,
    #[serde(default)]
    pub restoration_inner_iters: i32,
    #[serde(default)]
    pub restoration_outer_iters: i32,
    #[serde(default)]
    pub restoration_wall_secs: f64,
}

/// Aggregate linear-solver post-mortem mirror — schema-compatible
/// with `pounce_cli::solve_report::LinearSolverSummaryInfo` and
/// ultimately `pounce_linsol::summary::LinearSolverSummary`. Loaded
/// from the report's optional `linear_solver` object. All numeric
/// extremals are `Option` because the backend declines to populate
/// them when no factor has run yet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearSolverSummaryInfo {
    pub solver_name: String,
    /// The `linear_solver` option as requested (gh#990 item 7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested: Option<String>,
    pub n_factors: u64,
    pub n_pattern_reuse: u64,
    pub n_pattern_changes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fill_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_abs_pivot: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs_pivot: Option<f64>,
    /// `(positive, negative, zero)` inertia of the final factorisation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_inertia: Option<(usize, usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_nnz_a: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_nnz_l: Option<usize>,
}

/// One row of per-iteration trajectory; mirrors
/// `pounce_nlp::solve_statistics::IterRecord` field-by-field.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct IterRecord {
    pub iter: i32,
    #[serde(deserialize_with = "null_as_nan")]
    pub objective: f64,
    /// `inf_pr` as the console table prints it.
    #[serde(deserialize_with = "null_as_nan")]
    pub inf_pr: f64,
    /// The internal slack-form primal residual (gh#979). Absent from
    /// reports written before it existed.
    #[serde(default, deserialize_with = "null_as_nan")]
    pub inf_pr_internal: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub inf_du: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub mu: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub d_norm: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub regularization: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub alpha_dual: f64,
    #[serde(deserialize_with = "null_as_nan")]
    pub alpha_primal: f64,
    /// Single-character tag (`f`, `h`, `R`, ...) describing the
    /// alpha-primal column. `'R'` marks the main-phase row that entered
    /// restoration.
    pub alpha_primal_char: char,
    pub ls_trials: i32,
    /// `"main"` or `"restoration"` (an inner restoration row, printed
    /// `r`-suffixed). Absent — and so `"main"` — in reports written
    /// before restoration rows were recorded (gh#979).
    #[serde(default = "default_phase")]
    pub phase: String,
}

fn default_phase() -> String {
    "main".into()
}

impl IterRecord {
    /// Whether this row is an inner restoration-phase iteration.
    pub fn is_restoration(&self) -> bool {
        self.phase == "restoration"
    }
}

#[cfg(test)]
mod iter_record_tests {
    use super::IterRecord;

    /// A row whose `d_norm` was written as `null` (a NaN step norm) loads.
    #[test]
    fn null_float_in_an_iteration_row_reads_as_nan() {
        let text = r#"{"iter":3,"objective":1.0,"inf_pr":0.0,"inf_du":0.0,
            "mu":0.1,"d_norm":null,"regularization":0.0,"alpha_dual":1.0,
            "alpha_primal":null,"alpha_primal_char":"f","ls_trials":1}"#;
        let r: IterRecord = serde_json::from_str(text).expect("deserialize");
        assert!(r.d_norm.is_nan());
        assert!(r.alpha_primal.is_nan());
        assert_eq!(r.phase, "main");
    }
}
