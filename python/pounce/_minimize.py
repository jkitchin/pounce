"""scipy.optimize.minimize-style facade over pounce.Problem.

Thin wrapper that adapts SciPy conventions (functional ``fun``, ``jac``,
``hess``; bound list of ``(lo, hi)`` pairs; constraint dicts with
``'type': 'eq'|'ineq'``) into a cyipopt/pounce-style Problem.

Notes
-----
* When ``jac`` is omitted (or ``False``) we fall back to **central** finite
  differences (step ``eps**(1/3)``) and emit a one-time ``UserWarning`` naming
  the remedies. Central differences have an ``O(h^2)`` truncation error whose
  noise floor sits well below the tight default tolerance, so the solve
  converges cleanly instead of stalling just short of it (gh #123).
  Production callers should still provide an analytic Jacobian (or use the
  autodiff frontends ``pounce.jax`` / ``pounce.torch``).
* When ``jac=True``, ``fun(x, *args)`` must return ``(f, grad)``; the pair is
  cached so each Ipopt iterate triggers only one forward pass.
* When ``hess`` is omitted, or when constraints are present, the solver
  is driven with ``hessian_approximation = limited-memory``.
* Equality / inequality dicts are concatenated into a single ``g(x)``
  with bound vectors ``cl`` / ``cu``. A dict constraint whose ``jac`` returns
  a scipy-sparse matrix declares that matrix's (fixed) COO structure, so a
  genuinely sparse constraint Jacobian stays sparse through to the
  :class:`Problem` API (mirroring cyipopt's detect-by-return-type); a dense or
  absent ``jac`` keeps a fully-dense per-row pattern.
* ``callback`` accepts both scipy signatures (chosen by parameter-name
  introspection): ``callback(intermediate_result=OptimizeResult)`` or
  ``callback(xk)``. Raise ``StopIteration`` to terminate early.
  ``intermediate_result.x`` is read from a cache populated by the
  objective evaluation that precedes Ipopt's intermediate hook.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, HessianUpdateStrategy, LinearConstraint, NonlinearConstraint
from scipy.optimize import OptimizeResult as _ScipyOptimizeResult
from scipy.sparse.linalg import LinearOperator

from ._pounce import Problem
from ._route import (
    _point_cache,
    classify_and_extract,
    classify_and_extract_socp,
    constant_term_hides_structure,
)


class _EmptyMapRepr:
    """Stand-in for an empty nested mapping in ``OptimizeResult.__repr__``.

    scipy's result formatter cannot align a dict with no keys, so an empty
    ``info={}`` is swapped for this object before formatting; its ``repr`` is
    the literal ``{}`` a reader expects to see.
    """

    __slots__ = ()

    def __repr__(self):
        return "{}"


_EMPTY_MAP = _EmptyMapRepr()


class OptimizeResult(_ScipyOptimizeResult):
    """SciPy ``OptimizeResult`` with a pounce back-compat shim.

    pounce nests its solver-specific extras (``solver``, ``problem_class``,
    ``status_msg``, ``residuals``, …) under a single ``info`` mapping rather
    than as top-level keys. Before #97 the result was a bespoke dataclass whose
    ``__getitem__`` fell back to ``info`` so ``res["solver"]`` worked; switching
    to scipy's plain-dict ``OptimizeResult`` would silently break that subscript
    (it would ``KeyError``). This subclass restores the fallback: a key absent at
    the top level is looked up in ``info`` before raising. New code should prefer
    ``res.info[...]`` explicitly; this only preserves the old access pattern.
    """

    def __getitem__(self, key):
        try:
            return super().__getitem__(key)
        except KeyError:
            info = super().get("info")
            if isinstance(info, Mapping) and key in info:
                return info[key]
            raise

    def __repr__(self):
        # scipy's ``OptimizeResult.__repr__`` delegates to ``_dict_formatter``,
        # which recurses into every nested mapping and computes
        # ``max(map(len, d.keys()))`` to align the keys — so it raises
        # ``ValueError: max() arg is an empty sequence`` on any *empty* nested
        # dict. pounce nests solver extras under ``info``, and find_minima
        # records a stub result with ``info={}`` for a seed point accepted
        # without a solve, so a plain ``print(res)`` would crash (gh #340).
        # Render such empties as ``{}`` and defer to scipy for everything else,
        # keeping the output byte-for-byte identical when no dict is empty.
        def _safe(value):
            if isinstance(value, Mapping):
                if not value:
                    return _EMPTY_MAP
                return {k: _safe(v) for k, v in value.items()}
            return value

        safe = _ScipyOptimizeResult((k, _safe(v)) for k, v in self.items())
        return _ScipyOptimizeResult.__repr__(safe)


# Central-difference step. The optimal step for a central difference is
# ``~eps**(1/3)`` (≈6.06e-6), balancing the ``O(h^2)`` truncation error against
# the ``O(eps/h)`` round-off error. Its noise floor (~1e-10) sits well below the
# tight default ``tol=1e-8``, so the gradient is accurate enough for the IPM to
# drive the dual infeasibility under tolerance instead of plateauing on FD noise
# and tripping the tiny-step exit at the true optimum (gh #119 / #123).
_CDIFF_STEP = float(np.finfo(np.float64).eps) ** (1.0 / 3.0)

# Ipopt's default ``acceptable_tol``: the NLP error below which a stalled solve
# is still considered converged "to an acceptable level". Used by the E-path
# success heuristic when the exit status is not itself a success code.
_DEFAULT_ACCEPTABLE_TOL = 1e-6

# Convex-solver status string → scipy-style integer status (0 == success),
# matching the NLP path's convention.
_QP_STATUS_CODE = {
    "optimal": 0,
    "optimal_inaccurate": 1,
    "primal_infeasible": 2,
    "dual_infeasible": 3,
    "iteration_limit": 1,
    # A spent wall-clock budget is the same kind of outcome as a spent
    # iteration budget — the solve stopped early without converging — and scipy
    # spells that 1 for both.
    "time_limit": 1,
    "numerical_failure": 4,
}

# Human-readable message for each convex-solver status. `pounce.minimize`
# always *minimizes*, so for the routed LP/QP the HSDE certificates map to the
# usual primal verdicts: a dual-infeasibility certificate means the objective
# is unbounded below over the feasible region (primal unbounded), and a
# primal-infeasibility certificate means the feasible set is empty. The raw
# certificate string stays available in ``info["status"]`` for callers that
# key on it; this clearer text is surfaced as the result ``message`` so an
# unbounded / infeasible solve is not mistaken for a generic iteration limit
# (gh #160).
_QP_STATUS_MESSAGE = {
    "optimal": "Optimization terminated successfully.",
    # Reduced-accuracy convergence (ECOS/Clarabel ``*_INACC`` analogue): the
    # KKT residual reached the inaccurate band but never the tight ``tol``. We
    # report ``success=False`` (the residual is in ``info["residuals"]`` for a
    # caller that wants to judge for itself), with a message that says so
    # rather than leaking the raw ``optimal_inaccurate`` token (pounce#173).
    "optimal_inaccurate": "Solved to acceptable level (reduced accuracy); the "
    "KKT residual did not reach the requested tolerance.",
    "primal_infeasible": "The problem appears infeasible (the convex solver "
    "returned a primal-infeasibility certificate).",
    "dual_infeasible": "The problem appears unbounded — the objective is "
    "unbounded below over the feasible region (the convex solver returned a "
    "dual-infeasibility certificate).",
    "iteration_limit": "Maximum number of iterations reached.",
    "time_limit": "Maximum wall-clock time reached (``max_wall_time``); the "
    "returned point is the best iterate the solver had when the budget ran "
    "out.",
    "numerical_failure": "Numerical difficulties encountered.",
}

# The `solver_selection` values the Rust option registry accepts
# (`upstream_options.rs`, `add_string_option("solver_selection", ...)`). Kept in
# sync by `test_solver_selection_values_match_rust`, which parses that file --
# a hardcoded list here would drift the moment a selector is added.
#
# Behaviour differs by surface, and `pounce.minimize` is a *library* consumer
# (no `.nl` problem-structure extraction), so the split is:
#   auto / lp-ipm / qp-ipm / socp  -- handled here by Python-side extraction
#   nlp                            -- the default; straight to the NLP backend
#   qp-active-set                  -- handled here by the same Python-side
#                                     extraction as qp-ipm, then dispatched to
#                                     the active-set engine. This deliberately
#                                     matches the CLI: the selector must name
#                                     one algorithm on both surfaces. It used to
#                                     forward to the backend and run the SQP
#                                     outer loop, so the same string meant two
#                                     different solvers depending on how you
#                                     called POUNCE.
_SOLVER_SELECTION_VALUES = frozenset(
    {"auto", "nlp", "lp-ipm", "qp-ipm", "qp-active-set", "socp"}
)

# NLP ``ApplicationReturnStatus`` codes that count as a successful solve for the
# scipy-style ``success`` flag.
#
# ``SolveSucceeded`` (0) is the obvious one; ``SolvedToAcceptableLevel`` (1)
# means the iterate met the *acceptable* tolerance after the tight tolerance
# stalled — Ipopt/cyipopt and scipy both treat that as a success, and pounce's
# own differentiable path already does (``jax/_path.py`` / ``torch/_path.py``
# ``_OK_STATUS``). Excluding it (gh #119) made HS071 and similar problems
# report ``success=False`` at a verified optimum.
#
# ``FeasiblePointFound`` (6) joined them in gh #815. The engine emits it from
# exactly one place — ``min_c_1nrm.rs``, reached only through
# ``square_feasible_point_found`` in ``resto_inner_solver.rs``, whose first
# conjunct is ``is_square_problem`` (``c.x.dim() == c.y_c.dim()``, a port of
# ``IpoptCalculatedQuantities::IsSquareProblem``). On a square problem the
# objective is constant, so a feasible point *is* the solution: there is no
# further criterion left to miss. Ipopt's own ASL driver says the same thing by
# reporting AMPL code ``2``, in the solved band. Keeping it a failure here left
# ``minimize`` disagreeing with the ``.sol`` the CLI writes for the identical
# solve.
#
# Codes 2..5 (infeasible, tiny step, diverging, user stop) stay failures, and
# the negative codes with them.
_NLP_SUCCESS_STATUS = frozenset({0, 1, 6})

# Statuses for which the KKT-error fallback below must NOT upgrade the solve to
# ``success=True``. ``User_Requested_Stop`` (5) means the solve was aborted by
# the user's ``intermediate`` callback — or, via M32, by a callback that raised
# (which the bridge now reports as ``Callback_Error``, status -198, gh#986). That
# is an external abort, not a numerical stall at an acceptable point, so judging
# it "successful" because the last computed KKT error happened to be small is
# wrong and can mask a crashing callback. (L50)
_NO_KKT_FALLBACK_STATUS = frozenset({5, -198})


# Pure-rename map: scipy option name → Ipopt option name with no value
# coercion. Multiple scipy tolerance options (``gtol`` / ``ftol`` / ``xtol``)
# all collapse onto Ipopt's single ``tol`` knob — last-write-wins if the
# caller sets more than one. Options that also need a *value* transform
# (``disp``, ``iprint``, ``maxcor``) are handled by branches in
# :func:`_translate_option` and intentionally do NOT appear here.
_SCIPY_TO_IPOPT_OPTION_NAMES = {
    "maxiter": "max_iter",
    "gtol": "tol",
    "ftol": "tol",
    "xtol": "tol",
}


def _translate_option(k: str, v: Any) -> tuple[str, Any]:
    """Translate a scipy-canonical ``(name, value)`` pair to its Ipopt form.

    Handles both name aliases (``maxiter`` → ``max_iter``) and value coercions
    where the types differ between scipy and Ipopt (``disp`` is bool in scipy
    but Ipopt's ``print_level`` is an int 0–12). Value-coercing entries live
    in the branches below; pure renames live in ``_SCIPY_TO_IPOPT_OPTION_NAMES``.
    """
    if k == "disp":
        # scipy bool/int → Ipopt print_level (0 quiet, 5 standard).
        if isinstance(v, bool):
            return "print_level", 5 if v else 0
        return "print_level", int(v)
    if k == "iprint":
        # scipy may pass float; Ipopt's print_level is strictly int.
        return "print_level", int(v)
    if k == "maxcor":
        # scipy passes integer L-BFGS history; Ipopt option is int-typed,
        # so coerce defensively for callers that send floats.
        return "limited_memory_max_history", int(v)
    return _SCIPY_TO_IPOPT_OPTION_NAMES.get(k, k), v


def _to_array(x, dtype=np.float64) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def _scalar_value(f) -> float:
    """An objective value as a ``float``, one-element arrays included.

    An objective written with matrix products returns shape ``(1,)`` or
    ``(1, 1)``. SciPy accepts that; ``float()`` refuses any array that is not
    0-dimensional as of NumPy 2.5.
    """
    try:
        return float(f)
    except TypeError:
        arr = np.asarray(f)
        if arr.ndim == 0:
            raise
        if arr.size != 1:
            raise TypeError(
                f"the objective must return a scalar, got an array of shape {arr.shape}"
            ) from None
        return float(arr.reshape(-1)[0])


#: SciPy's spellings of "difference it for me", for a gradient, a Hessian or a
#: constraint Jacobian.
_FD_STRINGS = ("2-point", "3-point", "cs")


def _dense_hess(hess: Callable) -> Callable:
    """``hess`` returning an ``(n, n)`` ndarray where SciPy also accepts a sparse
    matrix or a ``LinearOperator``."""

    def dense(x, *args):
        H = hess(x, *args)
        if sparse.issparse(H):
            H = H.toarray()
        elif isinstance(H, LinearOperator):
            H = np.asarray(H @ np.eye(H.shape[1]))
        else:
            H = np.atleast_2d(_to_array(H))
        if H.shape != (np.size(x),) * 2:
            # The solver reads the lower triangle, which a larger matrix has too.
            raise ValueError(f"hess returned shape {H.shape} for {np.size(x)} variables")
        return H

    dense._pounce_dense_hess = True  # type: ignore[attr-defined]
    return dense


def _as_args(fun, args):
    """``args`` as a tuple. Anything but a tuple is one argument, as in SciPy,
    except the entries of a list that ``fun`` takes one by one."""
    if isinstance(args, tuple):
        return args
    if isinstance(args, list):
        try:
            inspect.signature(fun).bind(None, *args)
        except (TypeError, ValueError):
            return (args,)
        return tuple(args)
    return (args,)


def _normalize_callables(fun, args, jac, hess):
    """``(args, jac, hess)`` with SciPy's spellings mapped to the ones the
    solver paths know: a tuple, ``None``/``True``/callable, ``None``/callable.

    A finite-difference string means "no analytic derivative", which for
    ``hess`` is the limited-memory Hessian, as is a ``HessianUpdateStrategy``.
    Anything else that is not callable is refused here: the solver would only
    call it, fail at every point and end with ``Invalid_Number_Detected``.
    """
    args = _as_args(fun, args)
    if isinstance(jac, (bool, np.bool_)):
        jac = bool(jac)
    elif isinstance(jac, str) and jac in _FD_STRINGS:
        jac = None
    elif jac is not None and not callable(jac):
        raise ValueError(
            f"'jac' must be callable, True (fun returns (f, grad)), None/False "
            f"or one of '2-point', '3-point', 'cs' (finite differences); got {jac!r}"
        )
    if (isinstance(hess, str) and hess in _FD_STRINGS) or isinstance(
        hess, HessianUpdateStrategy
    ):
        hess = None
    elif hess is not None and not callable(hess):
        raise ValueError(
            f"'hess' must be callable, or None, a HessianUpdateStrategy or one of "
            f"'2-point', '3-point', 'cs' (limited-memory Hessian); got {hess!r}"
        )
    elif hess is not None and not getattr(hess, "_pounce_dense_hess", False):
        hess = _dense_hess(hess)
    return args, jac, hess


def _finite_diff_grad(fun: Callable, x: np.ndarray) -> np.ndarray:
    """Central-difference gradient of a scalar ``fun`` at ``x``.

    Central (two-sided) differences have an ``O(h^2)`` truncation error, two
    orders better than a one-sided difference, at the cost of a second function
    evaluation per coordinate. See ``_CDIFF_STEP`` for why this matters for the
    tight-tolerance solve (gh #123).
    """
    g = np.empty_like(x)
    for i in range(x.size):
        h = _CDIFF_STEP * max(1.0, abs(x[i]))
        xp = x.copy()
        xp[i] += h
        xm = x.copy()
        xm[i] -= h
        g[i] = (_scalar_value(fun(xp)) - _scalar_value(fun(xm))) / (2.0 * h)
    return g


class _FunAndGradCache:
    """Memoize ``(f, g) = fun(x, *args)`` on the most recent ``x``.

    Ipopt evaluates ``objective`` and ``gradient`` as separate calls
    (often at the same point). When ``jac=True``, the user-supplied
    ``fun`` returns both in one forward pass — caching here preserves
    that single-pass guarantee across the two Ipopt callbacks.
    """

    def __init__(self, fun: Callable, args: tuple):
        self._fun = fun
        self._args = args
        self._x: np.ndarray | None = None
        self._f: float | None = None
        self._g: np.ndarray | None = None

    def _ensure(self, x: np.ndarray) -> None:
        if (
            self._x is None
            or self._x.shape != x.shape
            or not np.array_equal(self._x, x)
        ):
            f, g = self._fun(x, *self._args)
            self._x = x.copy()
            self._f = _scalar_value(f)
            self._g = _to_array(g).ravel()

    def f(self, x: np.ndarray) -> float:
        self._ensure(x)
        assert self._f is not None
        return self._f

    def g(self, x: np.ndarray) -> np.ndarray:
        self._ensure(x)
        assert self._g is not None
        return self._g


class _LastXCache:
    """Stash the most recent ``x`` seen by ``objective`` for the callback shim.

    Pounce's Rust ``intermediate`` hook doesn't pass the primal iterate to
    python. Ipopt evaluates the objective at the accepted iterate just
    before firing ``intermediate``, so the latest cached ``x`` is the right
    point to surface as ``OptimizeResult.x`` to a scipy-style callback.
    """

    def __init__(self) -> None:
        self.x: np.ndarray | None = None

    def remember(self, x: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=np.float64).copy()


def _wrap_callback(callback: Callable | None) -> Callable | None:
    """Normalize a scipy-style callback to ``(OptimizeResult) -> bool``.

    Returned shim returns ``True`` to continue, ``False`` to stop. Raising
    ``StopIteration`` inside the user callback also stops the solve.
    Mirrors ``scipy.optimize._minimize._wrap_callback`` introspection: a
    single parameter literally named ``intermediate_result`` selects the
    new-style signature; anything else gets the old-style ``xk``.
    """
    if callback is None:
        return None
    try:
        sig = inspect.signature(callback)
        use_new = set(sig.parameters) == {"intermediate_result"}
    except (TypeError, ValueError):
        use_new = False

    def wrapped(res: OptimizeResult) -> bool:
        try:
            if use_new:
                callback(intermediate_result=res)
            else:
                callback(np.copy(res.x))
        except StopIteration:
            return False
        return True

    return wrapped


def _finite_diff_jac(g_fun: Callable, x: np.ndarray, m: int) -> np.ndarray:
    """Central-difference Jacobian of a vector ``g_fun`` at ``x``."""
    J = np.empty((m, x.size))
    for i in range(x.size):
        h = _CDIFF_STEP * max(1.0, abs(x[i]))
        xp = x.copy()
        xp[i] += h
        xm = x.copy()
        xm[i] -= h
        J[:, i] = (_to_array(g_fun(xp)) - _to_array(g_fun(xm))) / (2.0 * h)
    return J


def _validate_bounds_length(bounds, n: int) -> None:
    """Reject a per-variable ``bounds`` sequence that doesn't have exactly ``n``
    entries (one ``(lo, hi)`` pair per variable).

    Without this, a too-short list silently leaves trailing variables unbounded
    — and in the sampling-based searches it can *broadcast* one variable's box
    across several — while a too-long list trips a cryptic ``IndexError`` deep in
    the solve setup. scipy validates bounds length; so do we, up front.
    """
    if bounds is None:
        return
    try:
        length = len(bounds)
    except TypeError:
        raise ValueError(
            "bounds must be a sequence of (lo, hi) pairs, one per variable"
        ) from None
    if length != n:
        raise ValueError(
            f"bounds has {length} entr{'y' if length == 1 else 'ies'} but the "
            f"problem has {n} variable(s); pass one (lo, hi) pair per variable"
        )


def _normalize_bounds(bounds, n: int):
    """Accept ``None``, a list of ``(lo, hi)`` pairs, or a ``scipy.optimize.Bounds``.

    ``scipy.optimize.Bounds.keep_feasible`` is silently ignored — Ipopt's
    barrier method keeps the iterate strictly inside the box for the entire
    solve, which is at least as strong as ``keep_feasible=True``.
    """
    if bounds is None:
        return None, None
    if isinstance(bounds, Bounds):
        lb = np.broadcast_to(np.asarray(bounds.lb, dtype=np.float64), (n,)).copy()
        ub = np.broadcast_to(np.asarray(bounds.ub, dtype=np.float64), (n,)).copy()
    else:
        # Legacy: iterable of (lo, hi) pairs, one per dimension. Entries may
        # be ``None`` (no bound on that dim) or carry partial-None for a
        # one-sided bound; missing sides stay at ±inf.
        _validate_bounds_length(bounds, n)
        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
        for i, bd in enumerate(bounds):
            if bd is None:
                continue
            lo, hi = bd
            if lo is not None:
                lb[i] = lo
            if hi is not None:
                ub[i] = hi
    # Both paths share NaN rejection and the reversed-bound check (the
    # ``Bounds`` path silently produced an infeasible box before). NaN must be
    # rejected first: ``lb > ub`` is False against NaN, so a malformed box would
    # sail through. Use ``np.isnan`` (not ``~np.isfinite``) so ±inf — the
    # one-sided encoding produced above — stays legal.
    for side, arr in (("lower", lb), ("upper", ub)):
        bad = np.where(np.isnan(arr))[0]
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"bounds[{i}] has a NaN {side} bound; use -inf/inf "
                f"(or None in the pair-list form) for an unbounded side"
            )
    bad = np.where(lb > ub)[0]
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"bounds[{i}] is reversed: lower {lb[i]} > upper {ub[i]}; "
            f"each bound must be (low, high) with low <= high"
        )
    # ±inf is legal as the *absent* side of a bound (lower = -inf, upper =
    # +inf), but not as the *present* side: no finite x satisfies `x >= +inf`
    # or `x <= -inf`. The `lb > ub` test above catches the mixed spellings
    # (e.g. lower=+inf with a finite upper) but not `lb == ub == ±inf`, where
    # the comparison is False and the box silently admitted "any x". See
    # gh #275.
    for side, arr, bad_val, cmp_txt in (
        ("lower", lb, np.inf, ">= +inf"),
        ("upper", ub, -np.inf, "<= -inf"),
    ):
        bad = np.where(arr == bad_val)[0]
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"bounds[{i}] has {side} bound {arr[i]}, which no finite value "
                f"can satisfy (it requires x[{i}] {cmp_txt}). Use "
                f"{'-inf' if side == 'lower' else '+inf'} (or None in the "
                f"pair-list form) to leave the {side} side unbounded"
            )
    return lb, ub


@dataclass
class _ConstraintBlock:
    """One contiguous block of constraint rows in the unified representation.

    Linear blocks (from :class:`scipy.optimize.LinearConstraint`) carry their
    sparse COO triplet directly in ``constant_vals``; the Jacobian value
    callback simply slices these into its output. Callable blocks (dicts and
    :class:`scipy.optimize.NonlinearConstraint`) have ``constant_vals=None``;
    their ``fun`` / ``jac`` get evaluated at solve time, with a dense per-row
    pattern unless their Jacobian declares a sparse one.
    """

    rows: np.ndarray  # 0-indexed within block, length nnz
    cols: np.ndarray  # absolute column indices into x, length nnz
    constant_vals: np.ndarray | None  # None → dynamic (dict); else COO values
    fun: Callable | None  # dict: returns the constraint value vector
    jac: Callable | None  # dict: optional explicit jacobian
    args: tuple
    lb: np.ndarray  # length n_rows
    ub: np.ndarray  # length n_rows
    n_rows: int
    # Dict block whose ``jac`` returns a *scipy-sparse* matrix: ``(rows, cols)``
    # above are that matrix's COO structure (canonicalized) and ``jac_values``
    # streams the per-iteration COO data instead of a dense ``ravel()``. Lets a
    # nonlinear (or linear) dict constraint declare a sparse Jacobian, mirroring
    # cyipopt's detect-by-return-type behavior.
    sparse_jac: bool = False
    # Finite-differenced block (no callable ``jac``) whose sparsity was declared
    # up front (``NonlinearConstraint.finite_diff_jac_sparsity``): ``(rows,
    # cols)`` are that pattern and ``jac_values`` reads the full
    # finite-difference Jacobian at those positions instead of streaming the
    # dense grid, after checking nothing nonzero falls outside it.
    fd_structure: bool = False
    # Pre-assembled ``sparse.coo_array`` for linear blocks. ``g_combined``
    # would otherwise rebuild this from ``(rows, cols, constant_vals)`` on
    # every Ipopt iteration (per-iter waste in the inner loop). ``None`` for
    # dict blocks, which don't have a constant Jacobian.
    sparse_A: Any = None


def _empty_constraints():
    return 0, None, None, None, None, None, None


def _all_linear_constraints(constraints) -> bool:
    """True iff every constraint is an explicit ``scipy.optimize.LinearConstraint``.

    Used to decide whether a user-supplied ``hess`` can be honored even with
    constraints present: for *linear* constraints the constraint-curvature term
    ``Σᵢ λᵢ ∇²gᵢ`` of the Lagrangian Hessian is zero, so the objective Hessian
    *is* the Lagrangian Hessian. We rely solely on the declared type — a dict
    constraint (even if secretly affine) counts as nonlinear; there is no
    probing.
    """
    if isinstance(constraints, LinearConstraint):
        return True
    if constraints is None or isinstance(constraints, dict):
        return False
    try:
        items = list(constraints)
    except TypeError:
        return False
    return len(items) > 0 and all(isinstance(c, LinearConstraint) for c in items)


def _block_from_linear_constraint(lc: LinearConstraint, n: int) -> _ConstraintBlock:
    A = lc.A
    if not sparse.issparse(A):
        A = sparse.coo_array(np.atleast_2d(np.asarray(A, dtype=np.float64)))
    elif not isinstance(A, sparse.coo_array):
        # csr/csc/etc. — coalesce to COO so we can read row/col directly.
        A = A.tocoo()
    if A.shape[1] != n:
        raise ValueError(f"LinearConstraint.A has {A.shape[1]} columns; expected {n}")
    m_rows = int(A.shape[0])
    lb = np.broadcast_to(np.asarray(lc.lb, dtype=np.float64), (m_rows,)).copy()
    ub = np.broadcast_to(np.asarray(lc.ub, dtype=np.float64), (m_rows,)).copy()
    _check_bound_order(lb, ub)
    rows_i = np.asarray(A.row, dtype=np.int64)
    cols_i = np.asarray(A.col, dtype=np.int64)
    vals_i = np.asarray(A.data, dtype=np.float64)
    # Cache the assembled sparse matrix once; ``g_combined`` reuses it
    # every iteration instead of rebuilding from the triplets.
    sparse_A = sparse.coo_array((vals_i, (rows_i, cols_i)), shape=(m_rows, n))
    return _ConstraintBlock(
        rows=rows_i,
        cols=cols_i,
        constant_vals=vals_i,
        fun=None,
        jac=None,
        args=(),
        lb=lb,
        ub=ub,
        n_rows=m_rows,
        sparse_A=sparse_A,
    )


def _check_bound_order(lb: np.ndarray, ub: np.ndarray) -> None:
    """Raise if a constraint row has ``lb > ub``.

    The solver would only report ``Invalid_Problem_Definition``; naming the
    rows here is the clearer message.
    """
    bad = np.flatnonzero(lb > ub)
    if bad.size:
        raise ValueError(
            f"constraint lower bound exceeds upper bound in row(s) "
            f"{bad[:5].tolist()}" + (f" and {bad.size - 5} more" if bad.size > 5 else "")
        )


def _check_fd_pattern(J: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> None:
    """Raise if the dense finite-difference Jacobian ``J`` has a clearly nonzero
    entry outside the declared ``finite_diff_jac_sparsity`` pattern.

    Only the declared entries are passed to the solver, so a missing nonzero
    would silently give wrong derivatives. The full ``J`` is computed anyway,
    which makes the check nearly free. "Clearly nonzero" means above
    ``1e-6 * max(1, max|J|)``, well above finite-difference noise.
    """
    outside = np.ones(J.shape, dtype=bool)
    outside[rows, cols] = False
    scale = max(1.0, float(np.max(np.abs(J)))) if J.size else 1.0
    bad = np.argwhere(outside & (np.abs(J) > 1e-6 * scale))
    if bad.size:
        shown = ", ".join(f"({i}, {j})" for i, j in bad[:5])
        more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
        raise ValueError(
            f"finite_diff_jac_sparsity omits nonzero Jacobian entries at (row, "
            f"col) {shown}{more}; include every entry that can be nonzero"
        )


def _pattern(S) -> sparse.csr_array:
    """The stored positions of ``S`` as a matrix of ones, sorted by row and
    column, explicitly stored zeros included."""
    S = sparse.coo_array(S)
    ones = sparse.coo_array((np.ones(S.row.size), (S.row, S.col)), shape=S.shape)
    return ones.tocsr()


def _structure_near(J0, jac: Callable, x0: np.ndarray):
    """The positions a sparse ``jac`` stores at ``x0`` or close by.

    Converting a dense matrix to sparse drops its zeros, so at ``x0 = 0`` the
    Jacobian ``2 x`` of ``x @ x`` stores nothing at all, and the pattern taken
    from that point alone does not fit the next one. Two nearby points with
    every coordinate moved see the entries that vanish only by coincidence. A
    ``jac`` that cannot be evaluated there keeps the pattern of ``x0``.
    """
    S = _pattern(J0)
    rng = np.random.default_rng(0)
    for _ in range(2):
        step = 1e-4 * (1.0 + np.abs(x0)) * rng.uniform(0.5, 1.0, x0.size)
        try:
            with np.errstate(all="ignore"):
                J = jac(x0 + step * rng.choice([-1.0, 1.0], x0.size))
            if sparse.issparse(J) and J.shape == S.shape:
                S = S + _pattern(J)
        except Exception:  # noqa: BLE001 - a point the caller never chose
            continue
    return S


def _sparse_values(J, rows: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    """The values of the sparse ``J`` at the declared ``(rows, cols)``, which
    are sorted; a declared entry ``J`` does not store is zero.

    The solver needs one fixed pattern, so an entry outside it is an error:
    dropping it, or streaming the values as if it were declared, would hand
    over silently wrong derivatives.
    """
    J = sparse.coo_array(J).tocsr().tocoo()
    if np.array_equal(J.row, rows) and np.array_equal(J.col, cols):
        return J.data
    declared = rows * n + cols
    at = np.asarray(J.row, dtype=np.int64) * n + J.col
    out = np.zeros(declared.size)
    k = np.minimum(np.searchsorted(declared, at), max(declared.size - 1, 0))
    known = declared[k] == at if declared.size else np.zeros(at.size, dtype=bool)
    if np.any(J.data[~known] != 0):
        i = int(np.flatnonzero(~known & (J.data != 0))[0])
        raise ValueError(
            "constraint Jacobian sparsity pattern changed between probe and "
            f"solve: entry ({int(J.row[i])}, {int(J.col[i])}) is nonzero now but was "
            "not stored at or near x0. Return every entry that can be nonzero, "
            "zeros included, or a dense array"
        )
    np.add.at(out, k[known], J.data[known])
    return out


def _block_from_callable(
    fun: Callable,
    jac: Callable | None,
    args: tuple,
    lb,
    ub,
    n: int,
    x0=None,
    *,
    fd_sparsity=None,
) -> _ConstraintBlock:
    """Constraint block for ``lb <= fun(x, *args) <= ub`` with an optional
    explicit ``jac``. Shared by the dict and ``NonlinearConstraint`` forms.

    The row count is probed at ``x0`` when available, not the origin, so a
    constraint undefined at 0 but defined at a feasible start doesn't fail at
    build time (L47). A ``jac`` returning a *scipy-sparse* matrix declares that
    matrix's COO structure, so the Jacobian stays sparse for linear and
    nonlinear constraints alike — mirroring how cyipopt detects sparsity from
    the jac's return type. Any sparse format is accepted;
    ``.tocsr().tocoo()`` gives a deterministic row-major order so build- and
    solve-time orderings align (Ipopt requires a fixed pattern). Without a
    ``jac`` the Jacobian is finite-differenced over all columns; ``fd_sparsity``
    then only shrinks the declared structure (and is checked against the
    finite-difference Jacobian at ``x0``, see ``_check_fd_pattern``), it does
    not reduce the number of evaluations. A dense ``jac`` return keeps the
    dense grid.

    Raises:
        ValueError: if a bound has the wrong shape, ``lb > ub`` in some row,
            or ``fd_sparsity`` omits an entry that is nonzero at ``x0``.
    """
    probe = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).ravel()
    m_rows = int(_to_array(fun(probe, *args)).size)

    def canonical_structure(S, what):
        S = sparse.coo_array(S).tocsr().tocoo()
        if S.shape != (m_rows, n):
            raise ValueError(
                f"{what} has shape {S.shape}; expected {(m_rows, n)} "
                f"(m_rows from the constraint function, n from x)"
            )
        return np.asarray(S.row, dtype=np.int64), np.asarray(S.col, dtype=np.int64)

    sparse_jac = False
    fd_structure = False
    rows = cols = None
    if callable(jac):
        probe_jac = jac(probe, *args)
        if sparse.issparse(probe_jac):
            rows, cols = canonical_structure(
                _structure_near(probe_jac, lambda x: jac(x, *args), probe),
                "constraint Jacobian",
            )
            sparse_jac = True
    elif fd_sparsity is not None:
        rows, cols = canonical_structure(fd_sparsity, "finite_diff_jac_sparsity")
        _check_fd_pattern(
            _finite_diff_jac(lambda xx: fun(xx, *args), probe, m_rows), rows, cols
        )
        fd_structure = True
    if rows is None:
        # Dense sparsity pattern: every row may touch every column.
        rows = np.repeat(np.arange(m_rows, dtype=np.int64), n)
        cols = np.tile(np.arange(n, dtype=np.int64), m_rows)

    def bound(value, side):
        try:
            return np.broadcast_to(np.asarray(value, dtype=np.float64), (m_rows,)).copy()
        except ValueError:
            raise ValueError(
                f"constraint {side} bound has shape {np.shape(value)}; expected a "
                f"scalar or {m_rows} values (one per constraint row)"
            ) from None

    lb_arr, ub_arr = bound(lb, "lower"), bound(ub, "upper")
    _check_bound_order(lb_arr, ub_arr)
    return _ConstraintBlock(
        rows=rows,
        cols=cols,
        constant_vals=None,
        fun=fun,
        jac=jac if callable(jac) else None,
        args=args,
        lb=lb_arr,
        ub=ub_arr,
        n_rows=m_rows,
        sparse_jac=sparse_jac,
        fd_structure=fd_structure,
    )


def _block_from_dict(c: dict, n: int, x0=None) -> _ConstraintBlock:
    # Mirror the validation main added to the dict path: clear ValueErrors
    # instead of bare KeyError / cryptic TypeError surfacing later.
    if "type" not in c or "fun" not in c:
        missing = sorted({"type", "fun"} - set(c))
        raise ValueError(
            f"constraint dict is missing required key(s) {missing}; a "
            f"constraint needs {{'type': 'eq'|'ineq', 'fun': callable}}"
        )
    kind = str(c["type"]).lower()  # any case, as in SciPy
    if kind not in ("eq", "ineq"):
        raise ValueError(f"unknown constraint type {c['type']!r}; use 'eq' or 'ineq'")
    fun = c["fun"]
    if not callable(fun):
        # ValueError, not TypeError: the public contract (test_minimize.py).
        raise ValueError("constraint 'fun' must be callable")  # noqa: TRY004
    jac = c.get("jac")
    if jac is not None and not callable(jac):
        # Otherwise it would be finite-differenced silently (or, calling it,
        # end the solve with Invalid_Number_Detected); say so at build time.
        raise ValueError(
            f"constraint dict 'jac' must be callable or omitted (finite "
            f"differences); got {jac!r}"
        )
    # scipy convention: "eq" is g(x) == 0, "ineq" is g(x) >= 0.
    ub = 0.0 if kind == "eq" else np.inf
    return _block_from_callable(fun, jac, tuple(c.get("args", ())), 0.0, ub, n, x0)


def _block_from_nonlinear_constraint(
    nc: NonlinearConstraint, n: int, x0=None
) -> _ConstraintBlock:
    """Constraint block for ``nc.lb <= nc.fun(x) <= nc.ub``.

    A callable ``jac`` is used as for dicts (sparse when it returns a
    scipy-sparse matrix); the finite-difference strings ``"2-point"``,
    ``"3-point"`` and ``"cs"`` mean central finite differences over all
    columns; ``finite_diff_jac_sparsity`` then declares the Jacobian's
    structure (checked against the finite differences, see
    ``_check_fd_pattern``) without reducing the work. Options pounce cannot honor warn
    instead of being dropped silently: an explicit ``hess`` (with nonlinear
    constraints ``minimize`` uses a limited-memory Lagrangian Hessian),
    ``keep_feasible`` and ``finite_diff_rel_step``.
    """
    if not callable(nc.fun):
        # ValueError, not TypeError: matches the dict path's public contract.
        raise ValueError("NonlinearConstraint 'fun' must be callable")  # noqa: TRY004
    jac = nc.jac
    if not callable(jac) and jac not in _FD_STRINGS:
        raise ValueError(
            f"NonlinearConstraint 'jac' must be callable or one of '2-point', "
            f"'3-point', 'cs'; got {jac!r}"
        )
    ignored = []
    if nc.hess is not None and not isinstance(nc.hess, HessianUpdateStrategy):
        ignored.append("'hess' (nonlinear constraints use a limited-memory Hessian)")
    if np.any(nc.keep_feasible):
        ignored.append("'keep_feasible'")
    if nc.finite_diff_rel_step is not None:
        ignored.append("'finite_diff_rel_step'")
    if ignored:
        warnings.warn(
            "pounce ignores the NonlinearConstraint option(s) "
            + ", ".join(ignored)
            + ".",
            UserWarning,
            stacklevel=4,
        )
    return _block_from_callable(
        nc.fun,
        jac if callable(jac) else None,
        (),
        nc.lb,
        nc.ub,
        n,
        x0,
        fd_sparsity=None if callable(jac) else nc.finite_diff_jac_sparsity,
    )


def _wrap_constraints(constraints, n: int, x0=None):
    """Build a unified Ipopt-shaped constraint representation.

    Accepts heterogeneous input:
      - ``None`` or empty sequence: no constraints
      - a single :class:`scipy.optimize.LinearConstraint` (dense or sparse ``A``)
      - a single :class:`scipy.optimize.NonlinearConstraint`
      - a single legacy dict ``{"type": "eq"|"ineq", "fun": ..., "jac": ..., "args": ...}``
      - a list mixing these forms

    Returns ``(m_total, g_combined, jac_values, cl, cu, jac_rows, jac_cols)``.
    ``(jac_rows, jac_cols)`` declare Ipopt's ``jacobianstructure``; ``jac_values(x)``
    produces values in matching order. LinearConstraint blocks contribute their
    constant COO triplet; a dict or ``NonlinearConstraint`` block whose ``jac``
    returns a scipy-sparse matrix declares that matrix's COO structure (sparse —
    for linear or nonlinear constraints alike); one with a dense (or absent) jac
    falls back to a fully-dense per-row pattern and evaluates jac on demand,
    unless a ``NonlinearConstraint`` declares ``finite_diff_jac_sparsity``.
    Callable constraints are probed for their output size — and their jac
    sparsity — at ``x0`` when supplied, not the origin (L47).
    """
    if constraints is None:
        return _empty_constraints()
    if isinstance(constraints, (dict, LinearConstraint, NonlinearConstraint)):
        constraints = [constraints]
    elif not constraints:
        return _empty_constraints()

    blocks: list[_ConstraintBlock] = []
    for c in constraints:
        if isinstance(c, LinearConstraint):
            blocks.append(_block_from_linear_constraint(c, n))
        elif isinstance(c, NonlinearConstraint):
            blocks.append(_block_from_nonlinear_constraint(c, n, x0))
        elif isinstance(c, dict):
            blocks.append(_block_from_dict(c, n, x0))
        else:
            # ValueError, not TypeError: the public contract (test_minimize.py).
            raise ValueError(  # noqa: TRY004
                f"each constraint must be a dict with 'type' and 'fun', a "
                f"scipy.optimize.LinearConstraint or NonlinearConstraint, or a "
                f"list mixing those — "
                f"got {type(c).__name__}"
            )

    if not blocks:
        return _empty_constraints()

    row_offset = 0
    nnz_start = 0
    row_parts, col_parts, lb_parts, ub_parts = [], [], [], []
    block_nnz_spans: list[tuple[int, int]] = []
    for blk in blocks:
        row_parts.append(blk.rows + row_offset)
        col_parts.append(blk.cols)
        lb_parts.append(blk.lb)
        ub_parts.append(blk.ub)
        nnz_end = nnz_start + int(blk.rows.size)
        block_nnz_spans.append((nnz_start, nnz_end))
        nnz_start = nnz_end
        row_offset += blk.n_rows

    m_total = row_offset
    nnz_total = nnz_start
    jac_rows = np.concatenate(row_parts)
    jac_cols = np.concatenate(col_parts)
    cl = np.concatenate(lb_parts)
    cu = np.concatenate(ub_parts)

    def g_combined(x):
        x = np.asarray(x, dtype=np.float64)
        parts = []
        for blk in blocks:
            if blk.sparse_A is not None:
                # Linear block: reuse the COO matrix assembled once at setup.
                parts.append(np.asarray(blk.sparse_A @ x).ravel())
            else:
                parts.append(_to_array(blk.fun(x, *blk.args)).ravel())
        return np.concatenate(parts)

    def jac_values(x):
        out = np.empty(nnz_total)
        for (start, end), blk in zip(block_nnz_spans, blocks):
            if blk.constant_vals is not None:
                out[start:end] = blk.constant_vals
            elif blk.sparse_jac:
                out[start:end] = _sparse_values(
                    blk.jac(x, *blk.args), blk.rows, blk.cols, n
                )
            elif blk.jac is not None:
                J = np.atleast_2d(_to_array(blk.jac(x, *blk.args)))
                out[start:end] = J.ravel()
            else:
                J = _finite_diff_jac(
                    lambda xx, fn=blk.fun, ca=blk.args: fn(xx, *ca),
                    x,
                    blk.n_rows,
                )
                if blk.fd_structure:
                    _check_fd_pattern(J, blk.rows, blk.cols)
                    out[start:end] = J[blk.rows, blk.cols]
                else:
                    out[start:end] = J.ravel()
        return out

    # Rows whose Jacobian `jac_values` finite-differences (a callable block
    # with no `jac`). The convex routers difference those rows themselves, with
    # stencils exact on the linear/quadratic class they accept, instead of
    # reading this FD, whose round-off scales with the row's value (gh #1169).
    jac_values.fd_rows = np.concatenate(
        [
            np.full(
                blk.n_rows, blk.constant_vals is None and blk.jac is None, dtype=bool
            )
            for blk in blocks
        ]
    )
    return m_total, g_combined, jac_values, cl, cu, jac_rows, jac_cols


def _build_problem_obj(
    *,
    fun: Callable,
    n: int,
    m: int,
    args: tuple,
    jac: Callable | bool | None,
    hess: Callable | None,
    g: Callable | None,
    jac_g: Callable | None,
    jac_rows: np.ndarray | None,
    jac_cols: np.ndarray | None,
    callback: Callable | None,
    eval_counters: dict,
    constraints_all_linear: bool = False,
):
    """Build a problem-object-with-methods on the fly. Only attaches
    ``hessian`` / ``hessianstructure`` when ``hess`` is provided AND it can be
    used as the Lagrangian Hessian — i.e. unconstrained (``m == 0``) or all
    constraints linear (zero constraint curvature) — so Problem's ``hasattr``
    probe correctly falls back to L-BFGS otherwise. Likewise, ``intermediate``
    is only attached when ``callback`` is provided so the no-callback case has
    zero per-iter Python overhead."""

    members: dict[str, Any] = {}
    xcache = _LastXCache()
    counters = eval_counters  # alias the caller's dict so we can mutate it

    if jac is True:
        cache = _FunAndGradCache(fun, args)

        def objective(self, x, _c=cache, _xc=xcache, _ctr=counters):
            _xc.remember(x)
            _ctr["nfev"] += 1
            return _c.f(x)

        def gradient(self, x, _c=cache, _ctr=counters):
            _ctr["njev"] += 1
            return _c.g(x)
    else:

        def objective(self, x, _xc=xcache, _ctr=counters):
            _xc.remember(x)
            _ctr["nfev"] += 1
            return _scalar_value(fun(x, *args))

        def gradient(self, x, _ctr=counters):
            _ctr["njev"] += 1
            if jac is None or jac is False:
                return _finite_diff_grad(lambda x: fun(x, *args), x)
            return _to_array(jac(x, *args)).ravel()

    members["objective"] = objective
    members["gradient"] = gradient

    if callback is not None:
        wrapped_cb = _wrap_callback(callback)
        assert wrapped_cb is not None

        def intermediate(
            self,
            *,
            alg_mod,
            iter_count,
            obj_value,
            inf_pr,
            inf_du,
            mu,
            d_norm,
            regularization_size,
            alpha_du,
            alpha_pr,
            ls_trials,
            _cb=wrapped_cb,
            _xc=xcache,
            _n=n,
        ):
            x = _xc.x if _xc.x is not None else np.full(_n, np.nan)
            res = OptimizeResult(
                x=x,
                fun=float(obj_value),
                success=False,
                status=0,
                message="intermediate",
                nit=int(iter_count),
                info={
                    "alg_mod": int(alg_mod),
                    "inf_pr": float(inf_pr),
                    "inf_du": float(inf_du),
                    "mu": float(mu),
                    "d_norm": float(d_norm),
                    "regularization_size": float(regularization_size),
                    "alpha_du": float(alpha_du),
                    "alpha_pr": float(alpha_pr),
                    "ls_trials": int(ls_trials),
                },
            )
            return _cb(res)

        members["intermediate"] = intermediate

    if m > 0:
        assert jac_rows is not None and jac_cols is not None

        def constraints(self, x):
            return _to_array(g(x)).ravel()

        def jacobianstructure(self, _r=jac_rows, _c=jac_cols):
            return (_r, _c)

        def jacobian(self, x):
            return _to_array(jac_g(x)).ravel()

        members["constraints"] = constraints
        members["jacobianstructure"] = jacobianstructure
        members["jacobian"] = jacobian

    # Attach an exact Hessian when ``hess`` is supplied AND it equals the
    # Lagrangian Hessian: unconstrained, or all constraints linear (then the
    # constraint-curvature term ``Σᵢ λᵢ ∇²gᵢ`` is zero, so ``lam`` is unused).
    if hess is not None and (m == 0 or constraints_all_linear):

        def hessianstructure(self):
            r, c = np.tril_indices(n)
            return (r, c)

        def hessian(self, x, lam, obj_factor, _ctr=counters):
            _ctr["nhev"] += 1
            H = obj_factor * _to_array(hess(x, *args))
            r, c = np.tril_indices(n)
            return H[r, c]

        members["hessianstructure"] = hessianstructure
        members["hessian"] = hessian

    cls = type("_MinimizeProblem", (object,), members)
    return cls()


def _objective_at_solution(objective, x, model_val: float, route_name: str):
    """``(fun, nfev)`` for a convex route: the user's objective evaluated at the
    point the convex solver returned, with the model value as a fallback.

    gh #939. The convex routes do not solve the user's ``fun`` — they solve a
    quadratic model of it that ``_route.py`` recovered by **finite
    differencing** the opaque callable, so ``res.obj`` is *the model's* value at
    ``x``, not ``fun(x)``. The two differ by the extraction error, and that
    error is not sign-definite: measured on an 11-variable convex QP with
    bounds and a linear equality, the model value came out 8.8e-5 (1.1e-5
    relative) **below** the problem's proven global optimum — a value no
    feasible point attains — and was reported with ``success=True`` and
    "Optimization terminated successfully.", which gives a caller no hint that
    it is a model number. Meanwhile ``fun(x)`` at that same returned ``x`` was
    right to 3e-9. scipy's contract, which this facade mirrors, is that ``fun``
    is the objective evaluated at ``x``; one extra call restores it.

    This is the *cheap* half of the FD-extraction cost. The expensive half —
    the model error also moves ``x`` itself (2.7e-5 from the optimum on that
    QP, against 1.9e-8 on the NLP route) — is inherent to probing an opaque
    callable and is not addressed here; ``info["obj_model"]`` is kept alongside
    so a caller who wants to *see* the extraction error can difference the two.

    The fallback: this evaluation happens after the solve, at a point the user
    never chose, so a ``fun`` with a restricted domain can raise there (the
    interior-point solver can land a hair outside a bound it treated as an
    inequality). A failure must not lose an otherwise good result, so we keep
    the model value — but warn, because the returned ``fun`` is then not
    ``fun(x)``.
    """
    if objective is None:
        return model_val, 0
    try:
        val = float(objective(x))
        if not np.isfinite(val):
            raise ValueError(f"objective evaluated to {val}")
    except Exception as exc:  # noqa: BLE001 - any user-callable failure
        warnings.warn(
            f"pounce.minimize routed this problem to the dedicated {route_name} "
            "solver but could not evaluate the objective at the point it "
            f"returned ({exc!r}). Reporting the extracted quadratic model's "
            "value instead, which differs from fun(x) by the model-extraction "
            "error. Pass solver_selection='nlp' for a result whose 'fun' is "
            "always the objective at 'x'.",
            stacklevel=3,
        )
        return model_val, 1
    return val, 1


@dataclass(frozen=True)
class _DeclaredModel:
    """The bounds and constraints as the caller passed them, for reporting a
    convex-routed result.

    The routed solvers stop at a residual of ``tol`` or better, so the ``x``
    they return can sit a rounding error outside a bound: on random boxed QPs
    and QCQPs one solve in eight did, by up to ``2e-10``. ``honor`` is
    ``honor_original_bounds``, which asks for a point inside.
    """

    lb: np.ndarray | None = None
    ub: np.ndarray | None = None
    g: Callable | None = None
    cl: np.ndarray | None = None
    cu: np.ndarray | None = None
    honor: bool = False

    def reported_x(self, res) -> np.ndarray:
        """The ``x`` to return for the routed solver's result ``res``.

        That of an infeasible or unbounded verdict is left alone: it is not a
        solution, and it can belong to the certificate.
        """
        x = np.asarray(res.x)
        if not self.honor or res.status in ("primal_infeasible", "dual_infeasible"):
            return x
        # Both propagate a NaN rather than turning it into a bound.
        if self.lb is not None:
            x = np.maximum(x, self.lb)
        if self.ub is not None:
            x = np.minimum(x, self.ub)
        return x

    def violations(self, x: np.ndarray) -> dict:
        """How far ``x`` is outside the model, under the names the NLP route
        uses. The constraints are the caller's own functions, not the router's
        fit of them. ``NaN`` means not measured, never zero.
        """

        def outside(v, lo, hi) -> float:
            worst = 0.0
            for gap in (None if lo is None else lo - v, None if hi is None else v - hi):
                if gap is not None and gap.size:
                    worst = np.maximum(worst, np.max(gap))
            return float(worst)

        box = outside(x, self.lb, self.ub)
        rows = 0.0
        if self.g is not None:
            try:
                rows = outside(np.asarray(self.g(x), dtype=np.float64), self.cl, self.cu)
            except Exception:  # noqa: BLE001 - any user-callable failure
                rows = float("nan")
        return {
            "final_declared_constr_viol": float(np.maximum(box, rows)),
            "final_declared_box_viol": box,
        }


def _model_value(ex, res, x: np.ndarray) -> float:
    """The extracted model's objective at the reported ``x``."""
    if np.array_equal(x, res.x, equal_nan=True):
        return float(res.obj) + ex.obj_const
    val = float(ex.c @ x)
    if ex.P is not None:
        val += 0.5 * float(x @ (ex.P @ x))
    return val + ex.obj_const


def _solve_via_convex(
    ex,
    opts: dict,
    method: str = "ipm",
    objective=None,
    declared: _DeclaredModel = _DeclaredModel(),
) -> OptimizeResult:
    """Adapt a routed convex LP/QP solve back into an :class:`OptimizeResult`.

    The convex solver minimizes ``½xᵀPx + cᵀx`` and never sees the objective's
    degree-0 term, so ``ex.obj_const`` is added back to the model value (the
    same constant the CLI threads through ``run_convex_qp``). The result shape
    is identical to the NLP path so the router is transparent to callers.

    ``objective`` is the user's ``fun`` with ``args`` already bound. The
    reported ``fun`` is that callable evaluated at the returned ``x``, **not**
    the model value — see :func:`_objective_at_solution` (gh #939). The model's
    own value stays visible as ``info["obj_model"]``.

    ``declared`` picks the reported ``x`` and measures it. ``info["residuals"]``
    are the solver's, at the point it stopped at.
    """
    from .qp import solve_qp

    res = solve_qp(
        P=ex.P,
        c=ex.c,
        A=ex.A,
        b=ex.b,
        G=ex.G,
        h=ex.h,
        lb=ex.lb,
        ub=ex.ub,
        tol=opts.get("tol"),
        max_iter=opts.get("max_iter"),
        method=method,
    )
    x = declared.reported_x(res)
    model_val = _model_value(ex, res, x)
    # gh #880: ``optimal_inaccurate`` is a converged-to-acceptable solve, the
    # same convention the NLP arm uses (gh #119 / #123). See `QpResult.success`.
    success = res.status in ("optimal", "optimal_inaccurate")
    selector = (
        "qp-active-set"
        if method == "active-set"
        else ("lp-ipm" if ex.kind == "lp" else "qp-ipm")
    )
    fun_val, nfev = _objective_at_solution(
        objective,
        x,
        model_val,
        "nonconvex QP" if ex.kind == "nonconvex_qp" else "convex LP/QP",
    )
    message = _QP_STATUS_MESSAGE.get(res.status, res.status)
    return OptimizeResult(
        x=x,
        fun=fun_val,
        success=success,
        status=_QP_STATUS_CODE.get(res.status, 1),
        message=message,
        nit=int(res.iters),
        # The convex solver consumes the extracted quadratic form, not the
        # python callables, so no objective/gradient/Hessian callbacks fire
        # *during* the solve. The one `fun` call that does happen is the final
        # evaluation at the solution (gh #939), so `nfev` is 1 on this route
        # and 0 only when no objective was handed in. (The router's probe
        # evaluations are not counted here; they precede this function.)
        nfev=nfev,
        njev=0,
        nhev=0,
        info={
            "solver": selector,
            "problem_class": ex.kind,
            "obj_val": fun_val,
            # The extracted model's own value at `x`. Differencing it against
            # `obj_val` is how a caller sees the FD-extraction error that the
            # routed solve carried (gh #939).
            "obj_model": model_val,
            "obj_constant": ex.obj_const,
            "status": res.status,
            "status_msg": res.status,
            "iter_count": int(res.iters),
            "residuals": res.residuals,
            **declared.violations(x),
        },
    )


def _solve_via_socp(
    ex,
    opts: dict,
    objective=None,
    allow_nlp_fallback: bool = False,
    declared: _DeclaredModel = _DeclaredModel(),
) -> OptimizeResult | None:
    """Adapt a routed convex-QCQP solve (reformulated to a SOCP) back into an
    :class:`OptimizeResult`.

    Mirrors :func:`_solve_via_convex`: the conic solver minimizes
    ``½xᵀPx + cᵀx`` over the cone constraints and never sees the objective's
    degree-0 term, so ``ex.obj_const`` is added back to the model value (the
    same constant the CLI threads through ``run_convex_socp``). The result shape
    matches the NLP path so the router stays transparent to callers.

    It mirrors the gh #939 fix too, and for the same reason: this arm's ``P``,
    ``c`` and ``obj_const`` come out of the *same* finite-difference probe of
    the opaque ``fun`` (``_fit_objective``), so its model value is no more the
    user's objective than the QP arm's is. ``fun`` is ``objective(x)``; the
    model value stays visible as ``info["obj_model"]``.
    """
    from .qp import solve_socp

    res = solve_socp(
        P=ex.P,
        c=ex.c,
        A=ex.A,
        b=ex.b,
        G=ex.G,
        h=ex.h,
        cones=ex.cones,
        tol=opts.get("tol"),
        max_iter=opts.get("max_iter"),
    )
    # gh #1041: the CLI's `auto` re-solves a conic `NumericalFailure` on the
    # NLP path (a convex QCQP is also a valid NLP); `auto` here does the same.
    # Only that status: infeasibility verdicts were verified, and an iteration
    # limit is the budget the caller asked for. A forced `socp` keeps the
    # conic verdict, as on the CLI.
    if allow_nlp_fallback and res.status == "numerical_failure":
        warnings.warn(
            f"the conic (SOCP) solve returned no verified KKT point after "
            f"{int(res.iters)} iterations; a convex QCQP is also a valid NLP, "
            f"so it is being re-solved on the general NLP path. Pass "
            f"solver_selection='socp' to see the conic result instead.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    x = declared.reported_x(res)
    model_val = _model_value(ex, res, x)
    # gh #880: ``optimal_inaccurate`` is a converged-to-acceptable solve, the
    # same convention the NLP arm uses (gh #119 / #123). See `QpResult.success`.
    success = res.status in ("optimal", "optimal_inaccurate")
    fun_val, nfev = _objective_at_solution(objective, x, model_val, "convex SOCP")
    message = _QP_STATUS_MESSAGE.get(res.status, res.status)
    return OptimizeResult(
        x=x,
        fun=fun_val,
        success=success,
        status=_QP_STATUS_CODE.get(res.status, 1),
        message=message,
        nit=int(res.iters),
        # See ``_solve_via_convex``: the conic solver works on the extracted
        # cone program, so the python objective callbacks never fire during the
        # solve — the only `fun` call is the final evaluation at `x` (gh #939).
        nfev=nfev,
        njev=0,
        nhev=0,
        info={
            "solver": "socp",
            "problem_class": ex.kind,
            "obj_val": fun_val,
            # See ``_solve_via_convex``: the extracted model's own value at
            # `x`, kept so the FD-extraction error stays measurable (gh #939).
            "obj_model": model_val,
            "obj_constant": ex.obj_const,
            "status": res.status,
            "status_msg": message,
            "iter_count": int(res.iters),
            "residuals": res.residuals,
            **declared.violations(x),
        },
    )


def _any_constraint_without_jac(constraints) -> bool:
    """True if any scipy-style constraint dict omits ``'jac'`` (so its Jacobian
    is finite-differenced). Used to decide whether to warn (gh #123, D)."""
    if not constraints:
        return False
    if isinstance(constraints, (dict, LinearConstraint, NonlinearConstraint)):
        constraints = [constraints]
    return any(
        (isinstance(c, dict) and c.get("jac") is None)
        or (isinstance(c, NonlinearConstraint) and not callable(c.jac))
        for c in constraints
    )


def minimize(
    fun: Callable[[np.ndarray], float],
    x0: np.ndarray,
    args: tuple = (),
    jac: Callable | bool | str | None = None,
    hess: Callable | str | HessianUpdateStrategy | None = None,
    bounds: Sequence | None = None,
    constraints: Sequence | LinearConstraint | NonlinearConstraint | dict | None = None,
    callback: Callable | None = None,
    warm_start=None,
    **options: Any,
) -> OptimizeResult:
    """scipy.optimize.minimize-style facade over pounce.

    The signature mirrors scipy's ``_custom`` callable-method contract, which
    passes the arguments the caller left out as ``None`` through ``**options``;
    those are dropped. ``hessp`` is not supported: pass ``hess``. This makes
    ``pounce.minimize`` a drop-in target for
    ``scipy.optimize.minimize(method=pounce.minimize, ...)``.

    ``args``, ``jac`` and ``hess`` take SciPy's forms: a single extra argument
    need not be wrapped in a tuple, ``"2-point"``, ``"3-point"`` and ``"cs"``
    mean finite differences (always central ones) for ``jac`` and the
    limited-memory Hessian for ``hess``, as a ``HessianUpdateStrategy`` does,
    and ``hess`` may return a sparse matrix or a ``LinearOperator``.

    Solver routing mirrors the CLI's ``solver_selection`` but is **opt-in**:
    the default is the NLP backend, with no structure probing overhead. Pass
    ``solver_selection="auto"`` (or one of the explicit selectors) to enable
    routing. A linear or convex-quadratic objective with only linear constraints
    can be dispatched to the specialized convex LP/QP interior-point solver
    (``pounce.solve_qp``), a convex-quadratic objective/constraints problem (a
    convex QCQP) to the conic solver (``pounce.solve_socp``), and everything
    else falls through to the general NLP filter-IPM. Detection is conservative
    and validated against the true callables at held-out points, so a nonlinear
    problem is never silently sent to the convex solver.

    * ``"nlp"`` (default) — always use the NLP solver, skipping the probe;
    * ``"auto"`` — route LP/convex-QP to the convex QP solver, a convex QCQP to
      the conic solver, else NLP;
    * ``"lp-ipm"`` / ``"qp-ipm"`` — force the convex QP solver, raising
      ``ValueError`` if the problem is not detected as an LP / convex QP;
    * ``"socp"`` — force the conic solver, raising ``ValueError`` if the
      problem is not detected as a convex QCQP.

    Auto-routing has a cost: detection probes the opaque callables and
    finite-differences a quadratic model of the objective (and any
    constraints), which is ``O(n²)`` extra ``fun`` evaluations. That is why
    routing is opt-in — the default ``"nlp"`` skips the probe entirely, so a
    general NLP (or an expensive ``fun``) pays nothing. Pass
    ``solver_selection="auto"`` only when you want the convex/conic fast paths
    and accept the detection overhead on problems that fall through to NLP.

    A routed solve optimizes that extracted model, not ``fun`` itself, so the
    model's error is the real cost of the route. ``fun`` is evaluated once more
    at the returned point so ``res.fun`` is the objective at ``res.x`` rather
    than the model's value there (gh #939; the model's own value is kept as
    ``res.info["obj_model"]``, and differencing the two measures the drift).
    The same error also moves ``res.x``, which no extra evaluation can repair —
    an analytic ``jac`` removes one layer of the finite differencing, and
    ``solver_selection="nlp"`` all of it.

    A routed solve reads the options ``tol``, ``max_iter`` and
    ``honor_original_bounds`` and warns about any other. It solves the bounds as
    given, and can still end a rounding error outside one;
    ``honor_original_bounds="yes"`` returns ``x`` moved back inside, with ``fun``
    evaluated there.

    Like :func:`scipy.optimize.minimize`, this facade is **silent by default**.
    Pass ``disp=True`` for a concise log or an explicit ``print_level=N``
    (0–12) to control the NLP backend's IPM iteration table directly.

    Re-solves of a related problem can pass ``warm_start=`` a
    :class:`pounce.WarmStart` captured from a previous result
    (``WarmStart.from_info(res.x, res.info)``): it seeds the primal and
    dual iterates and sets the enabling warm-start options (see
    the initialization chapter of the docs). A warm start always runs on
    the NLP path — convex routing is skipped.
    """
    # Accept both calling conventions: scipy-style ``options={...}`` (one dict
    # argument) and the splatted ``**options`` form (kwargs absorbed by the
    # signature, as scipy's ``_custom`` dispatch sends them). Explicit kwargs
    # win over the legacy dict if both are supplied.
    legacy_options = options.pop("options", None)
    if legacy_options is not None and not isinstance(legacy_options, Mapping):
        # Silently discarding it would drop EVERY option the caller passed --
        # tolerances, iteration limits, solver_selection -- and still return a
        # plausible answer from the defaults. That is the gh #213 failure mode
        # one level up: the mistake is invisible because the solve succeeds.
        raise TypeError(
            f"options= must be a mapping, got {type(legacy_options).__name__}; "
            "all options would otherwise be silently ignored"
        )
    if isinstance(legacy_options, Mapping):
        options = {**dict(legacy_options), **options}

    # Promote a scalar / 0-d x0 to 1-D, matching scipy.optimize.minimize, so a
    # single-variable problem can be written ``minimize(f, 1.5)``.
    x0 = np.atleast_1d(_to_array(x0))
    if x0.ndim != 1:
        raise ValueError(f"'x0' must only have one dimension; got shape {x0.shape}")
    args, jac, hess = _normalize_callables(fun, args, jac, hess)
    # A non-finite starting point must never reach the solver. Every
    # convergence test is a comparison against a tolerance, and comparisons
    # against NaN are False -- including the ones that would have rejected the
    # iterate. The loop therefore fell straight through to "converged" at
    # iteration zero and returned `success=True, status=0,
    # message="Solve_Succeeded", fun=nan, nit=0`, which is the most dangerous
    # possible response: a caller checking `success` is told the solve worked.
    # Reproduced with analytic `jac`, with finite-difference gradients, with
    # equality constraints, and on forced `solver_selection="nlp"`; it was
    # masked only when `bounds` were supplied, because clipping repaired x0.
    # See gh #275.
    bad = np.where(~np.isfinite(x0))[0]
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"x0[{i}] is {x0[i]}; the starting point must be finite. "
            f"(A non-finite x0 silently defeats the convergence test -- every "
            f"comparison against NaN is False -- so the solve would report "
            f"success at iteration 0 with a NaN objective.)"
        )
    n = x0.size
    lb, ub = _normalize_bounds(bounds, n)
    m, g_combined, jac_combined, cl, cu, jac_rows, jac_cols = _wrap_constraints(
        constraints, n, x0
    )

    # Capture the option keys the *user* actually passed, before we pop routing
    # keys or inject `disp`/`print_level` defaults below. The convex routers
    # honor only a subset, so this lets us warn about the rest (L48) instead of
    # silently discarding them.
    requested_opt_keys = set(options)

    # Solver routing (mirrors the CLI's `solver_selection`). Pop routing keys
    # so the remainder of `options` flows to the NLP backend. The default is
    # `"nlp"` (no probe) — opt in to `"auto"` to enable structure detection.
    selection = str(options.pop("solver_selection", "nlp")).lower()
    # Validate against the registry rather than letting an unrecognized value
    # fall through to the NLP path. Silently substituting a different engine
    # than the caller named is the worst failure mode here: it still returns a
    # correct answer on easy problems, so a typo (`qp_ipm`) or a selector this
    # facade does not implement is invisible until someone benchmarks or ships
    # the wrong solver. The CLI rejects these with OPTION_INVALID; match it.
    # (gh #213)
    if selection not in _SOLVER_SELECTION_VALUES:
        raise ValueError(
            f"solver_selection={selection!r} is not a valid selector; "
            f"expected one of {sorted(_SOLVER_SELECTION_VALUES)}"
        )
    route_tol = float(options.pop("route_tol", 1e-5))
    if warm_start is not None and selection != "nlp":
        warnings.warn(
            "pounce.minimize: warm_start= runs on the NLP path; "
            f"solver_selection={selection!r} is ignored for this solve.",
            stacklevel=2,
        )
        selection = "nlp"
    # scipy.optimize.minimize is silent unless `disp=True`; match that. pounce's
    # NLP backend otherwise prints a full IPM iteration table by default (and
    # the log is written from Rust to fd 1, so Python stdout redirection can't
    # catch it). Default print_level to 0 (silent) unless the caller passes an
    # explicit print_level or scipy-style disp=True. (#115)
    disp = bool(options.pop("disp", False))
    options.setdefault("print_level", 5 if disp else 0)

    if selection != "nlp" and m > 0:
        # The router's `_linear_constraints` expects a dense `m × n` Jacobian
        # from `jac_combined(x)`. Our `_wrap_constraints` returns a flat
        # nnz-length value vector instead. Materialize a dense view here only
        # when routing is on, so the no-route path pays nothing.
        def _jac_combined_dense(
            x, _vals=jac_combined, _r=jac_rows, _c=jac_cols, _m=m, _n=n
        ):
            out = np.zeros((_m, _n), dtype=np.float64)
            out[_r, _c] = _vals(x)
            return out

        router_jac_combined = _jac_combined_dense
    else:
        router_jac_combined = jac_combined  # value-vec; never read when nlp

    # Bind the objective's extra `args` into `fun`/`jac`/`hess` before handing
    # them to the routers, which probe them as bare `f(x)`. The NLP path below
    # applies `args` itself (`fun(x, *args)`), but the router copies would
    # otherwise call the raw callables without `args` — so a parameterized
    # convex objective either never routes (auto falls back to NLP) or is
    # wrongly rejected as "not convex" under a forced solver_selection. (#196
    # sibling: a user input silently not honored on the convex route.)
    def _bind_args(f):
        if f is None or not args:
            return f
        return lambda x, _f=f, _a=args: _f(x, *_a)

    # Normalize the *spelling* of the gradient for the routers, which probe
    # `fun` as a bare `f(x) -> float` and `jac` as `g(x) -> vector`. Two scipy
    # spellings do not fit that shape:
    #
    #   * `jac=True` — `fun(x, *args)` returns the pair `(f, grad)`, and `jac`
    #     is the bare bool. Handing those to the routers makes both probes
    #     blow up (a tuple where a float belongs; a non-callable `True`), and
    #     the routers' catch-all turns any probe failure into "not convex".
    #   * `jac=False` — scipy's "no gradient, use finite differences" spelling.
    #     `False` is not `None`, so it too would reach the routers as a
    #     non-callable and fail every probe.
    #
    # Either way the same convex QP that routes fine under `jac=callable` is
    # wrongly rejected: `solver_selection="auto"` silently falls back to the
    # NLP solver, and a forced convex selector raises `ValueError` on a problem
    # that satisfies its documented precondition. Same defect class as the
    # `args` binding above — a user input the convex route does not honor.
    # (#750)
    def _split_fun_and_grad():
        """Router `(fun, jac)` for `jac=True`, splitting the cached pair."""
        pair_cache: dict[bytes, tuple[float, np.ndarray]] = {}

        def pair(x):
            key = np.asarray(x, dtype=np.float64).tobytes()
            hit = pair_cache.get(key)
            if hit is None:
                f, g = fun(x, *args)
                # Copy the gradient: a `fun` that reuses one output buffer
                # across calls would otherwise mutate earlier cache entries in
                # place (same hazard `_point_cache` guards against).
                hit = (_scalar_value(f), _to_array(g).ravel().copy())
                pair_cache[key] = hit
            return hit

        return lambda x: pair(x)[0], lambda x: pair(x)[1]

    if jac is True:
        route_fun, route_jac = _split_fun_and_grad()
    else:
        def route_fun(x):
            return _scalar_value(fun(x, *args))
        # `jac=False`/`None` both mean "no analytic gradient"; the routers
        # finite-difference `fun` when `jac is None`.
        route_jac = _bind_args(jac) if callable(jac) else None

    # Wrap router callables in one shared point-cache (M34): the LP/QP and SOCP
    # routers probe an identical point set (same seed), so caching makes the
    # second router's probes cache hits instead of re-evaluating the objective.
    # Only these router copies are cached; the NLP fallback below still calls
    # the original `fun`/`jac`/… so the actual solve is unaffected.
    route_kw = {
        "fun": _point_cache(route_fun),
        "jac": _point_cache(route_jac),
        "hess": _point_cache(_bind_args(hess)),
        "lb": lb,
        "ub": ub,
        "m": m,
        "g_combined": _point_cache(g_combined),
        "jac_combined": _point_cache(router_jac_combined),
        "cl": cl,
        "cu": cu,
        "x0": x0,
        "rtol": route_tol,
        "fd_rows": getattr(jac_combined, "fd_rows", None) if m > 0 else None,
    }
    if selection != "nlp":
        from .qp import _yes_no

        # Any letter case, as the NLP route reads it.
        honor = options.get("honor_original_bounds")
        honor = _yes_no(
            honor.lower() if isinstance(honor, str) else honor,
            "honor_original_bounds",
            "pounce.minimize",
        )
        declared = _DeclaredModel(
            lb=lb,
            ub=ub,
            g=route_kw["g_combined"] if m > 0 else None,
            cl=cl,
            cu=cu,
            honor=bool(honor),
        )

    def _hidden_hint() -> str:
        # gh #1169: a large constant term in `fun` rounds away its shape, so
        # differencing `fun` cannot classify it. Only an objective without
        # `jac` is read that way; with `jac` the router never differences it.
        if route_jac is not None:
            return ""
        hidden = constant_term_hides_structure(route_kw["fun"], x0, lb, ub)
        if hidden is None:
            return ""
        mag, spread = hidden
        return (
            f" The objective is ~{mag:.1e} but varies by only {spread:.1e} "
            "across the probed region, so its constant term hides its shape at "
            "double precision and finite differences cannot classify it. "
            "Subtract the constant from `fun`, or pass `jac`."
        )

    # Options the dedicated convex (LP/QP/SOCP) routers actually honor; the
    # routing key and tolerance are consumed here, not "ignored". Everything
    # else the user passed (e.g. `print_level`, `disp`, `acceptable_tol`) has
    # no effect on the convex path, so warn rather than drop silently (L48).
    # `disp` is deliberately NOT in this set: `_solve_via_convex` /
    # `_solve_via_socp` do not read it, so `disp=True` is dropped on the convex
    # routes and must trigger the warning below.
    _CONVEX_HONORED = {
        "solver_selection",
        "route_tol",
        "tol",
        "max_iter",
        "honor_original_bounds",
    }

    def _warn_convex_dropped_opts(route_name: str) -> None:
        ignored = sorted(requested_opt_keys - _CONVEX_HONORED)
        if hess is not None:
            ignored.append("hess (argument)")
        # The convex/SOCP routers consume the extracted quadratic form directly
        # and never call back into Python, so a user `callback` would never fire
        # on this route. It is a named argument (not in `options`), so the set
        # diff above cannot catch it — surface it explicitly rather than let it
        # be silently dropped (issue #196, related). Pass solver_selection='nlp'
        # to keep the callback firing.
        if callback is not None:
            ignored.append("callback (argument)")
        if ignored:
            warnings.warn(
                f"pounce.minimize routed this problem to the dedicated {route_name} "
                "solver, which honors only 'tol', 'max_iter' and "
                "'honor_original_bounds'. These were ignored: "
                f"{ignored}. Pass solver_selection='nlp' to force the general NLP "
                "solver, which honors them.",
                stacklevel=2,
            )

    if selection in ("auto", "lp-ipm", "qp-ipm", "qp-active-set"):
        # `qp-active-set` is the one selector with an engine for a nonconvex
        # QP: `pounce-qp` controls the inertia of the reduced Hessian (gh #786)
        # and second-order-certifies the point before calling it optimal
        # (gh #848). Every other route here requires a
        # PSD Hessian, and `auto` deliberately keeps sending a nonconvex QP to
        # the NLP solver — the detection is our inference, so the general path
        # is the safer default for it.
        extract = classify_and_extract(
            **route_kw, allow_indefinite=selection == "qp-active-set"
        )
        if selection == "lp-ipm" and (extract is None or extract.kind != "lp"):
            raise ValueError(
                "solver_selection='lp-ipm' but the problem was not detected as "
                "a linear program (linear objective + linear constraints)" + _hidden_hint()
            )
        if selection == "qp-ipm" and extract is None:
            raise ValueError(
                "solver_selection='qp-ipm' but the problem was not detected as "
                "a convex LP/QP (convex-quadratic objective + linear constraints)" + _hidden_hint()
            )
        if selection == "qp-active-set" and extract is None:
            # Matches the CLI, which refuses the selector on a class the QP
            # extractor cannot represent rather than quietly running a
            # different algorithm. Callers who genuinely want the SQP outer
            # loop on an arbitrary NLP should ask for it by name.
            raise ValueError(
                "solver_selection='qp-active-set' but the problem was not "
                "detected as an LP/QP with linear constraints (the Hessian may "
                "be indefinite; the constraints may not be). For the active-set "
                "SQP outer loop on a general NLP, pass "
                "algorithm='active-set-sqp' instead." + _hidden_hint()
            )
        if extract is not None:
            _warn_convex_dropped_opts(
                "nonconvex QP" if extract.kind == "nonconvex_qp" else "convex LP/QP"
            )
            return _solve_via_convex(
                extract,
                options,
                method="active-set" if selection == "qp-active-set" else "ipm",
                # The user's objective, `args` already bound — the routed
                # result's `fun` is this evaluated at the returned `x`, not the
                # finite-differenced model's value (gh #939).
                objective=route_fun,
                declared=declared,
            )
        # Auto: an LP/QP wasn't found — try a convex QCQP before giving up to
        # the NLP solver (a quadratic *constraint* lands here, not above).
        if selection == "auto":
            socp = classify_and_extract_socp(**route_kw)
            if socp is not None:
                _warn_convex_dropped_opts("convex SOCP")
                routed = _solve_via_socp(
                    socp,
                    options,
                    objective=route_fun,
                    allow_nlp_fallback=True,
                    declared=declared,
                )
                if routed is not None:
                    return routed
    elif selection == "socp":
        socp = classify_and_extract_socp(**route_kw)
        if socp is None:
            raise ValueError(
                "solver_selection='socp' but the problem was not detected as a "
                "convex QCQP (convex-quadratic objective and/or constraints, all "
                "convex, with only linear equalities)" + _hidden_hint()
            )
        _warn_convex_dropped_opts("convex SOCP")
        return _solve_via_socp(
            socp, options, objective=route_fun, declared=declared
        )

    if selection == "auto":
        hint = _hidden_hint()
        if hint:
            warnings.warn(
                "pounce.minimize did not route this problem to a convex solver "
                "and is solving it as a general NLP." + hint,
                stacklevel=2,
            )

    problem, _problem_obj, eval_counters = _prepare_nlp(
        fun=fun,
        n=n,
        m=m,
        args=args,
        jac=jac,
        hess=hess,
        constraints=constraints,
        g_combined=g_combined,
        jac_combined=jac_combined,
        jac_rows=jac_rows,
        jac_cols=jac_cols,
        lb=lb,
        ub=ub,
        cl=cl,
        cu=cu,
        callback=callback,
        options=options,
    )

    # Pass warm_start only when set: test doubles (and any cyipopt-style
    # stand-in) may not accept the keyword.
    if warm_start is not None:
        x, info = problem.solve(x0=x0, warm_start=warm_start)
    else:
        x, info = problem.solve(x0=x0)
    return _result_from_info(x, info, eval_counters, options)


def _prepare_nlp(
    *,
    fun,
    n,
    m,
    args,
    jac,
    hess,
    constraints,
    g_combined,
    jac_combined,
    jac_rows,
    jac_cols,
    lb,
    ub,
    cl,
    cu,
    callback,
    options,
    facade="pounce.minimize",
):
    """Build the ``Problem`` the NLP path solves, and its eval counters.

    Extracted from :func:`minimize` so a caller that drives the solver
    itself — :func:`pounce.race_starts`, which holds one
    :class:`pounce.Solver` session per candidate across racing rounds —
    constructs *exactly* the same problem, warnings and option
    translation included, instead of a lookalike that drifts.

    Returns ``(problem, problem_obj, eval_counters)``. `options` must
    already be drained of the routing keys (``solver_selection``,
    ``route_tol``, ``disp``); everything left is translated and applied.
    """
    eval_counters: dict[str, int] = {"nfev": 0, "njev": 0, "nhev": 0}
    args, jac, hess = _normalize_callables(fun, args, jac, hess)

    # A user-supplied ``hess`` equals the Lagrangian Hessian (so the IPM can use
    # it directly) when unconstrained or when *every* constraint is linear — then
    # the constraint-curvature term ``Σ λᵢ ∇²gᵢ`` vanishes. We rely only on the
    # declared ``LinearConstraint`` type (no probing).
    constraints_all_linear = _all_linear_constraints(constraints)

    # (D, gh #123) The NLP path finite-differences any derivative the caller
    # did not supply. FD derivatives are slower and less accurate, and on a
    # tight solve can stall just short of the tolerance and report
    # ``success=False`` at the true optimum. Warn once — naming the remedies —
    # rather than degrading silently. (scipy.optimize.minimize is silent here;
    # pounce deliberately is not, because this is the #1 source of confusing
    # "failed at the right answer" reports.)
    fd_targets = []
    if jac is None or jac is False:
        fd_targets.append("the objective gradient (pass jac=...)")
    if m > 0 and _any_constraint_without_jac(constraints):
        fd_targets.append(
            "constraint Jacobian(s) (pass a callable 'jac' in each constraint)"
        )
    if fd_targets:
        warnings.warn(
            f"{facade} is approximating "
            + " and ".join(fd_targets)
            + " by finite differences. This is slower and less accurate than "
            "analytic derivatives. For a faster, more robust solve supply them "
            "directly, or use the autodiff frontends pounce.jax / pounce.torch.",
            stacklevel=3,
        )

    # (L48) The NLP wrapper can only supply the *objective* Hessian; for
    # *nonlinear* constraints it has no way to assemble the constraint-curvature
    # term ``Σ λᵢ ∇²gᵢ`` the IPM needs for the full Lagrangian Hessian, so a
    # supplied ``hess`` is dropped (L-BFGS fallback). With all-linear constraints
    # that term is zero, so ``hess`` IS the Lagrangian Hessian and is used —
    # no warning. Warn only for the genuinely-nonlinear case.
    if hess is not None and m > 0 and not constraints_all_linear:
        warnings.warn(
            f"{facade} ignores the supplied 'hess' when nonlinear "
            "constraints are present: the wrapper cannot form the "
            "constraint-curvature term of the Lagrangian Hessian, so the solver "
            "uses an L-BFGS approximation. The objective Hessian is used for "
            "unconstrained problems and problems with only linear constraints.",
            stacklevel=3,
        )

    problem_obj = _build_problem_obj(
        fun=fun,
        n=n,
        m=m,
        args=args,
        jac=jac,
        hess=hess,
        g=g_combined,
        jac_g=jac_combined,
        jac_rows=jac_rows,
        jac_cols=jac_cols,
        callback=callback,
        eval_counters=eval_counters,
        constraints_all_linear=constraints_all_linear,
    )

    problem = Problem(
        n=n,
        m=m,
        problem_obj=problem_obj,
        lb=lb,
        ub=ub,
        cl=cl,
        cu=cu,
    )
    # ``options`` was already drained of routing keys (`solver_selection`,
    # `route_tol`) and ``disp`` above, so only genuine solver options reach
    # the NLP backend. Drop None-valued kwargs (scipy's ``_custom`` dispatch
    # always sends ``hessp=None``, ``bounds=None``, etc.; absorbed here when
    # undeclared on the signature). Real Ipopt option misses still surface as
    # ``RuntimeError`` from ``problem.solve()`` — by design.
    translated = {}
    for k, v in options.items():
        if v is None:
            continue
        if k == "hessp":
            raise ValueError(
                "pounce.minimize does not support 'hessp' (Hessian-vector products); "
                "pass 'hess', or neither for a limited-memory Hessian")
        ipopt_k, ipopt_v = _translate_option(k, v)
        translated[ipopt_k] = ipopt_v
    # Validate ``tol`` / ``max_iter`` with the SAME shared guard the convex
    # entry points use (``solve_qp`` / ``solve_socp`` via
    # ``qp._validate_solver_opts``), so every route into the solver rejects an
    # unsatisfiable tolerance identically. The Ipopt backend already rejects
    # ``tol <= 0`` / NaN and a negative ``max_iter`` (OPTION_INVALID), but it
    # silently *accepts* a non-finite ``tol=inf`` and any ``tol >= 1`` and then
    # returns ``success=True`` at the non-stationary starting-band iterate
    # (gh #325) — the exact ``tol >= 1`` failure mode #277 closed on the convex
    # surfaces. Validating the translated values also covers the scipy aliases
    # (``gtol`` / ``ftol`` / ``xtol`` → ``tol``, ``maxiter`` → ``max_iter``).
    from .qp import _validate_solver_opts

    _validate_solver_opts(translated.get("tol"), translated.get("max_iter"), facade)
    for ipopt_k, ipopt_v in translated.items():
        problem.add_option(ipopt_k, ipopt_v)
    return problem, problem_obj, eval_counters


def _result_from_info(x, info, eval_counters, options) -> OptimizeResult:
    """Assemble the :class:`OptimizeResult` for one NLP solve.

    Shared with :func:`pounce.race_starts`, whose candidates must be
    indistinguishable from a :func:`minimize` result — including the
    ``success`` upgrade below, which is the whole reason this is one
    function and not two.
    """
    # (E, gh #119 / #123) Judge success on the final KKT error, not the exit
    # status enum alone. Ipopt-family solvers report a non-success status (e.g.
    # ``Search_Direction_Becomes_Too_Small``, code 3) when progress stalls — but
    # a stall at a point whose overall NLP error is already at the acceptable
    # tolerance is a converged solve, not a failure. cyipopt/scipy treat such a
    # point as a success; so do we. ``final_kkt_error`` is the unscaled overall
    # NLP error at the final iterate (exposed from the Rust SolveStatistics); it
    # is NaN on paths that never computed it, which ``np.isfinite`` filters out.
    status_code = int(info["status"])
    acceptable_tol = float(options.get("acceptable_tol", _DEFAULT_ACCEPTABLE_TOL))
    kkt_error = float(info.get("final_kkt_error", float("nan")))
    success = status_code in _NLP_SUCCESS_STATUS or (
        status_code not in _NO_KKT_FALLBACK_STATUS
        and np.isfinite(kkt_error)
        and kkt_error <= acceptable_tol
    )
    return OptimizeResult(
        x=np.asarray(x),
        fun=float(info["obj_val"]),
        success=success,
        status=status_code,
        message=str(info["status_msg"]),
        nit=int(info["iter_count"]),
        nfev=int(eval_counters["nfev"]),
        njev=int(eval_counters["njev"]),
        nhev=int(eval_counters["nhev"]),
        # Solve wall-clock total and its per-subsystem breakdown (seconds),
        # surfaced top-level for discoverability (pounce#180 item 3). The
        # full breakdown dict — objective / gradient / constraint /
        # Jacobian / Lagrangian-Hessian eval time and the linear-algebra
        # factorization-vs-back-solve split — is also in ``info["timing"]``.
        wall_time=float(info.get("wall_time", float("nan"))),
        timing=dict(info.get("timing", {})),
        info=dict(info),
    )
