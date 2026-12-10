"""pounce#607 — warm-start artifacts carry the model they belong to, and
warm-start options are scoped to the call that asked for them.

Two independent failures lived in `python/pounce/_warm_start.py`:

1. Applying a warm start called `add_option` on the *persistent* Problem.
   `add_option` is append-only, so the seven enabling options stayed set
   for every later `solve` on that object. On the HS071 fixture below
   that took an ordinary cold solve from 17 iterations to 24 — the right
   answer down a longer trajectory, which is precisely the class of
   regression gh#544 shipped and the fixture sweep exists to catch.

2. A serialized `WarmStart` recorded arrays and four floats. Replayed
   against a model whose variables had been reordered it produced
   objective 16.3801 where the truth is 17.0140, with nothing raised
   and nothing warned.

The tests here pin both, plus the migration path for artifacts written
before the schema existed.
"""

import dataclasses
import os
import warnings

os.environ.setdefault("RUST_LOG", "off")

import numpy as np
import pytest

import pounce
from pounce._warm_start_schema import ORDERING_UNVERIFIED_NOTE
from pounce import (
    WarmStart,
    WarmStartCompatibilityError,
    WarmStartCompatibilityWarning,
    WarmStartLegacyWarning,
)


# ---------------------------------------------------------------------------
# HS071 and structural variants of it
# ---------------------------------------------------------------------------
class HS071:
    """min x0*x3*(x0+x1+x2) + x2  s.t. prod(x) >= 25, |x|^2 == 40.

    `perm[k]` is the index in the canonical ordering that sits at
    position k here, so `HS071(perm=[2, 0, 3, 1])` is the same
    mathematics with its variables shuffled.
    """

    def __init__(self, perm=None):
        self.perm = np.arange(4) if perm is None else np.asarray(perm)
        self.inv = np.argsort(self.perm)

    def _orig(self, x):
        return np.asarray(x)[self.inv]

    def objective(self, x):
        y = self._orig(x)
        return y[0] * y[3] * (y[0] + y[1] + y[2]) + y[2]

    def gradient(self, x):
        y = self._orig(x)
        g = np.array([
            y[0] * y[3] + y[3] * (y[0] + y[1] + y[2]),
            y[0] * y[3],
            y[0] * y[3] + 1.0,
            y[0] * (y[0] + y[1] + y[2]),
        ])
        return g[self.perm]

    def constraints(self, x):
        y = self._orig(x)
        return np.array([np.prod(y), np.dot(y, y)])

    def jacobianstructure(self):
        return (np.repeat([0, 1], 4), np.tile([0, 1, 2, 3], 2))

    def jacobian(self, x):
        y = self._orig(x)
        j = np.array([
            y[1] * y[2] * y[3], y[0] * y[2] * y[3],
            y[0] * y[1] * y[3], y[0] * y[1] * y[2],
        ])
        return np.concatenate([j[self.perm], (2 * y)[self.perm]])


class HS071ExtraNonzero(HS071):
    """Same mathematics, one extra declared structural entry."""

    def jacobianstructure(self):
        rows, cols = super().jacobianstructure()
        return (np.append(rows, 0), np.append(cols, 0))

    def jacobian(self, x):
        return np.append(super().jacobian(x), 0.0)


X0 = np.array([1.0, 5.0, 5.0, 1.0])
X0_FAR = np.array([4.9, 4.9, 4.9, 4.9])
VAR_IDS = ["v0", "v1", "v2", "v3"]
CON_IDS = ["prod", "sumsq"]


def make(obj=None, ub=5.0, n=4, **opts):
    p = pounce.Problem(
        n=n, m=2, problem_obj=HS071() if obj is None else obj,
        lb=[1.0] * n, ub=[ub] * n, cl=[25.0, 40.0], cu=[2e19, 40.0],
    )
    p.add_option("tol", 1e-8)
    p.add_option("print_level", 0)
    for k, v in opts.items():
        p.add_option(k, v)
    return p


def cold():
    p = make()
    x, info = p.solve(x0=X0)
    return p, x, info


def signed(**kw):
    p, x, info = cold()
    return WarmStart.from_info(x, info, problem=p, **kw)


# ---------------------------------------------------------------------------
# 1. warm-start options are scoped to the call
# ---------------------------------------------------------------------------
def test_warm_options_do_not_leak_into_the_next_ordinary_solve():
    ws = signed()
    _, pristine = make().solve(x0=X0_FAR)

    reused = make()
    reused.solve(warm_start=ws)
    _, after = reused.solve(x0=X0_FAR)

    assert after["iter_count"] == pristine["iter_count"]
    assert after["obj_val"] == pytest.approx(pristine["obj_val"])


def test_warm_options_are_restored_even_when_the_solve_raises():
    ws = signed()
    _, pristine = make().solve(x0=X0_FAR)

    p = make()
    with pytest.raises(ValueError):
        # A wrong-length explicit seed fails inside solve preparation,
        # after the overlay is installed. Without the `finally` restore
        # the options survive the failed call.
        p.solve(warm_start=ws, lagrange=np.zeros(99))
    _, after = p.solve(x0=X0_FAR)

    assert after["iter_count"] == pristine["iter_count"]


def test_overlay_restores_the_exact_option_list():
    """The overlay is a snapshot/restore of the whole option list, not a
    hand-maintained list of names to unset — so an option the warm start
    introduces is removed, and one the caller had set is put back at its
    own value."""
    ws = signed()
    p = make()
    p.add_option("mu_init", 0.5)          # caller's own value for a key
    p.add_option("max_iter", 300)         # the warm start does not touch
    before = p.options_snapshot()

    p.solve(warm_start=ws)

    assert p.options_snapshot() == before
    strs, nums, ints = p.options_snapshot()
    assert dict(nums)["mu_init"] == 0.5
    assert dict(ints)["max_iter"] == 300
    assert "warm_start_init_point" not in dict(strs)


def test_scoped_overlay_covers_whatever_options_returns():
    """Nothing in the wrapper enumerates option names, so a key added to
    the recipe later is scoped by construction."""
    ws = signed()
    ws_opts = dict(ws.options())
    p = make()
    empty = p.options_snapshot()

    class Extra(WarmStart):
        def options(self):
            out = dict(super().options())
            out["bound_mult_init_val"] = 2.0
            return out

    extra = Extra(**{f.name: getattr(ws, f.name) for f in dataclasses.fields(ws)})
    assert "bound_mult_init_val" not in ws_opts
    p.solve(warm_start=extra)
    assert p.options_snapshot() == empty


# ---------------------------------------------------------------------------
# 2. a compatible round trip stays lossless
# ---------------------------------------------------------------------------
def test_round_trip_is_lossless_and_still_warm(tmp_path):
    p, cold_x, cold_info = cold()
    ws = WarmStart.from_info(cold_x, cold_info, problem=p,
                             var_ids=VAR_IDS, con_ids=CON_IDS,
                             bound_push=1e-8)
    path = tmp_path / "state.npz"
    ws.save(path)
    back = WarmStart.load(path)

    for name in ("x", "lagrange", "zl", "zu"):
        np.testing.assert_array_equal(getattr(back, name), getattr(ws, name))
    assert back.mu == ws.mu
    assert back.bound_push == 1e-8
    assert back.signature == ws.signature
    assert back.signature.var_ids == tuple(VAR_IDS)
    assert back.compat == "strict"
    assert back.replay == "exact"
    assert back.schema_version == 2

    warm_x, warm_info = make().solve(warm_start=back)
    assert warm_info["iter_count"] < cold_info["iter_count"]
    np.testing.assert_allclose(warm_x, cold_x, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. incompatible replays are refused with a report, before the solver
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("facet,factory", [
    ("bounds", lambda: make(ub=4.0)),
    ("sparsity", lambda: make(obj=HS071ExtraNonzero())),
    ("scaling", lambda: make(nlp_scaling_method="none")),
    ("algorithm", lambda: make(algorithm="active-set-sqp")),
    ("model", lambda: make(fixed_variable_treatment="relax_bounds")),
])
def test_incompatible_replay_is_refused(facet, factory):
    ws = signed()
    with pytest.raises(WarmStartCompatibilityError) as e:
        factory().solve(warm_start=ws)
    report = str(e.value)
    assert f"  - {facet}:" in report
    assert "re-capture against this problem" in report
    assert "ws.reindex(prob)" in report


def test_dimension_mismatch_is_refused_before_the_solver():
    ws = signed()
    with pytest.raises(WarmStartCompatibilityError) as e:
        make(n=5).solve(x0=np.full(5, 2.0), warm_start=ws)
    assert "n: captured 4, target 5" in str(e.value)


def test_reordered_variables_are_refused_when_ids_are_supplied():
    """A permutation of a model with a uniform box and a dense jacobian
    leaves every structural *digest* bit-identical. Replaying through it
    produced objective 16.3801 against a true 17.0140 before pounce#607.

    A caller who names the ordering gets a refusal that says so. (Since
    pounce#621 a caller who names nothing also gets one, from the model
    probe — that is `test_reordered_variables_are_refused_without_any_
    var_ids` below; this test pins the named-ordering diagnosis, which
    is the more useful of the two because it is the one `reindex` can
    act on.)
    """
    perm = [2, 0, 3, 1]
    ws = signed(var_ids=VAR_IDS, con_ids=CON_IDS)
    target = make(obj=HS071(perm=perm))

    # The digests alone still cannot see it — that has not changed, and
    # is why the probe had to be added rather than a digest widened.
    assert (pounce.ProblemSignature.from_problem(make(), probe=False)
            == pounce.ProblemSignature.from_problem(target, probe=False))

    with pytest.raises(WarmStartCompatibilityError) as e:
        target.solve(warm_start=ws,
                     var_ids=[VAR_IDS[i] for i in perm], con_ids=CON_IDS)
    assert "var_ids: identifiers differ" in str(e.value)


def test_a_different_model_with_the_same_shape_is_refused():
    class Other(HS071):
        def objective(self, x):
            return float(np.sum((np.asarray(x) - 2.0) ** 2))

        def gradient(self, x):
            return 2.0 * (np.asarray(x) - 2.0)

    # Same n, m, bounds and declared sparsity; different bounds digest is
    # not what catches it, so make the boxes identical and lean on the
    # model facet by changing an option that redefines the model.
    ws = signed()
    with pytest.raises(WarmStartCompatibilityError):
        make(obj=Other(), bound_relax_factor=0.0).solve(warm_start=ws)


def test_describe_compatibility_reports_without_raising():
    ws = signed()
    assert "compatible" in ws.describe_compatibility(make())
    report = ws.describe_compatibility(make(ub=4.0))
    assert "bounds:" in report and "resolve it by one of" in report


# ---------------------------------------------------------------------------
# 4. strict / warn / unsafe
# ---------------------------------------------------------------------------
def test_warn_mode_reports_and_proceeds():
    ws = signed()
    with pytest.warns(WarmStartCompatibilityWarning, match="bounds:"):
        make(ub=4.0).solve(warm_start=ws, compat="warn")


def test_unsafe_mode_is_silent():
    import warnings as _w

    ws = signed()
    with _w.catch_warnings():
        _w.simplefilter("error")
        make(ub=4.0).solve(warm_start=ws, compat="unsafe")


def test_mode_stored_on_the_artifact_is_honored(tmp_path):
    p, x, info = cold()
    ws = WarmStart.from_info(x, info, problem=p, compat="warn")
    path = tmp_path / "warn.npz"
    ws.save(path)
    with pytest.warns(WarmStartCompatibilityWarning):
        make(ub=4.0).solve(warm_start=WarmStart.load(path))
    # ...and `load(compat=...)` overrides it.
    with pytest.raises(WarmStartCompatibilityError):
        make(ub=4.0).solve(warm_start=WarmStart.load(path, compat="strict"))


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="compat"):
        WarmStart(x=np.zeros(4), compat="lenient")


def test_replay_kwargs_need_a_warm_start():
    for kw in ({"compat": "warn"}, {"var_ids": VAR_IDS}, {"con_ids": CON_IDS}):
        with pytest.raises(TypeError, match="warm_start="):
            make().solve(x0=X0, **kw)


# ---------------------------------------------------------------------------
# 5. legacy artifacts
# ---------------------------------------------------------------------------
def _write_v1(path, ws):
    """Exactly what `save` wrote before pounce#607: arrays and a 4-wide
    numeric `_meta` row, no schema key."""
    payload = {"x": ws.x, "_meta": np.array([ws.mu, ws.bound_push,
                                             np.nan, ws.mu_init_fallback])}
    for key in ("lagrange", "zl", "zu"):
        v = getattr(ws, key)
        if v is not None:
            payload[key] = v
    np.savez(path, **payload)


def test_legacy_artifact_loads_replays_and_says_it_is_unverified(tmp_path):
    p, cold_x, cold_info = cold()
    path = tmp_path / "legacy.npz"
    _write_v1(path, WarmStart.from_info(cold_x, cold_info))

    ws = WarmStart.load(path)
    assert ws.schema_version == 1
    assert ws.signature is None
    assert ws.origin == "file"

    with pytest.warns(WarmStartLegacyWarning, match="schema v1"):
        warm_x, warm_info = make().solve(warm_start=ws)
    # It still warm-starts: the migration is about provenance, not payload.
    assert warm_info["iter_count"] < cold_info["iter_count"]
    np.testing.assert_allclose(warm_x, cold_x, atol=1e-6)


def test_legacy_artifact_still_cannot_be_replayed_at_the_wrong_size(tmp_path):
    p, cold_x, cold_info = cold()
    path = tmp_path / "legacy.npz"
    _write_v1(path, WarmStart.from_info(cold_x, cold_info))
    with pytest.raises(WarmStartCompatibilityError, match="n: captured 4"):
        make(n=5).solve(x0=np.full(5, 2.0), warm_start=WarmStart.load(path))


def test_migrate_signs_a_legacy_artifact(tmp_path):
    p, cold_x, cold_info = cold()
    path = tmp_path / "legacy.npz"
    _write_v1(path, WarmStart.from_info(cold_x, cold_info))
    legacy = WarmStart.load(path)

    target = make()
    migrated = legacy.migrate(target, var_ids=VAR_IDS, con_ids=CON_IDS)
    assert migrated.schema_version == 2
    assert migrated.signature.var_ids == tuple(VAR_IDS)
    assert migrated.source_signature is None

    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")           # no legacy warning any more
        target.solve(warm_start=migrated)
    # ...and it is now a real signature, so it still refuses a bad target.
    with pytest.raises(WarmStartCompatibilityError):
        make(ub=4.0).solve(warm_start=migrated)


def test_migrate_refuses_to_resize():
    ws = signed()
    with pytest.raises(WarmStartCompatibilityError, match="does not resize"):
        ws.migrate(make(n=5))


def test_in_memory_unsigned_state_stays_silent():
    """The pre-#607 call — `from_info(x, info)` with no problem — keeps
    working, unchanged and unnagged. Only a *persisted* artifact with no
    metadata gets the migration notice."""
    import warnings as _w

    _, x, info = cold()
    ws = WarmStart.from_info(x, info)
    assert ws.signature is None and ws.origin == "memory"
    with _w.catch_warnings():
        _w.simplefilter("error")
        make().solve(warm_start=ws)


def test_v2_archive_is_still_loadable_by_a_v1_reader(tmp_path):
    """The schema keys are additive, so the array payload a pre-#607
    loader asks for is untouched."""
    p, x, info = cold()
    path = tmp_path / "v2.npz"
    WarmStart.from_info(x, info, problem=p).save(path)
    with np.load(path, allow_pickle=False) as data:
        assert {"x", "lagrange", "zl", "zu", "_meta"} <= set(data.files)
        assert data["_meta"].shape == (4,)
        assert int(data["_schema"]) == 2


# ---------------------------------------------------------------------------
# 6. transfer: horizon shift and explicit mappers
# ---------------------------------------------------------------------------
class Chain:
    """A tiny receding-horizon model: track `targets` under a slew limit.

    min sum_k (x_k - t_k)^2   s.t.  |x_{k+1} - x_k| <= 0.5,  0 <= x <= 10.
    """

    def __init__(self, targets):
        self.t = np.asarray(targets, dtype=float)
        self.nv = self.t.size

    def objective(self, x):
        return float(np.sum((np.asarray(x) - self.t) ** 2))

    def gradient(self, x):
        return 2.0 * (np.asarray(x) - self.t)

    def constraints(self, x):
        y = np.asarray(x)
        return y[1:] - y[:-1]

    def jacobianstructure(self):
        k = self.nv - 1
        rows = np.repeat(np.arange(k), 2)
        cols = np.column_stack([np.arange(k), np.arange(1, k + 1)]).ravel()
        return rows, cols

    def jacobian(self, x):
        return np.tile([-1.0, 1.0], self.nv - 1)


TRACK = np.array([1.0, 3.0, 5.0, 4.0, 2.0, 6.0, 7.0])
HORIZON = 5


def window(start):
    """The horizon starting at `start`, plus its stable IDs."""
    t = TRACK[start:start + HORIZON]
    p = pounce.Problem(
        n=HORIZON, m=HORIZON - 1, problem_obj=Chain(t),
        lb=[0.0] * HORIZON, ub=[10.0] * HORIZON,
        cl=[-0.5] * (HORIZON - 1), cu=[0.5] * (HORIZON - 1),
    )
    p.add_option("tol", 1e-8)
    p.add_option("print_level", 0)
    var_ids = [f"x{start + i}" for i in range(HORIZON)]
    con_ids = [f"c{start + i}" for i in range(HORIZON - 1)]
    return p, var_ids, con_ids


def test_horizon_shift_transfers_and_replays():
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)

    p1, v1, c1 = window(1)
    # Replaying the un-shifted artifact is refused: the objective's
    # targets moved, so the bound/model digests no longer match... and
    # where they would match, the IDs do.
    with pytest.raises(WarmStartCompatibilityError):
        p1.solve(warm_start=ws, var_ids=v1, con_ids=c1)

    moved = ws.reindex(p1, var_ids=v1, con_ids=c1)
    assert moved.replay == "mapped"
    assert moved.source_signature == ws.signature
    # x1..x4 carried across; the freshly-entered stage repeats the one
    # before it (the default "prolong" fill, gh#622). Its *multipliers*
    # stay unseeded — a value the solver reconstructs is better than one
    # this side fabricates.
    np.testing.assert_allclose(moved.x[:HORIZON - 1], x0[1:])
    assert moved.x[-1] == x0[-1]
    assert np.isnan(moved.zl[-1]) and np.isnan(moved.zu[-1])
    assert np.isnan(moved.lagrange[-1])

    warm_x, warm_info = p1.solve(warm_start=moved)
    cold_x, cold_info = window(1)[0].solve(x0=np.full(HORIZON, 3.0))
    assert warm_info["status_msg"] == "Solve_Succeeded"
    np.testing.assert_allclose(warm_x, cold_x, atol=1e-6)
    # No iteration assertion *on this window*: the targets move by 2.0
    # per stage here, which is a large parameter step for a 5-variable
    # model, and the transferred point costs 8 iterations against a cold
    # solve that costs 7 to 9 depending on where the cold guess is put
    # (7 at x0=1/3/5/8, 9 at 0, 8 at 10). Where the win is real and
    # measurable is over the sequence, and over a horizon long enough to
    # have something to carry — which is what the two tests below
    # assert. Numbers on 66cc1d4 + gh#622.


def test_mapped_artifact_is_still_refused_on_a_third_problem():
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)
    p1, v1, c1 = window(1)
    moved = ws.reindex(p1, var_ids=v1, con_ids=c1)

    p2, v2, c2 = window(2)
    with pytest.raises(WarmStartCompatibilityError) as e:
        p2.solve(warm_start=moved, var_ids=v2, con_ids=c2)
    assert "mapped replay" in str(e.value)


def test_reindex_needs_ids_on_the_source():
    ws = signed()                     # signed, but with no identifiers
    with pytest.raises(WarmStartCompatibilityError, match="no variable identifiers"):
        ws.reindex(make(), var_ids=VAR_IDS)


def test_explicit_mapper_gets_the_context_and_is_length_checked():
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)
    p1, v1, c1 = window(1)

    seen = {}

    def mapper(ctx):
        seen["n"] = ctx.target.n
        seen["map"] = ctx.index_map("var")
        lb, ub, _, _ = ctx.bounds()
        assert lb.size == ctx.target.n == ub.size
        return {"x": np.roll(ctx.source.x, -1), "lagrange": None,
                "zl": None, "zu": None}

    moved = ws.transfer(p1, mapper, var_ids=v1, con_ids=c1)
    assert seen["n"] == HORIZON
    np.testing.assert_array_equal(seen["map"], [1, 2, 3, 4, -1])
    assert moved.replay == "mapped"
    p1.solve(warm_start=moved)

    def bad(ctx):
        return {"x": np.zeros(HORIZON + 2)}

    with pytest.raises(ValueError, match="the target problem wants"):
        ws.transfer(p1, bad, var_ids=v1, con_ids=c1)

    def wrong_key(ctx):
        return {"primal": np.zeros(HORIZON)}

    with pytest.raises(TypeError, match="unknown keys"):
        ws.transfer(p1, wrong_key, var_ids=v1, con_ids=c1)


def test_a_mapper_that_moves_the_point_must_say_what_happens_to_the_duals():
    """The carried-block trap (gh#622).

    `transfer` carries over whatever the mapper does not return. On a
    horizon shift that silently replays the previous window's
    multipliers against the new window's variables — same length, so
    the length check passes, and the result is a plausible answer down
    a longer trajectory. It is refused instead.
    """
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)
    p1, v1, c1 = window(1)

    with pytest.raises(WarmStartCompatibilityError, match="wrong variables"):
        ws.transfer(p1, lambda ctx: {"x": np.roll(ctx.source.x, -1)},
                    var_ids=v1, con_ids=c1)

    # Saying what should happen to them is all it asks for: rearranged,
    # or None for "unseeded".
    moved = ws.transfer(
        p1,
        lambda ctx: {"x": np.roll(ctx.source.x, -1), "zl": None, "zu": None,
                     "lagrange": None},
        var_ids=v1, con_ids=c1,
    )
    assert moved.replay == "mapped"
    p1.solve(warm_start=moved)


def test_a_mapper_may_still_carry_the_duals_when_nothing_moved():
    """The check is per axis and only fires on a map that moved: a
    mapper nudging a point whose indexing is unchanged still carries
    the multipliers, which is the case the carry-over default is for."""
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)

    same, v_same, c_same = window(0)
    nudged = ws.transfer(same, lambda ctx: {"x": ctx.source.x * 1.001},
                         var_ids=v_same, con_ids=c_same)
    np.testing.assert_array_equal(nudged.zl, ws.zl)
    np.testing.assert_array_equal(nudged.lagrange, ws.lagrange)
    same.solve(warm_start=nudged)


def test_transfer_without_ids_or_mapper_explains_itself():
    ws = signed()
    with pytest.raises(WarmStartCompatibilityError, match="stable variable IDs"):
        ws.transfer(make())


# ---------------------------------------------------------------------------
# 6b. what goes in the prolongated stage (gh#622)
# ---------------------------------------------------------------------------
def test_prolong_repeats_the_stage_a_stride_back():
    """The default fill reads the *stride* off the identifier map, so it
    lands in the right kind of slot on an interleaved layout too.

    Two stages of `(p, v, u)` mapped one stage forward: the map is a
    pure shift by 3, so the new stage takes `p <- p`, `v <- v`,
    `u <- u`, not "whatever the previous entry held".
    """
    n = 6
    p = pounce.Problem(
        n=n, m=0, problem_obj=Chain(np.zeros(n)),
        lb=[-10.0] * n, ub=[10.0] * n, cl=[], cu=[],
    )
    ids0 = ["p0", "v0", "u0", "p1", "v1", "u1"]
    ids1 = ["p1", "v1", "u1", "p2", "v2", "u2"]
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ws = WarmStart(x=x, signature=pounce.ProblemSignature.from_problem(p, ids0))

    moved = ws.reindex(p, var_ids=ids1)
    np.testing.assert_allclose(moved.x, [4.0, 5.0, 6.0, 4.0, 5.0, 6.0])

    # A tail longer than one stage repeats the terminal stage again,
    # rather than reading a hole it has not filled yet.
    ids2 = ["p1", "v1", "u1", "p3", "v3", "u3"]
    far = ws.reindex(p, var_ids=ids2)
    np.testing.assert_allclose(far.x[:3], [4.0, 5.0, 6.0])
    assert np.isfinite(far.x).all()


def test_prolong_stays_in_the_box_and_yields_to_an_explicit_fill():
    n = 4
    lb = [0.0, 0.0, 0.0, 0.0]
    ub = [10.0, 10.0, 10.0, 1.5]          # the new stage is capped low
    p = pounce.Problem(n=n, m=0, problem_obj=Chain(np.zeros(n)),
                       lb=lb, ub=ub, cl=[], cu=[])
    ids0 = ["a0", "a1", "a2", "a3"]
    ids1 = ["a1", "a2", "a3", "a4"]
    ws = WarmStart(x=np.array([1.0, 2.0, 3.0, 9.0]),
                   signature=pounce.ProblemSignature.from_problem(p, ids0))

    assert ws.reindex(p, var_ids=ids1).x[-1] == 1.5     # clipped, not 9.0
    assert ws.reindex(p, var_ids=ids1, fill_x="zero").x[-1] == 0.0
    assert ws.reindex(p, var_ids=ids1, fill_x=7.0).x[-1] == 7.0
    with pytest.raises(ValueError, match="not a fill policy"):
        ws.reindex(p, var_ids=ids1, fill_x="hold")


def test_prolong_falls_back_when_the_map_is_not_a_shift():
    """No constant stride means no stage to repeat: a reordering that
    also introduces a variable gets the box-clipped zero, unchanged."""
    n = 3
    p = pounce.Problem(n=n, m=0, problem_obj=Chain(np.zeros(n)),
                       lb=[-1.0, -1.0, 2.0], ub=[10.0] * n, cl=[], cu=[])
    ws = WarmStart(
        x=np.array([1.0, 2.0, 3.0]),
        signature=pounce.ProblemSignature.from_problem(p, ["a", "b", "c"]),
    )
    moved = ws.reindex(p, var_ids=["c", "a", "d"])
    np.testing.assert_allclose(moved.x, [3.0, 1.0, 2.0])   # 0 clipped into [2, 10]


def test_a_mapped_replay_carries_the_equality_multipliers_a_bare_point_cannot():
    """What the carried multipliers are actually worth (gh#622).

    The *bound* blocks are reconstructible from the slacks the point
    already determines (`z = mu / slack`), so the solver fills them
    whichever way the state arrives — dropping them costs nothing it
    cannot rebuild. The *equality* multipliers are the ones that need a
    dual to complete: from a point alone the solver reports them
    unseeded and leaves them at the constant fill, deliberately. That
    is the asymmetry `reindex` is built around, and the reason it
    carries what it matched instead of handing over a bare point.
    """
    p0, v0, c0 = window(0)
    x0, info0 = p0.solve(x0=np.full(HORIZON, 3.0))
    ws = WarmStart.from_info(x0, info0, problem=p0, var_ids=v0, con_ids=c0)
    moved = ws.reindex(window(1)[0], var_ids=window(1)[1], con_ids=window(1)[2])

    _, info = window(1)[0].solve(warm_start=moved)
    assert info["warm_start"]["bound_duals"] == "reconstructed"
    assert info["warm_start"]["eq_duals"] == "accepted"

    bare = dataclasses.replace(moved, lagrange=None, zl=None, zu=None)
    _, bare_info = window(1)[0].solve(warm_start=bare)
    assert bare_info["warm_start"]["bound_duals"] == "reconstructed"
    assert bare_info["warm_start"]["eq_duals"] == "unseeded"


# The sinusoidal track of the gh#622 table: a receding horizon with
# enough history to be worth carrying.
SINE = 5.0 + 4.0 * np.sin(np.arange(64) * 0.35)


def sine_window(start, H):
    t = SINE[start:start + H]
    p = pounce.Problem(
        n=H, m=H - 1, problem_obj=Chain(t),
        lb=[0.0] * H, ub=[10.0] * H,
        cl=[-0.5] * (H - 1), cu=[0.5] * (H - 1),
    )
    p.add_option("tol", 1e-8)
    p.add_option("print_level", 0)
    return p, [f"x{start + i}" for i in range(H)], \
        [f"c{start + i}" for i in range(H - 1)]


def _receding_loop(H, steps, warm):
    """Total iterations over `steps` of a receding horizon."""
    total, ws = 0, None
    for s in range(steps):
        p, v, c = sine_window(s, H)
        if warm and ws is not None:
            x, info = p.solve(warm_start=ws.reindex(p, var_ids=v, con_ids=c))
        else:
            x, info = p.solve(x0=np.full(H, 3.0))
        assert info["status_msg"] == "Solve_Succeeded"
        total += info["iter_count"]
        ws = WarmStart.from_info(x, info, problem=p, var_ids=v, con_ids=c)
    return total


@pytest.mark.parametrize("H", [5, 10, 20, 40])
def test_a_transferred_start_beats_a_cold_solve_over_the_horizon(H):
    """gh#622's acceptance criterion, at every horizon of its table.

    On 66cc1d4 + gh#622, over eight steps: 45 against 67 at H=5, 50/75
    at 10, 54/77 at 20, 46/76 at 40 — and 21 against 22 on the
    slew-limited fixture above. The margin is asserted loosely (the
    point is the sign, not the digit) but the *direction* is the
    contract now: gh#620's recentering plus a prolongated tail turned
    the table in the issue upside down, and this is what keeps it that
    way.
    """
    warm = _receding_loop(H, 8, warm=True)
    cold = _receding_loop(H, 8, warm=False)
    assert warm < cold, f"H={H}: transferred {warm} vs cold {cold}"


# ---------------------------------------------------------------------------
# 7. signature bookkeeping
# ---------------------------------------------------------------------------
def test_signature_records_the_named_facets():
    p = make()
    sig = pounce.ProblemSignature.from_problem(p, VAR_IDS, CON_IDS)
    assert (sig.n, sig.m) == (4, 2)
    assert sig.var_ids == tuple(VAR_IDS) and sig.con_ids == tuple(CON_IDS)
    for facet in ("bounds", "sparsity", "probe", "scaling", "algorithm",
                  "model"):
        assert getattr(sig, facet) is not None
    assert pounce.ProblemSignature.from_json(sig.to_json()) == sig


def test_ids_must_match_the_dimension_and_be_unique():
    p = make()
    with pytest.raises(ValueError, match="expected 4 identifiers"):
        pounce.ProblemSignature.from_problem(p, ["a", "b"])
    with pytest.raises(ValueError, match="unique"):
        pounce.ProblemSignature.from_problem(p, ["a", "a", "b", "c"])


def test_ids_without_a_problem_is_a_typeerror():
    _, x, info = cold()
    with pytest.raises(TypeError, match="problem="):
        WarmStart.from_info(x, info, var_ids=VAR_IDS)


def test_non_model_options_do_not_change_the_signature():
    """A warm start stays valid across a changed iteration cap; it must
    not across a changed model definition."""
    base = pounce.ProblemSignature.from_problem(make())
    assert pounce.ProblemSignature.from_problem(make(max_iter=17)) == base
    assert pounce.ProblemSignature.from_problem(make(print_level=5)) == base
    assert pounce.ProblemSignature.from_problem(
        make(bound_relax_factor=0.0)) != base


# ---------------------------------------------------------------------------
# 8. pounce#621 — a reordering is refused without the caller naming it
#
# #607 left this open: every digest above is taken of what the model
# *declares*, and a permutation changes none of them. The signature now
# also carries a `probe` — the model evaluated once at a fixed interior
# point, summarized order-sensitively — which does move under a
# permutation. On the parent commit the reordered replay below returned
# objective 16.0909032757 against a true 17.0140171452, status
# Error_In_Step_Computation, in 44 iterations, with nothing raised.
# ---------------------------------------------------------------------------
PERM = [2, 0, 3, 1]


def test_reordered_variables_are_refused_without_any_var_ids():
    """The issue's headline case, and the positive control for the rest
    of this section: no IDs on either side, and the replay is refused."""
    ws = signed()
    target = make(obj=HS071(perm=PERM))

    assert ws.signature.probe is not None
    with pytest.raises(WarmStartCompatibilityError) as e:
        target.solve(warm_start=ws)
    report = str(e.value)
    assert "  - probe:" in report
    assert "reordering of the variables" in report
    # ...and the digests it did *not* catch it on are still identical,
    # which is the whole point of the facet.
    a = pounce.ProblemSignature.from_problem(make(), probe=False)
    b = pounce.ProblemSignature.from_problem(target, probe=False)
    assert a == b


def test_the_probe_does_not_refuse_the_model_it_came_from():
    """The false-positive side. A probe that refused everything would
    'close' the issue and break every legitimate replay."""
    ws = signed()
    assert ws.check_compatible(make()) == []
    assert "compatible" in ws.describe_compatibility(make())


def test_probe_survives_a_save_load_round_trip(tmp_path):
    p, x, info = cold()
    ws = WarmStart.from_info(x, info, problem=p)
    path = tmp_path / "probed.npz"
    ws.save(path)
    back = WarmStart.load(path)
    # Floats through JSON must land bit-for-bit, or the tolerance gets
    # spent on the serializer instead of on the model.
    assert back.signature.probe == ws.signature.probe
    assert back.check_compatible(make()) == []
    with pytest.raises(WarmStartCompatibilityError, match="probe"):
        make(obj=HS071(perm=PERM)).solve(warm_start=back)


def test_probe_can_be_declined_at_capture_and_then_costs_nothing():
    """`probe=False` is the opt-out for an expensive or side-effecting
    model. It must also make the *replay* free: an artifact with no
    probe must not cause the target to be probed."""
    p, x, info = cold()
    ws = WarmStart.from_info(x, info, problem=p, probe=False)
    assert ws.signature.probe is None

    seen = []

    class Counting(HS071):
        def gradient(self, x):
            seen.append(1)
            return super().gradient(x)

    target = make(obj=Counting())
    ws.check_compatible(target)
    assert seen == []          # the target was never evaluated
    # ...and with no probe on either side, the reordering is invisible
    # again — which is the documented cost of declining it.
    assert ws.check_compatible(make(obj=HS071(perm=PERM))) == []


def test_an_unprobeable_model_degrades_to_unverifiable_not_refused():
    """A model that will not evaluate at an arbitrary interior point is
    one this cannot fingerprint. That is not evidence the warm start is
    invalid, so the facet is dropped rather than failed."""

    class Hostile(HS071):
        def gradient(self, x):
            raise RuntimeError("I only evaluate where I feel like it")

    sig = pounce.ProblemSignature.from_problem(make(obj=Hostile()))
    assert sig.probe is None
    # A probed artifact meeting an unprobeable problem: skipped, not refused.
    ws = signed()
    assert ws.check_compatible(make(obj=Hostile())) == []


def test_a_nonfinite_probe_is_dropped():
    class Nan(HS071):
        def objective(self, x):
            return float("nan")

    assert pounce.ProblemSignature.from_problem(make(obj=Nan())).probe is None


def test_probe_absorbs_evaluation_noise_but_not_a_reordering():
    """The tolerance question the issue asks about. A model that
    reproduces itself to 1e-12 relative is the same model; one whose
    variables moved is not, and the gap between those two is what
    PROBE_RTOL has to sit in."""
    from pounce._warm_start_schema import _probe_agrees

    class Jittery(HS071):
        def __init__(self, rel, **kw):
            super().__init__(**kw)
            self.rel = rel

        def gradient(self, x):
            g = super().gradient(x)
            return g * (1.0 + self.rel * np.random.default_rng().standard_normal(g.shape))

    base = pounce.ProblemSignature.from_problem(make()).probe
    for rel in (1e-14, 1e-12, 1e-11):
        noisy = pounce.ProblemSignature.from_problem(make(obj=Jittery(rel))).probe
        assert _probe_agrees(base, noisy), f"refused a same-model at rel={rel}"
    permuted = pounce.ProblemSignature.from_problem(
        make(obj=HS071(perm=PERM))).probe
    assert not _probe_agrees(base, permuted)


def test_probe_point_is_deterministic_and_inside_the_bounds():
    from pounce._warm_start_schema import _probe_point

    lb = np.array([1.0, -1e20, 0.0, -3.0])
    ub = np.array([5.0, 2.0, 1e20, -3.0])   # free-below, free-above, fixed
    a = _probe_point(lb, ub)
    assert np.array_equal(a, _probe_point(lb, ub))       # no RNG anywhere
    assert np.all(np.isfinite(a))
    assert a[0] > lb[0] and a[0] < ub[0]
    assert a[1] < ub[1] and a[2] > lb[2]
    assert a[3] == -3.0                                   # a fixed variable
    assert len(set(a.tolist())) == 4                      # varies with index

    # A wide box must not put the probe somewhere a model overflows.
    wide = _probe_point(np.full(4, -1e18), np.full(4, 1e18))
    assert np.all(np.abs(wide) < 1.0)


# --- the #607 non-regression this fix must not break -----------------------
def test_signing_with_ids_is_never_worse_than_signing_without():
    """#607 rejected any design in which signing an artifact *with*
    stable IDs makes it strictly harder to replay than signing it
    without — that is what would make people stop supplying them.

    The probe must not reintroduce that asymmetry. For every target, an
    ID-signed artifact replayed against a plain `Problem` (no IDs on the
    target, which is the normal case) must be refused *only* where the
    unsigned-ID artifact is also refused.
    """
    targets = {
        "same model": make,
        "reordered": lambda: make(obj=HS071(perm=PERM)),
        "moved bounds": lambda: make(ub=4.0),
        "extra nonzero": lambda: make(obj=HS071ExtraNonzero()),
        "changed scaling": lambda: make(nlp_scaling_method="none"),
    }
    with_ids = signed(var_ids=VAR_IDS, con_ids=CON_IDS)
    without = signed()
    for name, factory in targets.items():
        a = [m.facet for m in with_ids.check_compatible(factory(), "warn")]
        b = [m.facet for m in without.check_compatible(factory(), "warn")]
        assert set(a) == set(b), (
            f"{name}: IDs changed the verdict against a plain Problem "
            f"({a} vs {b}) — signing with IDs must not cost anything"
        )
    # The specific thing that must stay true: on a matching problem, an
    # ID-signed artifact replays clean without the caller passing IDs.
    assert with_ids.check_compatible(make()) == []
    make().solve(warm_start=with_ids)


def test_ids_still_beat_the_probe_where_the_probe_is_blind():
    """The probe infers ordering from arithmetic, so a model that is
    genuinely symmetric under the permutation looks unchanged to it.
    Stable IDs *say* which variable is which, and still catch it —
    which is why they remain the rigorous answer, not a legacy path."""

    class Symmetric:
        """min sum x^2 s.t. sum x >= 4, sum x^2 == 40: every function is
        symmetric, so permuting it is undetectable by evaluation."""

        def objective(self, x):
            return float(np.sum(np.asarray(x) ** 2))

        def gradient(self, x):
            return 2.0 * np.asarray(x)

        def constraints(self, x):
            x = np.asarray(x)
            return np.array([float(np.sum(x)), float(np.dot(x, x))])

        def jacobianstructure(self):
            return (np.repeat([0, 1], 4), np.tile([0, 1, 2, 3], 2))

        def jacobian(self, x):
            return np.concatenate([np.ones(4), 2 * np.asarray(x)])

    p = make(obj=Symmetric())
    x, info = p.solve(x0=X0)
    ws = WarmStart.from_info(x, info, problem=p, var_ids=VAR_IDS,
                             con_ids=CON_IDS)
    target = make(obj=Symmetric())
    # The probe cannot see it — the model really does evaluate the same.
    assert ws.check_compatible(target) == []
    # The IDs can.
    with pytest.raises(WarmStartCompatibilityError, match="var_ids"):
        target.solve(warm_start=ws,
                     var_ids=[VAR_IDS[i] for i in PERM], con_ids=CON_IDS)


# --- the limitation is louder when it still applies ------------------------
def test_a_clean_verdict_says_when_ordering_was_not_checked():
    """Option 3 from the issue, kept alongside the fix: when neither a
    probe nor IDs were available on both sides, 'compatible' overstates
    what was verified, so it says so."""
    p, x, info = cold()
    ws = WarmStart.from_info(x, info, problem=p, probe=False)
    report = ws.describe_compatibility(make())
    assert "compatible" in report
    assert "pure reordering" in report and "#621" in report

    # ...and it stays quiet when the ordering really was checked.
    assert "pure reordering" not in signed().describe_compatibility(make())


def test_the_multistart_ladder_does_not_pay_for_the_probe():
    """`_starts.py` re-checks its warm start once per rung, against the
    same `Problem` it captured from. Probing there would spend four of
    the *caller's* evaluations per resume on a facet that cannot fire —
    it took the racing suite from 2592 to 2920 evaluations before this
    was pinned. The capture declines the probe, which by construction
    also makes the per-rung check free.
    """
    from pounce._warm_start_schema import _probe_point

    lb, ub = -3.0, 3.0
    bounds = [(lb, ub)] * 3
    probe_pt = _probe_point(np.full(3, lb), np.full(3, ub))
    seen = []

    def f(x):
        seen.append(np.array(x, dtype=float))
        return float(np.sum((np.asarray(x) - 1.5) ** 2))

    def g(x):
        return 2.0 * (np.asarray(x) - 1.5)

    starts = pounce.generate_starts(6, bounds=bounds, seed=0)
    pounce.race_starts(f, starts, jac=g, bounds=bounds, policy="halving")

    assert seen, "the race evaluated nothing; the test is not measuring"
    # The probe evaluates at one specific point that no solver iterate
    # lands on. If the ladder ever starts probing, that point shows up.
    hits = sum(bool(np.array_equal(p, probe_pt)) for p in seen)
    assert hits == 0, (
        f"the racing ladder evaluated the model at the pounce#621 probe "
        f"point {hits} times; the per-rung check must not probe"
    )


def test_transfer_does_not_pay_for_a_probe_the_caller_declined():
    """`transfer` re-signs the *target*, and it is the per-step call in
    a receding-horizon loop (pounce#622) — so signing it unconditionally
    charges four of the caller's evaluations every step to a caller who
    passed ``probe=False``. It is the same trap
    `test_the_multistart_ladder_does_not_pay_for_the_probe` covers on
    the check path, one call site over: `_target_signature` gates on
    whether the source carries a probe, and `transfer` has to gate the
    same way.
    """
    calls = []

    class Counted(HS071):
        def objective(self, x):
            calls.append("objective")
            return super().objective(x)

        def gradient(self, x):
            calls.append("gradient")
            return super().gradient(x)

        def constraints(self, x):
            calls.append("constraints")
            return super().constraints(x)

        def jacobian(self, x):
            calls.append("jacobian")
            return super().jacobian(x)

    p = make(obj=Counted())
    x, info = p.solve(x0=X0)

    # Declined at capture: the mapped result carries no probe either,
    # and the target is never evaluated.
    ws = WarmStart.from_info(x, info, problem=p, var_ids=VAR_IDS,
                             con_ids=CON_IDS, probe=False)
    calls.clear()
    out = ws.transfer(make(obj=Counted()), var_ids=VAR_IDS, con_ids=CON_IDS)
    assert calls == [], (
        f"transfer evaluated the model {len(calls)} times for a probe the "
        f"caller declined: {calls}"
    )
    assert out.signature.probe is None

    # Bought into at capture: the mapped result is protected, so a
    # replay of it on a third problem is still refused on the probe.
    ws_probed = WarmStart.from_info(x, info, problem=p, var_ids=VAR_IDS,
                                    con_ids=CON_IDS, probe=True)
    calls.clear()
    out = ws_probed.transfer(make(obj=Counted()), var_ids=VAR_IDS,
                             con_ids=CON_IDS)
    assert calls, "a probed transfer must actually probe the target"
    assert out.signature.probe is not None


def test_the_note_also_rides_on_a_mismatch_report():
    p, x, info = cold()
    ws = WarmStart.from_info(x, info, problem=p, probe=False)
    report = ws.describe_compatibility(make(ub=4.0))
    assert "bounds:" in report and "pure reordering" in report


# --- gh#660: a clean verdict that could not have seen a reordering ---------
def test_a_clean_but_unverifiable_check_warns_that_it_was_unverifiable():
    """gh#660. `check_compatible` computed `unordered` on every path but
    rendered it only inside `if mismatches:`, so the one case the note
    exists for — nothing disagreed, *and* nothing could have seen a
    reordering — was the one case that stayed silent. Only
    `describe_compatibility`, which the caller has to know to call, ever
    said it."""
    ws = signed(probe=False)                      # signed, but no probe facet
    with pytest.warns(pounce.WarmStartOrderingUnverifiedWarning,
                      match="pounce#621"):
        assert ws.check_compatible(make(obj=HS071(perm=PERM))) == []


def test_a_verifiable_clean_check_stays_quiet():
    """The note is about a *blind* comparison. When the probe ran on both
    sides the check really did rule a reordering out, and saying
    otherwise would train the reader to ignore it."""
    ws = signed()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ws.check_compatible(make()) == []


def test_stable_ids_on_both_sides_also_silence_the_note():
    ws = signed(var_ids=VAR_IDS, con_ids=CON_IDS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ws.check_compatible(make(), var_ids=VAR_IDS,
                                   con_ids=CON_IDS) == []


def test_the_note_can_be_raised_to_a_refusal():
    """A warning category rather than a print is what lets a caller who
    would rather refuse than replay unverified say so."""
    ws = signed(probe=False)
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", pounce.WarmStartOrderingUnverifiedWarning)
        with pytest.raises(pounce.WarmStartOrderingUnverifiedWarning):
            make(obj=HS071(perm=PERM)).solve(warm_start=ws)


def test_a_mismatched_check_still_carries_the_note_inline(recwarn):
    """The pre-existing rendering — inside the report — must not have
    turned into a second, separate warning."""
    ws = signed(probe=False)
    with pytest.warns(WarmStartCompatibilityWarning) as rec:
        ws.check_compatible(make(n=5), compat="warn")
    assert len(rec) == 1
    assert ORDERING_UNVERIFIED_NOTE in str(rec[0].message)


def test_a_legacy_artifact_does_not_get_told_twice(tmp_path):
    """An unsigned artifact read from a file already gets
    WarmStartLegacyWarning, which says the same thing in more detail.
    Emitting both would be noise, so the new note is scoped to *signed*
    states — which is every case gh#660 names."""
    p, cold_x, cold_info = cold()
    path = tmp_path / "legacy.npz"
    _write_v1(path, WarmStart.from_info(cold_x, cold_info))
    with pytest.warns(WarmStartLegacyWarning) as rec:
        WarmStart.load(path).check_compatible(make())
    assert len(rec) == 1
    assert not any(
        isinstance(w.message, pounce.WarmStartOrderingUnverifiedWarning)
        for w in rec
    )


# --- gh#659: the per-block scale must actually be per-block ----------------
class HS071Offset(HS071):
    """HS071 plus an additive constant on the objective.

    The constant changes no derivative, no constraint and no solution —
    it is inert to the optimization. It exists only to make the
    objective block's L1 scale large.
    """

    def __init__(self, offset, **kw):
        super().__init__(**kw)
        self.offset = offset

    def objective(self, x):
        return super().objective(x) + self.offset


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6, 1e9, 1e12])
def test_an_inert_objective_offset_does_not_blind_the_probe(offset):
    """gh#659. `floor = max(scales)` made every block's tolerance the
    *largest* block's, so inflating the objective raised the gradient,
    constraint and jacobian tolerances too. Past ~1e9 that was enough to
    swallow a variable transposition — on `check_compatible`, the gate
    that is supposed to refuse it, not just on the dry run."""
    base = pounce.ProblemSignature.from_problem(
        make(obj=HS071Offset(offset))).probe
    permuted = pounce.ProblemSignature.from_problem(
        make(obj=HS071Offset(offset, perm=PERM))).probe
    from pounce._warm_start_schema import _probe_agrees

    assert not _probe_agrees(base, permuted), (
        f"a reordering went undetected at objective offset {offset:g}"
    )


def test_the_probe_floor_still_rescues_a_near_zero_block():
    """The floor is not merely deleted: a block that computes to ~0 out
    of cancellation of large terms must still not be held to bit
    equality, which is what it was there for."""
    from pounce._warm_start_schema import _PROBE_PROJECTIONS, _probe_agrees

    stride = _PROBE_PROJECTIONS + 1
    # block 0 is large; block 1 computes to zero with absolute noise
    # commensurate with block 0's magnitude.
    a = [1e8] * _PROBE_PROJECTIONS + [4e8] + [0.0] * _PROBE_PROJECTIONS + [0.0]
    b = list(a)
    for k in range(stride, stride + _PROBE_PROJECTIONS):
        b[k] = 1e-8                      # ~1e-16 relative to block 0
    assert _probe_agrees(a, b)

    # but a difference the size of block 0 itself is still a difference
    c = list(a)
    c[stride] = 1e6
    assert not _probe_agrees(a, c)
