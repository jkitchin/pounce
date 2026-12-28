"""Tests for pounce's stiff ODE / DAE solver and its differentiable layers.

Covers (1) the SciPy-signature adaptive Radau ``pounce.ode.solve_ivp`` —
accuracy vs analytic solutions and vs ``scipy.integrate.solve_ivp``, stiff
problems, index-1 DAEs (mass matrix), ``t_eval`` / ``dense_output`` /
``args`` plumbing, and the dict-subscriptable result — and (2) the
differentiable ``pounce.jax.odeint`` / ``pounce.torch.odeint`` gradients vs
analytic and finite differences.
"""

import numpy as np
import pytest

import pounce.ode as po


# --- adaptive Radau: accuracy ------------------------------------------------

def test_exponential_decay_accuracy():
    """y' = -k y -> y0 exp(-k t); match analytic at the nodes."""
    r = po.solve_ivp(lambda t, y: [-0.7 * y[0]], (0.0, 3.0), [2.0],
                     rtol=1e-9, atol=1e-12, dense_output=True)
    assert r.success and r.status == 0
    tt = np.linspace(0, 3, 50)
    assert np.max(np.abs(r.sol(tt)[0] - 2.0 * np.exp(-0.7 * tt))) < 1e-7


def test_linear_oscillator_accuracy():
    """y'' = -y -> [cos t, -sin t]."""
    r = po.solve_ivp(lambda t, y: [y[1], -y[0]], (0.0, 10.0), [1.0, 0.0],
                     rtol=1e-10, atol=1e-12, dense_output=True)
    tt = np.linspace(0, 10, 100)
    y = r.sol(tt)
    assert np.max(np.abs(y[0] - np.cos(tt))) < 1e-6
    assert np.max(np.abs(y[1] + np.sin(tt))) < 1e-6


def test_backward_integration():
    """Integration from a larger t0 to a smaller tf."""
    r = po.solve_ivp(lambda t, y: [y[0]], (2.0, 0.0), [np.e ** 2],
                     rtol=1e-9, atol=1e-12)
    assert abs(r.y[0, -1] - 1.0) < 1e-6


def test_backward_dense_output():
    """Dense output must be correct for a decreasing (backward) mesh."""
    r = po.solve_ivp(lambda t, y: [y[0]], (2.0, 0.0), [np.e ** 2],
                     rtol=1e-9, atol=1e-12, dense_output=True)
    tt = np.linspace(0, 2, 40)
    assert np.max(np.abs(r.sol(tt)[0] - np.exp(tt))) < 1e-7


def test_full_rank_nonidentity_mass():
    """A non-singular, non-identity M must be handled by the error estimate.

    M = diag(2, 1), f = (-2 y0, -y1)  =>  y0' = -y0, y1' = -y1  =>  both e^-t.
    """
    M = np.diag([2.0, 1.0])
    r = po.solve_ivp(lambda t, y: [-2 * y[0], -y[1]], (0.0, 3.0), [1.0, 1.0],
                     mass=M, rtol=1e-9, atol=1e-12, dense_output=True)
    tt = np.linspace(0, 3, 30)
    assert np.max(np.abs(r.sol(tt) - np.exp(-tt))) < 1e-6


# --- stiffness: agreement with SciPy -----------------------------------------

def test_stiff_vs_scipy():
    """A stiff scalar problem: match SciPy's Radau closely."""
    sp = pytest.importorskip("scipy.integrate")

    def f(t, y):
        return [-2000.0 * (y[0] - np.cos(t))]

    kw = dict(method="Radau", rtol=1e-8, atol=1e-10, dense_output=True)
    ref = sp.solve_ivp(f, (0, 1.5), [0.0], **kw)
    got = po.solve_ivp(f, (0, 1.5), [0.0], **kw)
    tt = np.linspace(0, 1.5, 60)
    assert np.max(np.abs(ref.sol(tt) - got.sol(tt))) < 1e-5


def test_van_der_pol_stiff_vs_scipy():
    """Van der Pol mu=1000 over a full relaxation cycle vs SciPy."""
    sp = pytest.importorskip("scipy.integrate")
    mu = 1000.0

    def f(t, y):
        return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]

    def jac(t, y):
        return [[0.0, 1.0],
                [-2 * mu * y[0] * y[1] - 1.0, mu * (1 - y[0] ** 2)]]

    kw = dict(method="Radau", jac=jac, rtol=1e-6, atol=1e-8, dense_output=True)
    ref = sp.solve_ivp(f, (0, 3000.0), [2.0, 0.0], **kw)
    got = po.solve_ivp(f, (0, 3000.0), [2.0, 0.0], **kw)
    tt = np.linspace(0, 3000, 400)
    assert np.max(np.abs(ref.sol(tt) - got.sol(tt))) < 1e-4
    # comparable work to SciPy (within ~3x on step count)
    assert got.nstep < 3 * ref.t.size


def test_stage_predictor_warm_start_reduces_nfev():
    """The collocation stage predictor warm-starts the simplified-Newton stage
    solve from the previous step instead of a cold ``K = 0``, cutting RHS
    evaluations. On Van der Pol mu=1000 with a finite-difference Jacobian a
    cold start needs ~23.7k evals; the predictor needs ~18k. ``nfev`` is
    deterministic, so this guards the warm start against silent regression."""
    def f(t, y):
        return [y[1], 1000.0 * (1 - y[0] ** 2) * y[1] - y[0]]

    r = po.solve_ivp(f, (0.0, 3000.0), [2.0, 0.0], rtol=1e-6, atol=1e-9)
    assert r.success
    assert r.nfev < 20000, f"stage predictor regressed: nfev={r.nfev}"


def test_lu_pattern_built_once_per_solve(monkeypatch):
    """The (3n×3n) stage and (n×n) error LU patterns — and FERAL's cached
    symbolic analysis — must be built once per solve and refactored in place,
    not re-created on every step. Re-analysing the pattern per refactor was the
    large-n bottleneck. Guard the invariant: exactly two patterns are built,
    regardless of how many times the step refactors."""
    from pounce.ode import _radau

    n_built = [0]
    orig = _radau._dense_lu_pattern

    def counting(N):
        n_built[0] += 1
        return orig(N)

    monkeypatch.setattr(_radau, "_dense_lu_pattern", counting)

    def f(t, y):
        return [y[1], 100.0 * (1 - y[0] ** 2) * y[1] - y[0]]

    r = po.solve_ivp(f, (0.0, 200.0), [2.0, 0.0], rtol=1e-6, atol=1e-9)
    assert r.success
    assert r.nlu >= 4, "test needs several refactors to be meaningful"
    assert n_built[0] == 2, f"LU pattern rebuilt per refactor ({n_built[0]} builds)"


# --- Jacobian strategy: JAX autodiff / central-difference fallback -----------

def test_jacobian_jax_autodiff_is_exact():
    """A JAX-traceable RHS gets an *exact* Jacobian from jax.jacfwd — matching
    the analytic Jacobian to ~machine precision, far tighter than any FD."""
    jnp = pytest.importorskip("jax.numpy")
    from pounce.ode._jacobian import make_ode_jac

    k1, k2, k3 = 0.04, 3e7, 1e4

    def f(t, y):
        y3 = 1.0 - y[0] - y[1]
        return jnp.array([-k1 * y[0] + k3 * y[1] * y3,
                          k1 * y[0] - k3 * y[1] * y3 - k2 * y[1] ** 2])

    def jac_analytic(y):
        y0, y1 = y
        y3 = 1 - y0 - y1
        return np.array([[-k1 - k3 * y1, k3 * (y3 - y1)],
                         [k1 + k3 * y1, -k3 * (y3 - y1) - 2 * k2 * y1]])

    jac = make_ode_jac(f)
    y = np.array([1.9e-6, 7.6e-12])
    J = jac(0.0, y, np.asarray(f(0.0, y), float))
    assert np.allclose(J, jac_analytic(y), rtol=1e-10, atol=1e-12)


def test_jacobian_central_diff_fallback_is_accurate():
    """A plain-NumPy RHS (untraceable by JAX) falls back to a *central*
    difference — accurate to O(d^2), not the noisy forward difference that
    previously ballooned the Robertson step count ~45x (pounce#175)."""
    from pounce.ode._jacobian import make_ode_jac

    k1, k2, k3 = 0.04, 3e7, 1e4

    def f(t, y):                       # np.array -> not JAX-traceable
        y3 = 1.0 - y[0] - y[1]
        return np.array([-k1 * y[0] + k3 * y[1] * y3,
                         k1 * y[0] - k3 * y[1] * y3 - k2 * y[1] ** 2])

    def jac_analytic(y):
        y0, y1 = y
        y3 = 1 - y0 - y1
        return np.array([[-k1 - k3 * y1, k3 * (y3 - y1)],
                         [k1 + k3 * y1, -k3 * (y3 - y1) - 2 * k2 * y1]])

    jac = make_ode_jac(f)
    y = np.array([1.9e-6, 7.6e-12])
    J = jac(0.0, y, f(0.0, y))
    # central difference reaches ~1e-4 relative here; a forward difference
    # over the same perturbation is ~40x worse and wrecks Newton contraction.
    assert np.allclose(J, jac_analytic(y), rtol=2e-4, atol=1e-10)


def test_robertson_longtime_step_count_bounded():
    """Robertson (reduced ODE, plain-NumPy RHS) integrated far onto its slow
    manifold. The central-difference Jacobian keeps the step count near SciPy's;
    the old forward difference took ~45x more steps (pounce#175). Guard the fix
    with an absolute bound well below the regressed count."""
    k1, k2, k3 = 0.04, 3e7, 1e4

    def f(t, y):
        y3 = 1.0 - y[0] - y[1]
        return np.array([-k1 * y[0] + k3 * y[1] * y3,
                         k1 * y[0] - k3 * y[1] * y3 - k2 * y[1] ** 2])

    r = po.solve_ivp(f, (0.0, 1e11), [1.0, 0.0], rtol=1e-8, atol=1e-10)
    assert r.success
    assert r.nstep < 2000, f"Jacobian-quality regression: nstep={r.nstep}"
    assert abs(r.y[0, -1] - 2.08e-8) < 5e-9


# --- index-1 DAE (mass matrix) -----------------------------------------------

def test_robertson_dae():
    """Robertson kinetics as an index-1 DAE: M y' = f with singular M."""
    k1, k2, k3 = 0.04, 3e7, 1e4

    def f(t, y):
        return [-k1 * y[0] + k3 * y[1] * y[2],
                k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
                y[0] + y[1] + y[2] - 1.0]

    M = np.diag([1.0, 1.0, 0.0])
    r = po.solve_ivp(f, (0.0, 1e4), [1.0, 0.0, 0.0], mass=M,
                     rtol=1e-6, atol=1e-8)
    yend = r.y[:, -1]
    # algebraic constraint held exactly; known Robertson value at t=1e4
    assert abs(yend.sum() - 1.0) < 1e-8
    assert abs(yend[0] - 0.1083) < 5e-3


def test_simple_dae():
    """y0' = -y0, 0 = y1 - y0**2: algebraic state tracks the differential one."""
    def f(t, y):
        return [-y[0], y[1] - y[0] ** 2]

    M = np.diag([1.0, 0.0])
    r = po.solve_ivp(f, (0.0, 2.0), [1.0, 1.0], mass=M, rtol=1e-8, atol=1e-10,
                     dense_output=True)
    tt = np.linspace(0, 2, 30)
    y = r.sol(tt)
    assert np.max(np.abs(y[0] - np.exp(-tt))) < 1e-6
    assert np.max(np.abs(y[1] - np.exp(-2 * tt))) < 1e-6


def test_singular_mass_projects_inconsistent_ic():
    """gh #215: a rough algebraic guess in y0 (y1=5, manifold wants y1=y0**2=1)
    is projected onto 0 = y1 - y0**2 by default, matching solve_dae — the mass
    path used to echo it back off-manifold and silently."""
    def f(t, y):
        return [-y[0], y[1] - y[0] ** 2]

    M = np.diag([1.0, 0.0])
    r = po.solve_ivp(f, (0.0, 2.0), [1.0, 5.0], mass=M, rtol=1e-8, atol=1e-10)
    assert r.success
    # res.y[:, 0] is on the manifold, not the user's inconsistent input.
    assert abs(r.y[1, 0] - r.y[0, 0] ** 2) < 1e-9
    assert abs(r.y[1, 0] - 1.0) < 1e-9

    # opt out: consistent="assume" trusts the input verbatim (old behavior).
    ra = po.solve_ivp(f, (0.0, 2.0), [1.0, 5.0], mass=M, consistent="assume",
                      rtol=1e-8, atol=1e-10)
    assert ra.y[1, 0] == 5.0

    with pytest.raises(ValueError):
        po.solve_ivp(f, (0.0, 2.0), [1.0, 5.0], mass=M, consistent="bogus")


def test_project_output_nonlinear_constraint():
    """gh #216: project_output Newton-polishes interpolated output points onto a
    nonlinear algebraic manifold; the interpolated residual drops sharply and
    the trajectory itself is unchanged."""
    def f(t, y):
        return [-y[0], y[1] - y[0] ** 2]

    M = np.diag([1.0, 0.0])
    te = np.linspace(0.0, 2.0, 100)
    r = po.solve_ivp(f, (0.0, 2.0), [1.0, 1.0], mass=M, rtol=1e-8, atol=1e-10,
                     t_eval=te)
    rp = po.solve_ivp(f, (0.0, 2.0), [1.0, 1.0], mass=M, rtol=1e-8, atol=1e-10,
                      t_eval=te, project_output=True)

    resid = np.abs(r.y[1] - r.y[0] ** 2).max()
    residp = np.abs(rp.y[1] - rp.y[0] ** 2).max()
    assert residp < resid / 10          # interpolation gap closed by an order+
    assert residp < 1e-9
    # differential component (and hence the physical trajectory) is untouched.
    assert np.max(np.abs(rp.y[0] - np.exp(-te))) < 1e-7


def test_project_output_linear_constraint_is_noop():
    """A linear conservation law (Robertson's sum=1) is exact under the cubic
    dense output, so project_output is auto-skipped and returns identical y."""
    k1, k2, k3 = 0.04, 3e7, 1e4

    def f(t, y):
        return [-k1 * y[0] + k3 * y[1] * y[2],
                k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
                y[0] + y[1] + y[2] - 1.0]

    M = np.diag([1.0, 1.0, 0.0])
    te = np.logspace(-3, 4, 60)
    base = po.solve_ivp(f, (0.0, 1e4), [1.0, 0.0, 0.0], mass=M,
                        rtol=1e-6, atol=1e-8, t_eval=te)
    proj = po.solve_ivp(f, (0.0, 1e4), [1.0, 0.0, 0.0], mass=M,
                        rtol=1e-6, atol=1e-8, t_eval=te, project_output=True)
    assert np.array_equal(base.y, proj.y)     # skipped: bit-for-bit identical


# --- SciPy-signature plumbing ------------------------------------------------

def test_t_eval_and_args():
    """args threads parameters; t_eval picks output points."""
    te = np.linspace(0, 2, 6)
    r = po.solve_ivp(lambda t, y, a: [a * y[0]], (0, 2), [1.0],
                     args=(-1.0,), t_eval=te, rtol=1e-9, atol=1e-12)
    assert np.allclose(r.t, te)
    assert np.max(np.abs(r.y[0] - np.exp(-te))) < 1e-7


def test_dense_output_callable():
    r = po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0],
                     dense_output=True, rtol=1e-9, atol=1e-12)
    assert callable(r.sol)
    assert abs(r.sol(0.5)[0] - np.exp(-0.5)) < 1e-6


def test_result_is_dict_subscriptable():
    """OdeResult supports both attribute and SciPy-Bunch dict access."""
    r = po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0])
    assert r["y"][0, -1] == r.y[0, -1]
    assert "success" in r and r.get("status") == 0
    assert set(["t", "y", "status", "success"]).issubset(set(r.keys()))


def test_non_radau_method_raises():
    with pytest.raises(NotImplementedError):
        po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0], method="RK45")


def test_step_cap_reports_failure_not_success():
    """Hitting the internal step cap returns status<0 / success=False (SciPy
    behaviour), with the partial trajectory — never raises."""
    from pounce.ode import _radau
    res = _radau.integrate(lambda t, y: [-y[0]], 0.0, 100.0, np.array([1.0]),
                           rtol=1e-9, atol=1e-12, max_steps=3)
    assert res["success"] is False and res["status"] < 0
    assert "maximum number" in res["message"].lower()
    assert res["t"][-1] < 100.0          # partial trajectory returned


def test_failure_with_t_eval_returns_nans_not_garbage():
    """No recorded steps + t_eval requested must yield NaNs, not garbage."""
    from pounce.ode import _radau
    te = np.linspace(0, 1, 5)
    res = _radau.integrate(lambda t, y: [-y[0]], 0.0, 1.0, np.array([1.0]),
                           t_eval=te, max_steps=0)
    assert res["success"] is False
    assert res["y"].shape == (1, te.size)
    assert np.all(np.isnan(res["y"]))


def test_info_excluded_from_dict_surface():
    """The internal `info` field must not leak through the Bunch interface."""
    r = po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0])
    assert "info" not in r.keys()
    assert "info" not in r
    with pytest.raises(KeyError):
        r["info"]
    # consistency: a method name is neither a key nor membership-true
    assert "get" not in r and "keys" not in r


# --- differentiable JAX layer ------------------------------------------------

def test_jax_odeint_gradients():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import pounce.jax as pj
    from jax import config
    config.update("jax_enable_x64", True)

    t = jnp.linspace(0.0, 2.0, 81)
    T, k0 = 2.0, 0.7

    def f(tt, y, th):
        return jnp.array([-th[0] * y[0]])

    def yT_of_k(k):
        return pj.odeint(f, jnp.array([1.0]), t, jnp.array([k])).y[0, -1]

    def yT_of_y0(y0v):
        return pj.odeint(f, jnp.array([y0v]), t, jnp.array([k0])).y[0, -1]

    assert abs(float(yT_of_k(k0)) - np.exp(-k0 * T)) < 1e-6
    assert abs(float(jax.grad(yT_of_k)(k0)) + T * np.exp(-k0 * T)) < 1e-5
    assert abs(float(jax.grad(yT_of_y0)(1.0)) - np.exp(-k0 * T)) < 1e-5


def test_jax_odeint_jacobian_vs_fd():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import pounce.jax as pj
    from jax import config
    config.update("jax_enable_x64", True)

    t = jnp.linspace(0.0, 5.0, 201)
    y0 = jnp.array([1.0, 0.0])

    def f(tt, y, th):
        w, c = th[0], th[1]
        return jnp.array([y[1], -w * w * y[0] - 2 * c * w * y[1]])

    def end(th):
        return pj.odeint(f, y0, t, th).y[:, -1]

    th0 = jnp.array([1.3, 0.1])
    J = np.asarray(jax.jacobian(end)(th0))
    h = 1e-6
    Jfd = np.stack([
        (np.asarray(end(th0.at[i].add(h))) - np.asarray(end(th0.at[i].add(-h)))) / (2 * h)
        for i in range(2)
    ], axis=1)
    assert np.max(np.abs(J - Jfd)) < 1e-6


# --- differentiable Torch layer ----------------------------------------------

def test_torch_odeint_gradients():
    torch = pytest.importorskip("torch")
    import pounce.torch as pt
    torch.set_default_dtype(torch.float64)

    t = torch.linspace(0.0, 2.0, 81, dtype=torch.float64)
    T, k0 = 2.0, 0.7

    def f(tt, y, th):
        return torch.stack([-th[0] * y[0]])

    k = torch.tensor([k0], dtype=torch.float64, requires_grad=True)
    y0 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    yT = pt.odeint(f, y0, t, k).y[0, -1]
    yT.backward()
    assert abs(yT.item() - np.exp(-k0 * T)) < 1e-6
    assert abs(k.grad.item() + T * np.exp(-k0 * T)) < 1e-5
    assert abs(y0.grad.item() - np.exp(-k0 * T)) < 1e-5


def test_vectorized_arg_warns_not_silent():
    """gh #165: vectorized=True is ignored, but no longer silently."""
    with pytest.warns(UserWarning, match="vectorized"):
        po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0], vectorized=True)


def test_unknown_option_warns():
    """gh #165: unrecognized options warn instead of vanishing silently."""
    with pytest.warns(UserWarning, match="unrecognized options"):
        po.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0], not_a_real_option=3)


# --- events (SciPy-compatible) -----------------------------------------------

def test_events_non_terminal_match_analytic():
    """y' = -y, y0=1 => y=e^-t. Threshold crossings at ln2 (y=0.5), ln5 (y=0.2)."""
    def f(t, y):
        return [-y[0]]

    def make(level):
        e = lambda t, y: y[0] - level
        return e

    r = po.solve_ivp(f, (0, 5), [1.0], events=[make(0.5), make(0.2)],
                     rtol=1e-9, atol=1e-12)
    assert r.success and r.status == 0
    assert abs(r.t_events[0][0] - np.log(2)) < 1e-7
    assert abs(r.t_events[1][0] - np.log(5)) < 1e-7
    assert abs(r.y_events[0][0, 0] - 0.5) < 1e-9     # state at the event


def test_terminal_event_stops_with_status_1():
    def f(t, y):
        return [-y[0]]
    ev = lambda t, y: y[0] - 0.5
    ev.terminal = True
    r = po.solve_ivp(f, (0, 5), [1.0], events=ev, rtol=1e-9, atol=1e-12)
    assert r.success and r.status == 1               # terminated by event
    assert abs(r.t[-1] - np.log(2)) < 1e-7           # stopped at the event
    assert "termination event" in r.message.lower()


def test_event_direction_filter():
    """y only falls, so a rising-only event never fires; falling fires once."""
    def f(t, y):
        return [-y[0]]
    rising = lambda t, y: y[0] - 0.5
    rising.direction = 1.0
    falling = lambda t, y: y[0] - 0.5
    falling.direction = -1.0
    r_up = po.solve_ivp(f, (0, 5), [1.0], events=rising, rtol=1e-8, atol=1e-10)
    r_dn = po.solve_ivp(f, (0, 5), [1.0], events=falling, rtol=1e-8, atol=1e-10)
    assert r_up.t_events[0].size == 0
    assert r_dn.t_events[0].size == 1
    assert abs(r_dn.t_events[0][0] - np.log(2)) < 1e-7


# --- steps, events and output times against SciPy ----------------------------

@pytest.mark.parametrize("span", [1e3, 1.0, 1e-6, 1e-12, 1e-15])
def test_time_unit_does_not_matter(span):
    """The step floor was absolute (1e-12), so an integration over a
    picosecond stopped after one step, or never took one."""
    r = po.solve_ivp(lambda t, y: -y / span, (0.0, span), [1.0],
                     rtol=1e-8, atol=1e-10)
    assert r.success
    assert r.t[-1] == span
    assert r.y[0, -1] == pytest.approx(np.exp(-1), abs=1e-6)


def test_last_step_lands_on_the_end_of_an_offset_span():
    t0, t1 = 1.0, 1.0 + 1e-9
    r = po.solve_ivp(lambda t, y: [1e9], (t0, t1), [0.0])
    assert r.success and r.t[-1] == t1
    assert r.y[0, -1] == pytest.approx((t1 - t0) * 1e9, rel=1e-6)


def _clock(t, y):
    return [1.0]


@pytest.mark.parametrize("zero", [0.0, 0.7, 1.0, 2.0])
def test_event_zero_on_a_step_boundary_is_recorded_once(zero):
    """At the start (0), inside a step (0.7), between two steps (1) and at
    the end (2). The first, third and fourth used to be missed."""
    r = po.solve_ivp(_clock, (0.0, 2.0), [0.0], events=lambda t, y: t - zero,
                     first_step=0.5, max_step=0.5)
    np.testing.assert_allclose(r.t_events[0], [zero], atol=1e-12)


def test_direction_excludes_a_zero_at_the_start():
    """How to leave the launch out of "it hit the ground"."""
    ground = lambda t, y: y[0]
    ground.direction = -1.0
    r = po.solve_ivp(lambda t, y: [y[1], -9.81], (0.0, 3.0), [0.0, 9.81],
                     events=ground, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(r.t_events[0], [2.0], atol=1e-6)


def test_terminal_event_on_a_step_boundary_stops():
    ev = lambda t, y: y[0] - 1.0
    ev.terminal = True
    r = po.solve_ivp(_clock, (0.0, 3.0), [0.0], events=ev,
                     first_step=0.5, max_step=0.5)
    assert r.status == 1
    assert r.t[-1] == pytest.approx(1.0, abs=1e-9)


def test_nothing_is_reported_past_a_terminal_event():
    """Neither output times nor other events of the step that ended it."""
    sp = pytest.importorskip("scipy.integrate")
    fall = lambda t, y: np.array([y[1], -9.81])
    hit = lambda t, y: y[0]
    hit.terminal = True
    hit.direction = -1
    below = lambda t, y: y[0] + 0.5
    kw = dict(t_eval=np.linspace(0, 5, 51), events=[hit, below])
    r = po.solve_ivp(fall, (0, 5), [10.0, 0.0], **kw)
    s = sp.solve_ivp(fall, (0, 5), [10.0, 0.0], method="Radau", **kw)
    np.testing.assert_allclose(r.t, s.t)
    assert r.y.shape == s.y.shape and r.y[0].min() >= 0.0
    assert r.t_events[1].size == 0


def test_t_eval_is_truncated_where_the_integration_stopped():
    """y' = y^2 blows up at t = 1; output beyond it was extrapolated."""
    r = po.solve_ivp(lambda t, y: y ** 2, (0, 2), [1.0],
                     t_eval=np.linspace(0, 2, 21))
    assert not r.success
    assert r.t.size == r.y.shape[1] < 21
    assert r.t[-1] <= 1.0 + 1e-6


@pytest.mark.parametrize("t_eval", [[0, 1, 9.0], [-1.0, 0, 1], [1, 0.5, 0.2], [[0, 1]]])
def test_bad_t_eval_raises(t_eval):
    with pytest.raises(ValueError, match="t_eval"):
        po.solve_ivp(lambda t, y: -y, (0, 2), [1.0], t_eval=t_eval)


def test_complex_state_is_refused():
    """The imaginary part used to be dropped."""
    with pytest.raises(NotImplementedError, match="complex"):
        po.solve_ivp(lambda t, y: 1j * y, (0, 1), np.array([1 + 0j]))


def test_zero_length_span_returns_the_start():
    r = po.solve_ivp(lambda t, y: -y, (1.0, 1.0), [3.0], t_eval=[1.0],
                     dense_output=True)
    assert r.success
    np.testing.assert_array_equal(r.y, [[3.0]])
    assert r.sol(1.0)[0] == 3.0


@pytest.mark.parametrize("cap", [1e-6, 1e-10, 1e-12])
def test_small_mass_entry_is_not_an_algebraic_row(cap):
    """C V' = -V/R with C in farads. Below an absolute 1e-9 the row was taken
    for an algebraic one and V(0) replaced by the solution of V/R = 0. The
    second row keeps the other class: V_c = V is algebraic."""
    tau = 1e-6
    r = po.solve_ivp(lambda t, y: [-y[0] * cap / tau, y[0] - y[1]], (0.0, tau),
                     [1.0, 1.0], mass=np.diag([cap, 0.0]), rtol=1e-7, atol=1e-9)
    assert r.success
    np.testing.assert_allclose(r.y[:, 0], [1.0, 1.0])
    np.testing.assert_allclose(r.y[:, -1], np.exp(-1), atol=1e-5)


# --- bad input: every one of these hung, or divided by zero in the step control

_BAD_INPUT = [
    (dict(first_step=0), "first_step"),
    (dict(first_step=3.0), "first_step"),
    (dict(max_step=-1.0), "max_step"),
    (dict(max_step=0.0), "max_step"),
    (dict(atol=-1.0), "atol"),
    (dict(atol=[1e-6] * 3), "atol"),
    (dict(atol=0.0, y0=[0.0, 1.0]), "atol"),
    (dict(rtol=np.nan), "NaN"),
    (dict(y0=[np.nan, 1.0]), "finite"),
    (dict(y0=[]), "empty"),
    (dict(t_span=(0.0, np.inf)), "finite"),
]


@pytest.mark.parametrize("bad, match", _BAD_INPUT)
def test_bad_input_raises_a_value_error(bad, match):
    kw = {"t_span": (0.0, 1.0), "y0": [1.0, 2.0], **bad}
    with pytest.raises(ValueError, match=match):
        po.solve_ivp(lambda t, y: -y, **kw)
    with pytest.raises(ValueError, match=match):
        po.solve_dae(lambda t, y, yp: yp + y, **kw)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_rhs_not_finite_at_the_start_raises(value):
    """SciPy raises a ValueError here too. NaN made the step NaN, which no
    comparison in the step loop ever ended."""
    with pytest.raises(ValueError, match="not finite at the start"):
        po.solve_ivp(lambda t, y: y * value, (0.0, 1.0), [1.0])


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_rhs_not_finite_past_the_start_is_a_failure_status(value):
    """At t0 the value is finite and nowhere else: the trial point of the
    initial step rule used to give a step of 0 and a ZeroDivisionError."""
    r = po.solve_ivp(lambda t, y: y * (value if t > 0 else 1.0), (0.0, 1.0), [1.0])
    assert r.status == -1 and not r.success
    r = po.solve_ivp(lambda t, y: y * (value if t > 0.5 else -1.0), (0.0, 1.0), [1.0])
    assert r.status == -1 and not r.success
    assert 0.4 < r.t[-1] <= 0.5
    np.testing.assert_allclose(r.y[0], np.exp(-r.t), rtol=1e-2)


def test_too_small_rtol_is_raised_with_a_warning():
    with pytest.warns(UserWarning, match="rtol"):
        r = po.solve_ivp(lambda t, y: -y, (0.0, 1.0), [1.0], rtol=0.0, atol=1e-10)
    assert r.success
    np.testing.assert_allclose(r.y[0, -1], np.exp(-1.0), rtol=1e-9)
