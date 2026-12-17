"""gh#1373: the stall stop is flagged in ``info["stall_stop"]``.

Its exit shares status 3 (``Search_Direction_Becomes_Too_Small``) with other
tiny-step stalls, so a caller (discopt) needs a field, not the warning text,
to tell a fit stopped at its gradient's noise floor from a real failure.
Both branches: a noisy-gradient fit that stops sets the flag, the same fit
with an exact gradient converges with it ``None``.
"""
import hashlib

import numpy as np

import pounce

T = 0.1 + 0.1 * np.arange(30)
_rng = np.random.default_rng(7)


def _model(p, t):
    k1 = 3.0 * np.exp(4.0 * (1.0 - p[0]))
    k2 = np.exp(4.0 * (1.0 - p[1]))
    return np.exp(-k1 * t) + 0.5 * np.exp(-k2 * t)


Y = _model([0.98, 1.05], T) + 0.02 * (_rng.random(T.size) - 0.5)


def _parts(p):
    k1 = 3.0 * np.exp(4.0 * (1.0 - p[0]))
    k2 = np.exp(4.0 * (1.0 - p[1]))
    e1 = np.exp(-k1 * T)
    e2 = 0.5 * np.exp(-k2 * T)
    r = e1 + e2 - Y
    j0 = e1 * (-T) * (-4.0 * k1)
    j1 = e2 * (-T) * (-4.0 * k2)
    h00 = e1 * T * T * 16.0 * k1 * k1 + e1 * (-T) * (16.0 * k1)
    h11 = e2 * T * T * 16.0 * k2 * k2 + e2 * (-T) * (16.0 * k2)
    return r, j0, j1, h00, h11


def _hash_noise(x, salt):
    h = hashlib.blake2b(np.asarray(x, dtype=float).tobytes(), digest_size=8,
                        salt=salt.to_bytes(8, "little")).digest()
    return int.from_bytes(h, "little") / 2.0**64 * 2.0 - 1.0


def _fit(g_noise):
    def f(p):
        r = _parts(p)[0]
        return float(r @ r)

    def g(p):
        r, j0, j1, _, _ = _parts(p)
        scale = np.abs(j0).sum() + np.abs(j1).sum()
        return np.array([
            2.0 * r @ j0 + g_noise * scale * _hash_noise(p, 2),
            2.0 * r @ j1 + g_noise * scale * _hash_noise(p, 3),
        ])

    def h(p):
        r, j0, j1, h00, h11 = _parts(p)
        return 2.0 * np.array([
            [j0 @ j0 + r @ h00, j0 @ j1],
            [j0 @ j1, j1 @ j1 + r @ h11],
        ])

    return pounce.minimize(f, [0.8, 1.3], jac=g, hess=h,
                           bounds=[(0.5, 1.5)] * 2, max_iter=500,
                           stall_stop_iters=15)  # opt-in


def test_a_stall_stopped_fit_is_flagged():
    r = _fit(1e-3)
    assert r.status == 3, (r.status, r.message, r.nit)
    assert r.info["stall_stop"] in ("null_steps", "window"), r.info["stall_stop"]
    assert any(w.startswith("stall_stop:") for w in r.info["warnings"])
    assert r.nit <= 60, r.nit
    # The gradient's scatter sets the floor's radius (see the Rust test).
    x_star = _fit(0.0).x
    assert np.linalg.norm(r.x - x_star) < 2e-3, (r.x, x_star)


def test_a_converged_fit_is_not_flagged():
    r = _fit(0.0)
    assert r.status == 0, (r.status, r.message)
    assert r.info["stall_stop"] is None
