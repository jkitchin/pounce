"""Adversary cross-check: noise-limited stop window (PR #1398 commit 3, gh#1373/gh#1016)
Family: nlp   Class: unconstrained dense quadratic under L-BFGS, objective
noise-limited late in the solve
Source: constructed; closed form x* = -A^{-1} b, f* = -b'A^{-1}b/2.
The PR changed the gh#1373 window to count only iterates in noise-limited
mode. Risks probed: (a) stopping at Acceptable/MaxIter where a strict
certificate is reachable (the bug fixed), (b) certifying a point that is not
the minimizer, (c) running away (iteration blow-up) now that the window
starts later. Sizes n = 5..60, condition numbers 1e1..1e6, objective offsets
that make |f| large (noise-limited earlier) and zero.
"""
import time
import numpy as np
import pounce

rng = np.random.default_rng(1373)


def status_of(res):
    info = getattr(res, "info", {}) or {}
    return str(info.get("status_msg") or info.get("status") or res.message)


rows = []
for n in (5, 10, 20, 40, 60):
    for cond in (1e1, 1e3, 1e6):
        for offset in (0.0, 1e6, 1e10):
            Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
            ev = np.logspace(0, np.log10(cond), n)
            A = (Q * ev) @ Q.T
            A = 0.5 * (A + A.T)
            b = rng.normal(size=n)
            xs = -np.linalg.solve(A, b)
            fs = 0.5 * xs @ A @ xs + b @ xs + offset
            fun = lambda x: 0.5 * x @ A @ x + b @ x + offset
            jac = lambda x: A @ x + b
            t0 = time.perf_counter()
            r = pounce.minimize(fun, np.zeros(n), jac=jac, hessian_approximation="limited-memory", max_iter=3000)
            t = time.perf_counter() - t0
            st = status_of(r)
            info = getattr(r, "info", {}) or {}
            it = info.get("iterations", getattr(r, "nit", None))
            # Distance to the minimizer in the A-norm is what the objective can resolve.
            gap = float(r.fun - fs)
            xerr = np.abs(r.x - xs).max() / max(1.0, np.abs(xs).max())
            strict = "succeeded" in st.lower()
            # A certificate is false if the gradient at the returned point is far
            # from stationary relative to its scale.
            g = np.abs(A @ r.x + b).max()
            gscale = max(1.0, np.abs(b).max(), cond * np.abs(r.x).max())
            false_cert = (strict or "acceptable" in st.lower()) and g > 1e-5 * gscale
            ok = not false_cert
            rows.append((n, cond, offset, st, it, ok, xerr, g, t))

fails = 0
bad = 0
for n, cond, off, st, it, ok, xerr, g, t in rows:
    fails += not ok
    bad += "succeeded" not in st.lower()
    print(f"n={n:3d} cond={cond:7.0e} off={off:7.0e} {'ok' if ok else 'FAIL':4s} it={it} xerr={xerr:.1e} |g|={g:.1e} t={t:.3f} {st}")
print(f"cases={len(rows)} fails={fails} non_strict={bad} max_t={max(r[8] for r in rows):.3f}s")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
