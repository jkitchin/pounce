"""Repro: direct (qp_hsde=False) IPM reports numerical_failure at a KKT-exact point when tol is LOOSE,
and optimal when tol is tight. Model: Q4 of 2026-12-23_qp_kill-switch-ablation.py (cond(P)=1e10,
2 equality rows), regenerated here standalone."""
import numpy as np, pounce
print(pounce.__version__)
rng = np.random.default_rng(31)
# replay the generator stream of the sweep script up to Q4
n = 8; rng.uniform(-2, 2, n); rng.normal(size=n)
n = 6; rng.normal(size=(3, n)); rng.normal(size=n); rng.normal(size=n)
n = 7; rng.normal(size=(n, n)); rng.normal(size=n); rng.normal(size=(3, n)); rng.normal(size=3)
n = 6; Q, _ = np.linalg.qr(rng.normal(size=(n, n))); P = Q @ np.diag(np.logspace(0, 10, n)) @ Q.T; P = (P + P.T) / 2
c = rng.normal(size=n); A = rng.normal(size=(2, n)); b = rng.normal(size=2)
K = np.block([[P, A.T], [A, np.zeros((2, 2))]]); xs = np.linalg.solve(K, np.r_[-c, b])[:n]; fs = 0.5 * xs @ P @ xs + c @ xs
for tol in (1e-2, 1e-4, 1e-6, 1e-7, 1e-8):
    for kw in ({"qp_hsde": False}, {"qp_hsde": False, "qp_equilibrate": False}, {}):
        r = pounce.solve_qp(P=P, c=c, A=A, b=b, tol=tol, **kw)
        print(f"tol={tol:g} {str(kw):<45} {r.status:<18} iters={r.iters} rel_obj={abs(r.obj-fs)/abs(fs):.1e} "
              f"|x-x*|={np.max(np.abs(np.asarray(r.x)-xs)):.1e} kkt={r.residuals['kkt_error']:.1e}")
r0 = pounce.solve_qp(P=P, c=c, A=A, b=b)
rw = pounce.solve_qp(P=P, c=c, A=A, b=b, tol=1e-6, warm_start=r0)
print("warm from own optimum, tol=1e-6:", rw.status, rw.iters)
