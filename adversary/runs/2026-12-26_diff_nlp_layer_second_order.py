"""Adversary follow-up: second derivatives through the NLP layer (torch double backward, jax.hessian).
Family: diff   Class: second order of x*(p) through the implicit-function rule
Same disk-projection model as 2026-12-26_diff_nlp_layer_disk_projection.py
(closed form x*(p)). Scalar L(p) = w . x*(p), w = (1, -2, 0.5).
Oracle: central finite difference (h = 1e-5) of the closed-form Jacobian, so
  d2L/dp2 = sum_i w_i d2 x_i/dp2 with no solver involved.
pounce: (a) torch: torch.autograd.functional.hessian on L through pounce.torch.solve
        (double backward through the custom autograd.Function); also
        gradgradcheck; (b) jax: jax.hessian through pounce.jax.solve, whose
        docstring says it composes with "hessian and higher orders".
"""
import numpy as np, torch, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import importlib.util, os
spec = importlib.util.spec_from_file_location("base", os.path.join(os.path.dirname(__file__), "2026-12-26_diff_nlp_layer_disk_projection.py"))
src = open(spec.origin).read().split("named = {")[0]
ns = {"__name__": "base"}; exec(src, ns)
closed, torch_sol, jax_sol = ns["closed"], ns["torch_sol"], ns["jax_sol"]
w = np.array([1.0, -2.0, 0.5])


def H_closed(p, h=1e-5):
    J = lambda q: w @ closed(q)[1]
    return np.stack([(J(p + h * e) - J(p - h * e)) / (2 * h) for e in np.eye(4)], axis=1)


cases = {"both_active": [3.0, 4.0, 2.0, 1.2], "disk_only": [-1.0, 2.0, 1.5, 0.1], "both_inactive": [0.3, 0.4, 2.0, 0.1]}
wt = torch.tensor(w, dtype=torch.float64)
out = {}
for name, p in cases.items():
    p = np.array(p)
    Hc = H_closed(p); Hc = 0.5 * (Hc + Hc.T)
    try:
        Ht = torch.autograd.functional.hessian(lambda q: wt @ torch_sol(q), torch.tensor(p, dtype=torch.float64)).numpy()
        et = np.max(np.abs(Ht - Hc))
    except Exception as e:
        Ht, et = None, f"raised {type(e).__name__}: {str(e)[:100]}"
    try:
        Hj = np.asarray(jax.hessian(lambda q: jnp.dot(jnp.array(w), jax_sol(q)))(jnp.array(p)))
        ej = np.max(np.abs(Hj - Hc))
    except Exception as e:
        Hj, ej = None, f"raised {type(e).__name__}: {str(e)[:100]}"
    out[name] = (Hc, Ht, Hj)
    fmt = lambda e: f"{e:.2e}" if isinstance(e, float) else e
    print(f"{name:14} |H_closed|max={np.max(np.abs(Hc)):.3f}  torch err {fmt(et)}  jax err {fmt(ej)}")
Hc, Ht, Hj = out["both_active"]
np.set_printoptions(precision=4, suppress=True)
print("both_active closed-form Hessian:\n", Hc)
print("torch:\n", Ht)
print("jax:\n", Hj)
ok_t = all(o[1] is not None and np.max(np.abs(o[1] - o[0])) < 1e-4 for o in out.values())
ok_j = all(o[2] is not None and np.max(np.abs(o[2] - o[0])) < 1e-4 for o in out.values())
print(f"torch second order matches: {ok_t}; jax second order matches: {ok_j}")
print("VERDICT: " + ("PASS" if ok_t and ok_j else "GRADIENT_ERROR (" + ", ".join(
    n for n, ok in (("torch", ok_t), ("jax", ok_j)) if not ok) + " second order off the closed form)"))
