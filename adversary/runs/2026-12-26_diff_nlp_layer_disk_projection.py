"""Adversary cross-check: general-NLP differentiable layer (torch and JAX), closed-form Jacobian.
Family: diff   Class: parametric NLP, nonlinear active inequality + parametric linear row
Entry points: pounce.torch.solve and pounce.jax.solve (implicit-function rule on
  the full KKT system). Every earlier diff probe in the log used the QP/SOCP
  layers; this is the first on the NLP layer.
Problem, p = (a1, a2, r, c):
  min (x1 - a1)^2 + (x2 - a2)^2 + (x3 - 0.5)^2
  s.t. x1^2 + x2^2 - r^2 <= 0,   x3 - c >= 0
Closed form: (x1, x2) = r a/|a| if |a| > r else a;  x3 = max(0.5, c).
  Outside the disk  d(x1,x2)/da = (r/|a|)(I - a a^T/|a|^2), d/dr = a/|a|;
  inside            d/da = I, d/dr = 0;   dx3/dc = 1 if c > 0.5 else 0.
Oracle: that closed form (and a central finite difference of it, as a check of
  the derivation), torch.autograd.gradcheck in float64, and JAX <-> torch parity.
Cases: 4 named points (both active, both inactive, mixed) plus 30 random ones,
  each at least 0.05 away from a kink (| |a| - r | and |c - 0.5|).
"""
import time
import numpy as np
import torch
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import pounce.torch as pt
import pounce.jax as pj

INF = 1e20


def closed(p):
    a = p[:2]; r, c = p[2], p[3]; na = np.linalg.norm(a)
    x = np.zeros(3); J = np.zeros((3, 4))
    if na > r:
        x[:2] = r * a / na; J[:2, :2] = (r / na) * (np.eye(2) - np.outer(a, a) / na ** 2); J[:2, 2] = a / na
    else:
        x[:2] = a; J[:2, :2] = np.eye(2)
    x[2] = max(0.5, c); J[2, 3] = 1.0 if c > 0.5 else 0.0
    return x, J


def fd_closed(p, h=1e-6):
    return np.stack([(closed(p + h * e)[0] - closed(p - h * e)[0]) / (2 * h) for e in np.eye(4)], axis=1)


kw = dict(n=3, m=2, cl=[-INF, 0.0], cu=[0.0, INF], x0=[0.1, 0.1, 1.0])
f_t = lambda x, p: (x[0] - p[0]) ** 2 + (x[1] - p[1]) ** 2 + (x[2] - 0.5) ** 2
g_t = lambda x, p: torch.stack([x[0] ** 2 + x[1] ** 2 - p[2] ** 2, x[2] - p[3]])
f_j = lambda x, p: (x[0] - p[0]) ** 2 + (x[1] - p[1]) ** 2 + (x[2] - 0.5) ** 2
g_j = lambda x, p: jnp.stack([x[0] ** 2 + x[1] ** 2 - p[2] ** 2, x[2] - p[3]])


def torch_sol(p):
    return pt.solve(p, f=f_t, g=g_t, x0=torch.tensor(kw["x0"], dtype=torch.float64), n=3, m=2, cl=kw["cl"], cu=kw["cu"])


def jax_sol(p):
    return pj.solve(p, f=f_j, g=g_j, x0=jnp.array(kw["x0"]), n=3, m=2, cl=kw["cl"], cu=kw["cu"])


named = {"both_active": [3.0, 4.0, 2.0, 1.2], "both_inactive": [0.3, 0.4, 2.0, 0.1],
         "disk_only": [-1.0, 2.0, 1.5, 0.1], "row_only": [0.5, -0.5, 3.0, 2.0]}
rng = np.random.default_rng(1226)
cases = dict(named)
while len(cases) < len(named) + 30:
    p = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0.5, 3), rng.uniform(-1, 2)])
    if abs(np.linalg.norm(p[:2]) - p[2]) > 0.05 and abs(p[3] - 0.5) > 0.05:
        cases[f"r{len(cases) - len(named):02d}"] = list(p)

rows = []
t_t = t_j = 0.0
for name, p in cases.items():
    p = np.array(p, dtype=float)
    xs, Js = closed(p)
    derr = np.max(np.abs(fd_closed(p) - Js))
    pt_ = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    t0 = time.perf_counter()
    xt = torch_sol(pt_).detach().numpy()
    Jt = torch.autograd.functional.jacobian(lambda q: torch_sol(q), pt_).numpy()
    t_t += time.perf_counter() - t0
    t0 = time.perf_counter()
    xj = np.asarray(jax_sol(jnp.array(p)))
    Jj = np.asarray(jax.jacobian(jax_sol)(jnp.array(p)))
    t_j += time.perf_counter() - t0
    rows.append(dict(name=name, p=p, xerr_t=np.max(np.abs(xt - xs)), xerr_j=np.max(np.abs(xj - xs)),
                     Jerr_t=np.max(np.abs(Jt - Js)), Jerr_j=np.max(np.abs(Jj - Js)),
                     parity=np.max(np.abs(Jt - Jj)), derr=derr))

gc = torch.autograd.gradcheck(lambda q: torch_sol(q), (torch.tensor(named["both_active"], dtype=torch.float64,
                                                                   requires_grad=True),), eps=1e-6, atol=1e-5, raise_exception=False)
try:
    ggc = torch.autograd.gradgradcheck(lambda q: torch_sol(q), (torch.tensor(named["both_active"], dtype=torch.float64,
                                                                           requires_grad=True),), eps=1e-6, atol=1e-4,
                                       raise_exception=False)
except Exception as e:
    ggc = f"raised {type(e).__name__}: {str(e)[:120]}"

print(f"{'case':14} {'x err t':>9} {'x err j':>9} {'J err t':>9} {'J err j':>9} {'t vs j':>9} {'closed-form FD':>14}")
for r in rows[:len(named)]:
    print(f"{r['name']:14} {r['xerr_t']:9.1e} {r['xerr_j']:9.1e} {r['Jerr_t']:9.1e} {r['Jerr_j']:9.1e} {r['parity']:9.1e} {r['derr']:14.1e}")
rnd = rows[len(named):]
mx = lambda k: max(r[k] for r in rnd)
print(f"{'30 random max':14} {mx('xerr_t'):9.1e} {mx('xerr_j'):9.1e} {mx('Jerr_t'):9.1e} {mx('Jerr_j'):9.1e} {mx('parity'):9.1e} {mx('derr'):14.1e}")
print(f"gradcheck (both_active): {gc}; gradgradcheck: {ggc}")
print(f"time torch {t_t:.2f}s jax {t_j:.2f}s (solve + Jacobian, {len(rows)} cases)")
worst = max(rows, key=lambda r: max(r["Jerr_t"], r["Jerr_j"]))
print("worst:", worst["name"], np.round(worst["p"], 4), f"{max(worst['Jerr_t'], worst['Jerr_j']):.2e}")
bad = [r for r in rows if max(r["Jerr_t"], r["Jerr_j"]) > 1e-5 or max(r["xerr_t"], r["xerr_j"]) > 1e-6]
print("VERDICT: " + ("PASS" if not bad and gc is True else
      f"FAIL ({len(bad)} cases off the closed form; gradcheck {gc})"))
