"""Adversary cross-check: Lasserre hierarchy on the sphere and on {-1,1}^n.
Family: sos   Class: equality-constrained polynomial programs with known minima
Known answers (exact, no solver):
  E  min x'Ax on |x|^2 = 1, n = 3, 5 random symmetric A: min = lambda_min(A)
     (numpy eigvalsh), minimizers +-v (2 of them, lambda_min simple).
     The order-1 relaxation is exact (S-lemma / Shor relaxation is tight).
  Q  min x1^4 + x2^4 + x3^4 on |x|^2 = 1: min 1/3 at the 8 points (+-1,+-1,+-1)/sqrt3.
  M  min x'Wx on x_i^2 = 1, n = 5, 5 random symmetric W with zero diagonal
     (max-cut form): min by enumerating the 32 sign vectors; minimizers come in
     +-x pairs. Order 1 (Goemans-Williamson SDP) is a valid but loose bound in
     general; for n = 5 order 3 is exact (Laurent's bound: order ceil(n/2)).
Checks:
  * a CERTIFIED bound never exceeds the true minimum (strict: <= min + 1e-12);
    an uncertified one by at most 1e-6;
  * the bound is nondecreasing in order;
  * is_exact => bound within 1e-6 of the minimum, every extracted minimizer is
    feasible and attains it, and num_minimizers equals the true count.
"""
import itertools, time
import numpy as np
from pounce import sos_minimize


def quad(M):
    n = M.shape[0]; p = {}
    for i in range(n):
        for j in range(n):
            e = [0] * n; e[i] += 1; e[j] += 1
            p[tuple(e)] = p.get(tuple(e), 0.0) + M[i, j]
    return {k: v for k, v in p.items() if v != 0.0}


def sphere(n):
    p = {tuple(2 if k == i else 0 for k in range(n)): 1.0 for i in range(n)}
    p[(0,) * n] = -1.0; return p


def evalp(p, x):
    return sum(c * np.prod(np.power(x, e)) for e, c in p.items())


rng = np.random.default_rng(1226)
cases = []
for k in range(5):
    A = rng.normal(size=(3, 3)); A = 0.5 * (A + A.T)
    cases.append((f"E{k}", quad(A), [sphere(3)], float(np.linalg.eigvalsh(A)[0]), 2, (1, 2)))
cases.append(("Q", {(4, 0, 0): 1.0, (0, 4, 0): 1.0, (0, 0, 4): 1.0}, [sphere(3)], 1 / 3, 8, (2, 3)))
for k in range(5):
    W = rng.normal(size=(5, 5)); W = 0.5 * (W + W.T); np.fill_diagonal(W, 0.0)
    vals = [(s @ W @ s, s) for s in (np.array(v) for v in itertools.product((-1, 1), repeat=5))]
    fmin = min(v for v, _ in vals); cnt = sum(abs(v - fmin) < 1e-9 for v, _ in vals)
    eqs = [{tuple(2 if j == i else 0 for j in range(5)): 1.0, (0,) * 5: -1.0} for i in range(5)]
    cases.append((f"M{k}", quad(W), eqs, float(fmin), cnt, (1, 2, 3)))

rows, bad = [], []
for name, obj, eqs, fmin, cnt, orders in cases:
    prev = -np.inf
    for order in orders:
        t0 = time.perf_counter()
        r = sos_minimize(obj, equalities=eqs, order=order)
        t = time.perf_counter() - t0
        lb = r.lower_bound
        excess = lb - fmin
        mins_ok = None
        if r.is_exact:
            mins_ok = all(abs(evalp(obj, m) - fmin) < 1e-5 and max(abs(evalp(h, m)) for h in eqs) < 1e-5
                      for m in r.minimizers)
        row = dict(name=name, order=order, status=r.status, lb=lb, fmin=fmin, excess=excess, cert=r.certified,
                   exact=r.is_exact, nmin=r.num_minimizers, true_cnt=cnt, mins_ok=mins_ok, t=t)
        rows.append(row)
        why = []
        if r.status != "optimal": why.append("status")
        if r.certified and excess > 1e-12: why.append("certified bound above the minimum")
        if not r.certified and excess > 1e-6: why.append("bound above the minimum")
        if lb < prev - 1e-7: why.append("bound decreased with order")
        if r.is_exact and (abs(excess) > 1e-6 or not mins_ok or r.num_minimizers != cnt):
            why.append("is_exact but wrong")
        if why: bad.append((row, why))
        prev = max(prev, lb)

print(f"{'case':4} {'ord':>3} {'status':8} {'bound':>13} {'true min':>13} {'bound-min':>10} cert exact nmin/true mins_ok   t")
for r in rows:
    print(f"{r['name']:4} {r['order']:3d} {r['status']:8} {r['lb']:13.9f} {r['fmin']:13.9f} {r['excess']:10.1e} "
          f"{str(r['cert'])[0]:>4} {str(r['exact'])[0]:>5} {r['nmin']:>4}/{r['true_cnt']:<4} {str(r['mins_ok']):7} {r['t']:.2f}")
print(f"total time {sum(r['t'] for r in rows):.1f}s")
for row, why in bad:
    print("BAD:", row["name"], row["order"], why)
print("VERDICT: " + ("PASS" if not bad else f"FAIL ({len(bad)} cells)"))
