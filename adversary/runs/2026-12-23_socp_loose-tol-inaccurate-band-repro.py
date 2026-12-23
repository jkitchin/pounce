import numpy as np, pounce
print(pounce.__version__)
G = np.array([[1.0, 0], [0, 0], [-1, 0], [0, -1]]); h = np.array([-2.0, 1, 0, 0])
for tol in (1e-1, 3e-2, 1e-2, 1e-3, 1e-4):
    for mi in (1, 2, 3):
        r = pounce.solve_socp(c=np.zeros(2), G=G, h=h, cones=[("nonneg", 1), ("soc", 3)], tol=tol, max_iter=mi)
        x = np.asarray(r.x) if r.x is not None else None
        viol = None if x is None else (max(0, 2 - x[0]), max(0, np.linalg.norm(x) - 1))
        print(f"tol={tol:g} max_iter={mi}: {r.status:<20} success={r.success} iters={getattr(r,'iters',None)} x={x} viol={viol} kkt={getattr(r,'kkt',None) if hasattr(r,'kkt') else ''}")
# also an LP analogue: x >= 2, x <= 1
for tol in (1e-1, 1e-2):
    r = pounce.solve_qp(c=np.zeros(1), G=np.array([[-1.0], [1.0]]), h=np.array([-2.0, 1.0]), tol=tol, max_iter=1)
    print("LP", tol, r.status, r.x)
