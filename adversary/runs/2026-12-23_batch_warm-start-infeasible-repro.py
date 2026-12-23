import numpy as np, pounce, sys
print(pounce.__version__)
c = np.array([0., 0, -1]); G = np.array([[-1., -1, 0], [1, 1, 0]]); h = np.array([-2., 1])
kw = dict(c=c, G=G, h=h, lb=np.zeros(3))
r0 = pounce.solve_qp(**kw)
print("cold:", r0.status, "x=", r0.x)
for lab, ws in (("own result", r0),
                ("x only = cold x", {"x": np.asarray(r0.x)}),
                ("x = ones", {"x": np.ones(3)}),
                ("x = [1,1,0]", {"x": np.array([1., 1, 0])}),
                ("x = [0.5,0.5,100]", {"x": np.array([.5, .5, 100.])})):
    for meth in ("ipm", "active-set"):
        try:
            r = pounce.solve_qp(**kw, warm_start=ws, method=meth)
            print(f"warm {lab:<20} {meth:<10}: {r.status} cert={r.certificate and r.certificate['kind']}")
        except Exception as e:
            print(f"warm {lab:<20} {meth:<10}: raise {e!r}"[:160])
