"""Finite-difference check of the lifted Ipopt formulations' derivatives.

A wrong derivative here would handicap Ipopt silently, so this runs before
any comparison. Exits non-zero on a mismatch, and on zero comparisons.

    python -m startup_column.selftest
"""

from __future__ import annotations

import sys

import numpy as np

from pounce.examples import startup_column as sc

from .ipopt_forms import Lifted


def _central(f, z, j):
    h = 1e-6 * max(1.0, abs(z[j]))
    e = np.zeros_like(z)
    e[j] = h
    return (f(z + e) - f(z - e)) / (2 * h)


def main() -> int:
    tr = sc.transcribe(sc.Column(), 2, 2.0, stages=(1, 1), q_fixed=sc.Q_REF, reflux=(0.0, 1.0),
                       product_weight=1.0, purity=0.78)  # fmt: skip
    rng = np.random.default_rng(0)
    x = 0.5 * (tr.lb + np.minimum(tr.ub, tr.lb + 1.0))
    x[tr.n_elements : 2 * tr.n_elements] = 1.0
    x *= 1.0 + 0.1 * rng.random(x.size)
    x = np.clip(x, tr.lb, tr.ub)
    checks = 0
    n0, m0 = tr.n, tr.m
    r0, c0 = tr.jacobianstructure()
    h0r, h0c = tr.hessianstructure()

    def embed(rows, cols, vals, shape):
        out = np.zeros(shape)
        np.add.at(out, (rows, cols), vals)
        return out

    for mode, param in (("ncp", 0.0), ("reg", 1e-3), ("pen", 10.0)):
        nlp = Lifted(tr, mode, param)
        z = nlp.lift(x) + 0.01 * rng.random(nlp.n)
        jr, jc = nlp.jacobianstructure()
        hr, hc = nlp.hessianstructure()
        assert np.all(np.asarray(hr) >= np.asarray(hc)), f"{mode}: hessian not lower triangular"

        # Only what the lifting adds is checked against finite differences:
        # the lifted functions minus the transcription's own, which leaves the
        # slack and bilinear terms (exact under central differences). The
        # transcription's derivatives are tested in test_startup_column.py.
        def added_c(zz):
            out = nlp.constraints(zz)
            out[:m0] -= tr.constraints(zz[:n0])
            return out

        def added_f(zz):
            return nlp.objective(zz) - float(tr.objective(zz[:n0]))

        def J_added(zz):
            return (embed(jr, jc, nlp.jacobian(zz), (nlp.m, nlp.n))
                    - embed(r0, c0, tr.jacobian(zz[:n0]), (nlp.m, nlp.n)))  # fmt: skip

        lam = rng.standard_normal(nlp.m)

        def H_added(zz):
            H = embed(hr, hc, nlp.hessian(zz, lam, 0.7), (nlp.n, nlp.n))
            H -= embed(h0r, h0c, tr.hessian(zz[:n0], lam[:m0], 0.7), (nlp.n, nlp.n))
            return H + np.tril(H, -1).T

        def grad_lag_added(zz):
            g = nlp.gradient(zz)
            g[:n0] -= tr.gradient(zz[:n0])
            return 0.7 * g + J_added(zz).T @ lam

        fd = np.stack([_central(added_c, z, j) for j in range(nlp.n)], axis=1)
        assert np.allclose(J_added(z), fd, rtol=1e-8, atol=1e-8), f"{mode}: jacobian"
        g = nlp.gradient(z)
        g[:n0] -= tr.gradient(z[:n0])
        g_fd = np.array([_central(added_f, z, j) for j in range(nlp.n)])
        assert np.allclose(g, g_fd, rtol=1e-8, atol=1e-8), f"{mode}: gradient"
        H_fd = np.stack([_central(grad_lag_added, z, j) for j in range(nlp.n)], axis=1)
        assert np.allclose(H_added(z), 0.5 * (H_fd + H_fd.T), rtol=1e-8, atol=1e-8), f"{mode}: hessian"
        # The transcription's own block passes through unchanged.
        J = embed(jr, jc, nlp.jacobian(z), (nlp.m, nlp.n))
        J0 = embed(r0, c0, tr.jacobian(z[:n0]), (m0, n0))
        assert np.array_equal(J[:m0, :n0], J0), f"{mode}: original block altered"
        checks += 4
        print(f"{mode}: added jacobian, gradient, hessian terms match finite differences; "
              f"original block unchanged (n={nlp.n}, m={nlp.m})")
    print(f"checks executed: {checks}")
    return 0 if checks == 12 else 1


if __name__ == "__main__":
    sys.exit(main())
