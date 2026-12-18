"""gh#1381: the gh#797 negative-curvature escape honours ``max_wall_time``.

The escape runs after the convergence test has passed. It evaluates the
Hessian at the converged point, factors a shifted KKT matrix, runs up to
twenty back-solves, then evaluates trial points along the direction it
found. The factorization ladder checked the deadline, but the back-solves
and the trial evaluations did not. On a 107k-variable model the back-solves
alone ran 2 s past an expired cap.

Here the cap passes inside the escape's first trial evaluation: the
objective callback stalls past it the first time it is asked about a point
away from the origin. The origin is the converged point, and the solve
never leaves it until the escape does. After the stall, the fixed solver
evaluates nothing more away from the origin and returns the origin under
the certificate it earned. Calls at the origin are the end-of-solve report,
which a run with the escape off makes too. Before the fix, the escape
evaluated the opposite-sign trial at (-1, 1) and went on iterating past
the cap.
"""

import time

import numpy as np
import pytest

pounce = pytest.importorskip("pounce")

CAP = 1.0  # seconds; the solve itself takes milliseconds
STALL = 1.5  # past the cap


class Bistable:
    """The origin is a stationary local maximum, so the escape engages there."""

    def __init__(self, stall=False):
        self.stall = stall
        self.calls_after_stall = []
        self.stalled = False

    def _note(self, name, x):
        if self.stalled:
            self.calls_after_stall.append((name, tuple(float(v) for v in x)))

    def objective(self, x):
        self._note("objective", x)
        if self.stall and not self.stalled and np.max(np.abs(x)) > 0.5:
            time.sleep(STALL)
            self.stalled = True
        return (x[0] ** 2 - 1) ** 2 + (x[1] ** 2 - 1) ** 2 + 0.4 * x[0] * x[1]

    def gradient(self, x):
        self._note("gradient", x)
        return np.array(
            [4 * x[0] * (x[0] ** 2 - 1) + 0.4 * x[1], 4 * x[1] * (x[1] ** 2 - 1) + 0.4 * x[0]]
        )

    def hessianstructure(self):
        return (np.array([0, 1, 1]), np.array([0, 0, 1]))

    def hessian(self, x, lam, of):
        self._note("hessian", x)
        return of * np.array([12 * x[0] ** 2 - 4, 0.4, 12 * x[1] ** 2 - 4])


def _solve(model, **opts):
    p = pounce.Problem(n=2, m=0, problem_obj=model, lb=[-2, -2], ub=[2, 2], cl=[], cu=[])
    p.add_option("print_level", 0)
    for k, v in opts.items():
        p.add_option(k, v)
    return p.solve(x0=np.zeros(2))


def test_the_escape_does_no_work_once_the_cap_has_passed():
    # Precondition: with no cap, the escape engages and leaves the maximum,
    # and its first evaluation away from the origin is a trial step. Without
    # this, a model on which the escape declined would pass the assertions
    # below whether or not the escape checked the deadline.
    free = Bistable(stall=True)
    x_free, _ = _solve(free)
    assert not np.allclose(x_free, 0.0, atol=1e-3)
    assert free.stalled
    assert any(c[0] == "objective" and c[1][0] < -0.5 for c in free.calls_after_stall), (
        "the escape should try the opposite sign after the first trial"
    )

    # The same stall, now past the cap.
    capped = Bistable(stall=True)
    t0 = time.perf_counter()
    x, info = _solve(capped, max_wall_time=CAP)
    elapsed = time.perf_counter() - t0
    assert capped.stalled, "the stall must land on the escape's first trial"
    elsewhere = [c for c in capped.calls_after_stall if not np.allclose(c[1], 0.0, atol=1e-6)]
    assert elsewhere == [], f"the escape kept working past max_wall_time: {elsewhere}"
    # The converged point is returned, under the status it earned.
    assert np.allclose(x, 0.0, atol=1e-6)
    assert info["status"] == 0, info["status_msg"]
    assert elapsed < CAP + STALL + 0.5
