"""gh#1271: an ``NlProblem`` evaluated from Python must never wait on the Rayon pool.

``NlProblem.hessian`` (and ``constraints`` / ``jacobian``) evaluate with the GIL
held. Above their size gates the tape walks run a ``par_iter`` on the global
Rayon pool, which is the same pool a callback batch (``solve_nlp_batch`` over
``pounce.Problem``) runs its instances on, and every callback waits for the GIL.
So a GIL holder waiting on the pool deadlocked against a pool worker waiting on
the GIL. The fix pins the Python-facing evaluators to the serial walk.

Each case runs in a subprocess because ``RAYON_NUM_THREADS`` is read once, when
the global pool starts, and because the failure mode is a hang: the timeout turns
it into a test failure instead of a stalled CI job.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("numpy")

TIMEOUT_S = 120

# Deterministic form (the issue's repro2.py): one pool thread, held inside a
# callback, while the main thread evaluates an unrelated tape large enough that
# the walks cross their size gates: 4096 rows (constraints gate 4096),
# 8192 Jacobian nonzeros (gate 4096). The Hessian's gate is shut on one thread,
# so its leg proves something only where POUNCE_NL_PARALLEL_EVAL=1 forces it.
CROSS_THREAD = textwrap.dedent(
    """
    import threading, time
    import numpy as np
    import pounce

    a, b = (pounce.NlExpr.var(i) for i in range(2))
    tape = pounce.build_nl_problem(2, a, constraints=[a * a * b] * 4096)
    ready = threading.Event()

    class Quadratic:  # never touches `tape`
        def objective(self, x):
            if not ready.is_set():
                ready.set()
                time.sleep(0.25)  # keep the pool's worker inside a callback
            return x[0] ** 2
        def gradient(self, x):
            return 2 * x
        def constraints(self, x):
            return np.empty(0)
        def jacobian(self, x):
            return np.empty(0)

    out = {}
    def solve_batch():
        problems = [pounce.Problem(n=1, m=0, problem_obj=Quadratic(), lb=[-2.0],
                                   ub=[2.0], cl=[], cu=[]) for _ in range(2)]
        res = pounce.solve_nlp_batch(problems, x0s=[[1.0], [1.0]],
                                     options={"print_level": 0}, parallel=PARALLEL)
        out["statuses"] = [info["status"] for _, info in res]

    worker = threading.Thread(target=solve_batch)
    worker.start()
    assert ready.wait(30)
    # The walk under test goes first, while the pool's worker is still held:
    # before the fix it deadlocked there, so each walk is its own leg.
    calls = {
        "constraints": lambda: tape.constraints([1.0, 1.0]),
        "jacobian": lambda: tape.jacobian([1.0, 1.0]),
        "hessian": lambda: tape.hessian([1.0, 1.0], lam=np.ones(4096)),
    }
    first = calls.pop(WALK)()
    vals = {WALK: first, **{k: f() for k, f in calls.items()}}
    worker.join()
    assert list(vals["hessian"]) == [8192.0, 8192.0], list(vals["hessian"])
    assert len(vals["constraints"]) == 4096 and len(vals["jacobian"]) == 8192
    assert out["statuses"] == [0, 0], out
    print("OK")
    """
)

# Nested form (the issue's repro.py, fewer rounds): callbacks running on pool
# workers evaluate their own tape, whose parallel walks are forced on.
NESTED = textwrap.dedent(
    """
    import numpy as np
    import pounce

    N, M, BATCH, ROUNDS = 8, 256, 16, 25

    def make_tape():
        x = [pounce.NlExpr.var(i) for i in range(N)]
        obj = x[0] * x[0]
        for i in range(1, N):
            obj = obj + (x[i] - 0.1 * i) * (x[i] - 0.1 * i)
        def cube_of_sum():
            s = x[0]
            for v in x[1:]:
                s = s + v
            return s * s * s
        return pounce.build_nl_problem(N, obj, constraints=[cube_of_sum() for _ in range(M)])

    class Callbacks:
        def __init__(self, t):
            self.t = t
        def objective(self, x):
            return self.t.objective(x)
        def gradient(self, x):
            return self.t.gradient(x)
        def constraints(self, x):
            return self.t.constraints(x)
        def jacobian(self, x):
            return self.t.jacobian(x)
        def jacobianstructure(self):
            return self.t.jacobianstructure()
        def hessianstructure(self):
            return self.t.hessianstructure()
        def hessian(self, x, lagrange, obj_factor):
            return self.t.hessian(x, lam=lagrange, obj_factor=obj_factor)

    tapes = [make_tape() for _ in range(BATCH)]
    rng = np.random.default_rng(0)
    for r in range(ROUNDS):
        problems = [pounce.Problem(n=N, m=M, problem_obj=Callbacks(t), lb=[-3.0] * N,
                                   ub=[3.0] * N, cl=[-1e20] * M, cu=[100.0] * M)
                    for t in tapes]
        x0s = [rng.uniform(-2.0, 2.0, size=N) for _ in tapes]
        res = pounce.solve_nlp_batch(problems, x0s=x0s, options={"print_level": 0})
        statuses = {info["status"] for _, info in res}
        assert statuses == {0}, (r, statuses)
    print("OK")
    """
)


def _run(script, prelude="", **env):
    full_env = dict(os.environ)
    full_env.pop("POUNCE_NL_PARALLEL_EVAL", None)
    full_env.update(env)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", prelude + script],
            env=full_env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"deadlocked (no exit in {TIMEOUT_S} s) with env {env}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("OK"), proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "env",
    [
        {"RAYON_NUM_THREADS": "1"},
        # The override that forces the parallel walks must not reopen the
        # deadlock: the serial pin outranks it.
        {"RAYON_NUM_THREADS": "1", "POUNCE_NL_PARALLEL_EVAL": "1"},
    ],
    ids=["default-gate", "forced-parallel"],
)
@pytest.mark.parametrize("walk", ["constraints", "jacobian", "hessian"])
def test_python_eval_while_callback_batch_holds_pool(env, walk):
    _run(CROSS_THREAD, prelude=f"WALK = {walk!r}\nPARALLEL = True\n", **env)


@pytest.mark.parametrize("walk", ["constraints", "jacobian", "hessian"])
def test_python_eval_during_sequential_callback_batch(walk):
    # A `parallel=False` batch runs its instances on the calling thread, so it
    # does not raise the in-flight count and the evaluation here takes the
    # parallel walk. That must still not deadlock: no pool worker is waiting
    # for the GIL.
    _run(CROSS_THREAD, prelude=f"WALK = {walk!r}\nPARALLEL = False\n",
         RAYON_NUM_THREADS="1", POUNCE_NL_PARALLEL_EVAL="1")


@pytest.mark.parametrize("threads", ["3", "4"])
def test_callback_batch_evaluating_parallel_sized_tapes(threads):
    _run(NESTED, RAYON_NUM_THREADS=threads, POUNCE_NL_PARALLEL_EVAL="1")
