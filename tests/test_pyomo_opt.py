"""Tests for the Pyomo surrogate optimizer (no simulator, no GPU).

The value of these tests is that they check the *formulation*: the linear
program must find the cheapest compliant rate vector of the surrogate it is
given, must report a least-violation point when the surrogate cannot comply, and
the CVaR term must be the Rockafellar-Uryasev expression rather than a plain
average.  A surrogate optimizer that is subtly wrong about its own LP is
indistinguishable from one whose physics is wrong, and the second is the
interesting failure.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str):
    path = ROOT / "SCRIPTS" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


po = _load("pyomo_opt")


class _Cost:
    """The subset of CostConfig3D the surrogate uses."""

    def __init__(self, creg=1.0, c_e=1.0, c_w=1.0, dt=36.5):
        self.creg = creg
        self.c_e = c_e
        self.c_w = c_w


def _problem(base_c=2.0, slopes=(-0.1, -0.05), n_scen=4, nt=2, resid=0.0):
    """Synthetic surrogate: one compliance cell, `len(slopes)` wells."""
    nw = len(slopes)
    C = np.full((n_scen, nt, 1), base_c)
    sC = np.zeros((n_scen, nt, 1, nw))
    for i, s in enumerate(slopes):
        sC[..., i] = s
    W = np.full((n_scen, nt, nw), 0.01)      # low well concentration: cheap to treat
    base = {"q": np.zeros(nw), "C": C, "W": W,
            "res": np.full(n_scen, resid),
            "J": np.zeros(n_scen), "G": np.zeros(n_scen),
            "mean_J": 0.0, "cvar": 0.0, "rel": 0.0}
    lin = {"sC": sC, "sR": np.zeros((n_scen, nw))}
    return base, lin


class PyomoDoesNotBreakReflection(unittest.TestCase):
    """pyomo's ModuleUnavailable stubs must not swallow dunder probes.

    unittest's assertWarns walks sys.modules doing
    getattr(mod, "__warningregistry__", None); a pyomo stub that raises
    DeferredImportError there fails unrelated tests process-wide.
    """

    def test_assert_warns_still_works_after_importing_pyomo(self):
        import warnings
        with self.assertWarns(RuntimeWarning):
            warnings.warn("probe", RuntimeWarning)

    def test_shim_is_idempotent(self):
        self.assertFalse(po._tame_pyomo_getattr(),
                         "second application should report no change")
        from pyomo.common import dependencies as deps
        self.assertIn("__warningregistry__",
                      deps.ModuleUnavailable._getattr_raises_attributeerror)


class Statistics(unittest.TestCase):
    def test_cvar_is_the_mean_of_the_worst_fraction(self):
        v = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(po.cvar(v, 0.25), 3.0)          # one tail draw
        self.assertAlmostEqual(po.cvar(v, 0.5), 2.5)           # two tail draws
        self.assertAlmostEqual(po.cvar(v, 1.0), 1.5)           # everything

    def test_cvar_fractional_tail_interpolates(self):
        # alpha*M = 0.8*... use alpha*M = 1.5 -> one whole + half of the next
        v = np.array([0.0, 10.0])
        self.assertAlmostEqual(po.cvar(v, 0.75), (10.0 + 0.5 * 0.0) / 1.5)

    def test_wilson_matches_certify_policy(self):
        pc = _load("certify_policy")
        for k, n in ((123, 128), (1991, 2048), (10, 10), (0, 10)):
            self.assertAlmostEqual(po.wilson(k, n)[0], pc.wilson(k, n)[0], places=12)
            self.assertAlmostEqual(po.wilson(k, n)[1], pc.wilson(k, n)[1], places=12)


class LinearProgram(unittest.TestCase):
    def test_cheapest_compliant_well_wins(self):
        base, lin = _problem()
        q, info = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                     q_max=50.0, Q_max=200.0, alpha=0.05,
                                     tr=50.0, margin=0.0)
        self.assertIn("optimal", info["status"].lower())
        # need sum_i slope_i q_i >= 1.0 ; well 0 needs 10, well 1 needs 20
        self.assertAlmostEqual(q[0], 10.0, places=4)
        self.assertAlmostEqual(q[1], 0.0, places=4)
        self.assertAlmostEqual(info["pred_slack"], 0.0, places=4)

    def test_capacity_binds_and_wells_split(self):
        base, lin = _problem(slopes=(-0.05, -0.05))
        q, info = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                     q_max=10.0, Q_max=200.0, alpha=0.05,
                                     tr=50.0, margin=0.0)
        self.assertAlmostEqual(q.sum(), 20.0, places=3,
                               msg="each well caps at 10, so 20 is the minimum")
        self.assertLessEqual(q.max(), 10.0 + 1e-6)

    def test_impossible_surrogate_returns_least_violation(self):
        base, lin = _problem(slopes=(0.0, 0.0))     # pumping does not help
        q, info = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                     q_max=50.0, Q_max=200.0, alpha=0.05,
                                     tr=50.0, margin=0.0)
        self.assertIn("optimal", info["status"].lower())
        self.assertGreater(info["pred_slack"], 0.5)   # 2.0 - 1.0 = 1.0 left over
        self.assertAlmostEqual(q.sum(), 0.0, places=4,
                               msg="pumping cannot help, so do not pay for it")

    def test_trust_region_is_respected(self):
        base, lin = _problem(slopes=(-0.1, -0.1))
        q, _ = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                  q_max=50.0, Q_max=200.0, alpha=0.05,
                                  tr=3.0, margin=0.0)
        self.assertLessEqual(q.max(), 3.0 + 1e-6)

    def test_margin_makes_the_lp_more_conservative(self):
        base, lin = _problem()
        q0, _ = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                   q_max=50.0, Q_max=200.0, alpha=0.05,
                                   tr=50.0, margin=0.0)
        q1, _ = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                   q_max=50.0, Q_max=200.0, alpha=0.05,
                                   tr=50.0, margin=0.25)
        self.assertGreater(q1.sum(), q0.sum(),
                           "the safety margin buys more pumping")

    def test_mip_opens_only_the_wells_it_uses(self):
        base, lin = _problem(slopes=(-0.05, -0.05))
        q, info = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                     q_max=10.0, Q_max=200.0, alpha=0.05,
                                     tr=50.0, margin=0.0, mip=True)
        self.assertIn("optimal", info["status"].lower())
        self.assertAlmostEqual(q.sum(), 20.0, places=3)
        self.assertEqual(info["active"], 2, "both wells are needed at 10 each")

    def test_one_well_is_enough_when_the_cap_allows(self):
        base, lin = _problem(slopes=(-0.1, -0.1))
        q, info = po.solve_surrogate(base, lin, _Cost(), dt=36.5, T=3650.0,
                                     q_max=50.0, Q_max=200.0, alpha=0.05,
                                     tr=50.0, margin=0.0, mip=True)
        self.assertAlmostEqual(q.sum(), 10.0, places=3)
        self.assertEqual(info["active"], 1, "one well at 10 is enough; do not open two")


class _StubProbe:
    """A fake Probe: CVaR falls with the scale factor, cost rises with it."""

    def __init__(self):
        self.calls = 0

    def snapshot(self, q):
        self.calls += 1
        lam = float(np.sum(q))
        return {"q": np.asarray(q, dtype=float), "cvar": 0.5 - lam,
                "mean_J": 100.0 * lam, "rel": 0.0, "J": np.zeros(1),
                "C": np.zeros((1, 1, 1)), "W": np.zeros((1, 1, 1)),
                "res": np.zeros(1), "G": np.zeros(1), "treat": np.zeros(1)}


class Polish(unittest.TestCase):
    def test_scales_down_to_the_compliance_boundary(self):
        probe = _StubProbe()
        q, snap, used = po.polish(probe, None, np.array([1.0, 0.0]), 0.05,
                                  evals_cap=14)
        self.assertIsNotNone(q)
        # feasible (cvar <= 0) iff sum(q) >= 0.5, and cost rises with the scale,
        # so the cheapest compliant point is exactly 0.5
        self.assertAlmostEqual(q.sum(), 0.5, delta=0.03)
        self.assertGreater(used, 1)

    def test_zero_pumping_returns_nothing(self):
        q, snap, used = po.polish(_StubProbe(), None, np.zeros(2), 0.05)
        self.assertIsNone(q)
        self.assertEqual(used, 0)


if __name__ == "__main__":
    unittest.main()
