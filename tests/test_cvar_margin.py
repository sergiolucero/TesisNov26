"""The CVaR margin knob on the 3D SAA problem.

Historically the penalty acted on ``max(CVaR_G, 0)``, so the search stopped
*exactly* on the sample constraint.  That is where a sample-average estimate is
optimistic by construction: the 2001 twin put its train CVaR at +0.070 mg/L and
its held-out CVaR at +1.41, which is the whole SAA-overfitting story.  The knob
``g_margin`` penalises ``(CVaR_G + margin)`` instead, asking the *sample* to
clear the limit with room to spare.

These tests pin three things: the default is a no-op (so every run made before
the knob existed is reproduced bit for bit), a positive margin starts charging
before the sample constraint is touched, and the numpy and torch objectives
agree, because the two implementations are separate code.

Conventions used here (they are easy to get backwards, so they are asserted):
``G`` is mg/L over the limit (positive = violation) and ``H`` is metres of head
margin (positive = sustainable), so the head penalty reads ``cvar(-H)``.
``cvar(x, 0.05)`` on 200 scenarios is the mean of the 10 largest entries.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import full3D_colab_run as f3  # noqa: E402

M = 200          # scenarios per evaluation
K = 10           # alpha * M, i.e. the entries the CVaR actually averages
J0 = 500.0
RHO = 1.0e6


class _Ev:
    """Stand-in for SAAEvaluation3D: only what the objective reads."""

    def __init__(self, G, H, J):
        self.G = np.asarray(G, dtype=float)
        self.H = np.asarray(H, dtype=float)
        self.mean_J = float(J)


class _Archive:
    """Stand-in archive: returns a fixed evaluation regardless of q."""

    def __init__(self, G, H, J):
        self.n_wells = 2
        self._ev = _Ev(G, H, J)
        self.seen = []

    def krylov_hint(self) -> str:
        return ""

    def evaluate(self, q, cost, keep=False):
        self.seen.append(np.asarray(q, dtype=float).copy())
        return self._ev

    def evaluate_many(self, Q, cost, keep=False):
        import torch

        n = np.atleast_2d(np.asarray(Q, dtype=float)).shape[0]
        return _TorchEv(self._ev, n)


class _TorchEv:
    """Batched stand-in; tiles the fixed evaluation ``n`` times."""

    def __init__(self, ev, n):
        import torch

        self.G = torch.tensor(np.tile(ev.G, (n, 1)))
        self.H = torch.tensor(np.tile(ev.H, (n, 1)))
        self.mean_J = torch.full((n,), ev.mean_J, dtype=torch.float64)


def _fields(cvar_g, cvar_h=0.0):
    """Scenario arrays whose CVaRs are exactly ``cvar_g`` and ``cvar_h`` mg/L.

    ``cvar_g`` is the concentration overshoot; ``cvar_h`` the head shortfall
    (so the H array carries ``-cvar_h`` in its worst ``K`` entries).
    """
    G = np.full(M, -9.0)
    G[-K:] = cvar_g
    H = np.full(M, 99.0)
    H[-K:] = -cvar_h
    return G, H


def _numpy_problem(cvar_g, cvar_h=0.0, margin=0.0):
    G, H = _fields(cvar_g, cvar_h)
    return f3.SAAProblem3D(_Archive(G, H, J0), cost=None, rho_g=RHO,
                           rho_h=RHO, g_margin=margin)


def _torch_problem(cvar_g, cvar_h=0.0, margin=0.0):
    G, H = _fields(cvar_g, cvar_h)
    return f3.SAAProblemTorch3D(_Archive(G, H, J0), cost=None, rho_g=RHO,
                                rho_h=RHO, g_margin=margin)


def _expected(cvar_g, margin, cvar_h=0.0):
    return (J0 + RHO * max(cvar_g + margin, 0.0) ** 2
            + RHO * max(cvar_h, 0.0) ** 2)


class TestFixtureConventions(unittest.TestCase):
    """If these break, every assertion below is measuring the wrong thing."""

    def test_cvar_reads_the_worst_k_entries(self):
        G, _ = _fields(0.75)
        self.assertAlmostEqual(f3.cvar(G, 0.05), 0.75, places=12)
        self.assertAlmostEqual(f3.cvar(np.full(M, -9.0), 0.05), -9.0, places=12)

    def test_head_sign_is_positive_is_compliant(self):
        _, H = _fields(0.0, cvar_h=-3.0)           # a 3 m surplus, not a shortfall
        self.assertAlmostEqual(f3.cvar(-H, 0.01), -3.0, places=12)
        _, H2 = _fields(0.0, cvar_h=2.0)
        self.assertAlmostEqual(f3.cvar(-H2, 0.01), 2.0, places=12)


class TestMarginDefaultIsANoOp(unittest.TestCase):
    def test_every_preset_defaults_to_zero(self):
        for preset in f3.PRESETS:
            cfg = f3.build_config(preset, {})
            self.assertIn("g_margin", cfg, preset)
            self.assertEqual(cfg["g_margin"], 0.0, preset)

    def test_violating_sample_matches_the_historic_formula(self):
        f = _numpy_problem(cvar_g=0.5).objective(np.zeros(2))
        self.assertAlmostEqual(f, _expected(0.5, 0.0), places=6)
        self.assertAlmostEqual(f, J0 + RHO * 0.25, places=6)

    def test_feasible_sample_is_free_at_margin_zero(self):
        f = _numpy_problem(cvar_g=-0.5).objective(np.zeros(2))
        self.assertAlmostEqual(f, J0, places=6)


class TestMarginChargesBeforeTheConstraint(unittest.TestCase):
    def test_inside_the_margin_but_feasible_is_penalised(self):
        free = _numpy_problem(cvar_g=-0.5, margin=0.0).objective(np.zeros(2))
        paid = _numpy_problem(cvar_g=-0.5, margin=1.0).objective(np.zeros(2))
        self.assertAlmostEqual(free, J0, places=6)
        self.assertAlmostEqual(paid, J0 + RHO * 0.25, places=6)

    def test_beyond_the_margin_is_free(self):
        f = _numpy_problem(cvar_g=-2.0, margin=1.0).objective(np.zeros(2))
        self.assertAlmostEqual(f, J0, places=6)

    def test_exactly_on_the_margin_is_free(self):
        f = _numpy_problem(cvar_g=-1.0, margin=1.0).objective(np.zeros(2))
        self.assertAlmostEqual(f, J0, places=6)

    def test_penalty_is_monotone_in_the_requirement(self):
        vals = [_numpy_problem(cvar_g=-0.5, margin=m).objective(np.zeros(2))
                for m in (0.0, 0.25, 0.5, 1.0)]
        self.assertEqual(vals, sorted(vals))
        self.assertLess(vals[0], vals[-1])

    def test_margin_does_not_touch_the_head_penalty(self):
        f = _numpy_problem(cvar_g=-0.5, cvar_h=2.0, margin=1.0) \
            .objective(np.zeros(2))
        self.assertAlmostEqual(f, _expected(-0.5, 1.0, 2.0), places=6)
        self.assertAlmostEqual(f, J0 + RHO * 0.25 + RHO * 4.0, places=6)


class TestBothBackendsAgree(unittest.TestCase):
    def test_numpy_and_torch_charge_the_same(self):
        for margin in (0.0, 0.5, 1.0):
            for cvar_g in (-2.0, -1.0, -0.5, 0.5):
                with self.subTest(margin=margin, cvar_g=cvar_g):
                    a = _numpy_problem(cvar_g, margin=margin).objective(np.zeros(2))
                    b = _torch_problem(cvar_g, margin=margin).objective(np.zeros(2))
                    self.assertAlmostEqual(a, b, places=6)


class TestCliKnob(unittest.TestCase):
    def test_flag_is_documented(self):
        out = subprocess.run([sys.executable, str(ROOT / "full3D_colab_run.py"),
                              "--help"], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("--cvar-margin", out.stdout)

    def test_detached_driver_forwards_it(self):
        """Without this the margin run would be silently margin-less."""
        src = (ROOT / "SCRIPTS" / "run_detached_colab.py").read_text(encoding="utf-8")
        self.assertIn('"--cvar-margin"', src)
        self.assertIn("args.cvarmargin", src)


if __name__ == "__main__":
    unittest.main()
