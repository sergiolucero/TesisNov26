"""Tests for progressive hedging and the VSS/EVPI driver (:mod:`stoch.pha`).

The properties pinned here are the ones the thesis argument leans on:

* the chance constraint's multiplier is inert while the consensus is feasible
  (so subproblems minimise plain cost) and active when it is not;
* one-stage PH converges to consensus --- all scenario copies agree --- and it
  *cannot beat* the direct search, because a model with no second-stage variables
  has nothing for a decomposition to exploit;
* the coupled two-stage solve is bounded above by the here-and-now value
  (``RP <= EEV``, since ``q2 = q1`` is in the search space), and
  ``VSS >= 0`` follows;
* ``EVPI`` is small and may come out slightly negative when the joint CVaR
  constraint is softer than per-scenario compliance --- the test allows a
  tolerance rather than pretending otherwise.
"""

import unittest

import numpy as np

from stoch.objective import CostConfig, cvar_and_weights
from stoch.optimize import SAAProblem, pattern_search
from stoch.pha import (_ChanceLagrangian, pha_one_stage, solve_two_stage_coupled,
                       vss_evpi)
from stoch.recourse import TwoStageProblem
from stoch.saa import evaluate_archive
from tests.helpers import tiny_archive

COST = CostConfig(rho_g=1e6, alpha=0.05)
Q_MAX, Q_MAX_TOTAL = 50.0, 200.0


def _archive(nsteps=8, n_scen=2):
    return tiny_archive(nsteps=nsteps, n_scen=n_scen)


def _direct(archive, cost=COST, n_wells=2):
    prob = SAAProblem(archive, cost, q_max=Q_MAX, Q_max=Q_MAX_TOTAL,
                      alpha=0.05, rho_g=1e6)
    best = None
    for x0 in (np.zeros(n_wells), np.full(n_wells, 12.5)):
        r = pattern_search(prob, x0, tol=1e-2, max_evals=300)
        if best is None or r.fun < best.fun:
            best = r
    return best, prob


def _saa_f(archive, q, cost=COST, alpha=0.05, rho_g=1e6):
    ev = evaluate_archive(archive, q, cost)
    cvar = cvar_and_weights(ev.G, alpha)[0]
    return float(ev.mean_J + rho_g * max(cvar, 0.0) ** 2)


class TestChanceLagrangian(unittest.TestCase):
    def test_feasible_consensus_has_no_penalty(self):
        lag = _ChanceLagrangian(alpha=0.05, rho_c=1e4)
        w, kappa = lag.update(np.array([-1.0, -2.0, -0.5]))
        self.assertLess(lag.c, 0.0)
        self.assertEqual(kappa, 0.0, "a feasible consensus must not penalise")
        self.assertAlmostEqual(float(np.sum(w)), 1.0)

    def test_infeasible_consensus_raises_the_multiplier(self):
        lag = _ChanceLagrangian(alpha=0.05, rho_c=1e4)
        _, kappa = lag.update(np.array([1.0, 2.0, 3.0]))
        self.assertGreater(kappa, 0.0)
        self.assertEqual(lag.mu, kappa, "the multiplier becomes the coefficient")
        _, kappa2 = lag.update(np.array([1.0, 2.0, 3.0]))
        self.assertGreaterEqual(kappa2, kappa, "the multiplier must not decrease")


class TestOneStagePH(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _archive()
        cls.direct, _ = _direct(cls.archive)
        cls.pha = pha_one_stage(cls.archive, COST, cls.direct.q, q_max=Q_MAX,
                                Q_max=Q_MAX_TOTAL, rho=1e3, n_iter=20,
                                sub_eval=60)

    def test_converges_to_consensus(self):
        # PH stops when the *consensus* stops moving (tol_shift = 1e-2 m3/d), so
        # the copies agree to about that tolerance -- not exactly.
        self.assertLess(self.pha.nonanticipated, 1e-2,
                        "scenario copies must agree to the stopping tolerance")
        self.assertGreaterEqual(self.pha.nit, 1)

    def test_cannot_beat_the_direct_search(self):
        f_pha = _saa_f(self.archive, self.pha.x)
        self.assertGreaterEqual(
            f_pha, self.direct.fun - 1e-3 * abs(self.direct.fun),
            "a model with no second-stage variables must not gain from a "
            "decomposition")

    def test_stays_close_to_the_direct_optimum(self):
        f_direct = self.direct.fun
        f_pha = _saa_f(self.archive, self.pha.x)
        self.assertLess(abs(f_pha - f_direct) / abs(f_direct), 0.10,
                        "PH is a parity harness: within 10% of the direct search")

    def test_reports_feasibility(self):
        ev = self.pha.extras
        self.assertIn("cvar", ev)
        self.assertIn("reliability", ev)
        self.assertGreaterEqual(ev["reliability"], 0.0)
        self.assertLessEqual(ev["reliability"], 1.0)


class TestTwoStageReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _archive()
        cls.direct, _ = _direct(cls.archive)
        cls.ts = TwoStageProblem(cls.archive, COST, t_obs_frac=0.5)
        cls.eev = _saa_f(cls.archive, cls.direct.q)
        cls.rp = solve_two_stage_coupled(cls.ts, cls.direct.q, rho_g=1e6,
                                         sweeps=1, sub_eval=30)
        cls.res = vss_evpi(cls.ts, cls.direct.q, sweeps=1, sub_eval=30,
                           perfect_eval=40)

    def test_recourse_cannot_be_worse_than_here_and_now(self):
        self.assertLessEqual(self.rp["fun"], self.eev + 1e-3 * abs(self.eev),
                             "q2 = q1 is admissible, so RP <= EEV")

    def test_vss_is_non_negative(self):
        self.assertGreaterEqual(self.res["VSS"], -1e-6 * abs(self.res["EEV"]))

    def test_evpi_is_small(self):
        self.assertLess(abs(self.res["EVPI_frac"]), 0.10,
                        "wait-and-see must not be far from recourse")

    def test_result_shape(self):
        for key in ("EEV", "RP", "WS", "VSS", "EVPI", "VSS_frac", "EVPI_frac",
                    "RP_q1", "RP_q2_mean", "RP_reliability"):
            self.assertIn(key, self.res)
        self.assertEqual(len(self.res["RP_q1"]),
                         self.archive.well_xy.shape[0])
        self.assertGreater(self.res["WS"], 0.0)


if __name__ == "__main__":
    unittest.main()
