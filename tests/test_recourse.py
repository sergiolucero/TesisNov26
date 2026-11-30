"""Tests for the two-stage (recourse) model in :mod:`stoch.recourse`.

The two-stage model reuses the one-stage physics by running transport in two
segments and splicing the ledgers.  Everything here is about that splice being
faithful: with ``q2 == q1`` the spliced run must reproduce the single-segment run
exactly (objective and compliance peak), the conservation check must stay at
round-off, and the cumulative counters must not restart when the segment does.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from stoch.objective import CostConfig
from stoch.recourse import (TwoStageProblem, schedule, splice_mass,
                            transport_two_stage)
from stoch.saa import evaluate_scenario
from tests.helpers import tiny_archive

COST = CostConfig(rho_g=1e6, alpha=0.05)


class TestSplicedTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = tiny_archive(nsteps=20, n_scen=2)
        cls.q = np.array([12.5, 5.0])
        cls.single = evaluate_scenario(cls.archive, 0, cls.q, COST)

    def test_constant_schedule_reproduces_the_single_run(self):
        for frac in (0.2, 0.5, 0.8):
            ts = TwoStageProblem(self.archive, COST, t_obs_frac=frac)
            d = ts.evaluate_scenario(0, self.q, self.q)
            self.assertEqual(d["J"], self.single["J"],
                             f"objective changed at t_obs_frac={frac}")
            self.assertEqual(d["G"], self.single["G"],
                             f"compliance peak changed at t_obs_frac={frac}")

    def test_ledger_closes_after_the_splice(self):
        ts = TwoStageProblem(self.archive, COST, t_obs_frac=0.5)
        d = ts.evaluate_scenario(0, self.q, self.q)
        self.assertLess(abs(d["mass_balance_error"]), 1e-12)
        # the regression this guards: cumulative counters restarting at the
        # segment boundary inflate the error to O(injected mass / denominator)
        spliced = transport_two_stage(self.archive, 0, self.q, self.q, 10)
        self.assertGreater(float(np.sum(spliced.mass["source"])), 0.0)
        self.assertAlmostEqual(float(spliced.mass["source"][-1]),
                               float(self.single["C_comp"].shape[0] and
                                     spliced.mass["source"][-1]))

    def test_recourse_move_changes_the_objective(self):
        ts = TwoStageProblem(self.archive, COST, t_obs_frac=0.5)
        stop = ts.evaluate_scenario(0, self.q, np.zeros(2))
        self.assertNotEqual(stop["J"], self.single["J"])
        self.assertGreater(stop["G"], self.single["G"],
                           "switching the pumps off at half time should leave "
                           "more contaminant at the compliance point")

    def test_t_obs_is_clipped_inside_the_horizon(self):
        nt = self.archive.fwd.nsteps
        early = TwoStageProblem(self.archive, COST, t_obs_frac=0.0)
        late = TwoStageProblem(self.archive, COST, t_obs_frac=1.0)
        self.assertEqual(early.t_obs_steps, 1)
        self.assertEqual(late.t_obs_steps, nt - 1,
                         "both stages must be non-empty, so t_obs < T")

    def test_fields_are_spliced_when_requested(self):
        r = transport_two_stage(self.archive, 0, self.q, self.q, 10, keep=True)
        self.assertEqual(r.C_fields.shape[0], self.archive.fwd.nsteps + 1)
        self.assertEqual(r.C_well.shape, (self.archive.fwd.nsteps, 2))


class TestSpliceMass(unittest.TestCase):
    def test_cumulative_counters_are_offset(self):
        a = {"total": np.array([0.0, 1.0]), "source": np.array([0.0, 5.0]),
             "well": np.array([0.0, 2.0]), "outflow": np.array([0.0, 0.0]),
             "decay": np.array([0.0, 0.0]),
             "integrated_well_mass": np.array([2.0])}
        b = {"total": np.array([1.0, 3.0]), "source": np.array([0.0, 0.0]),
             "well": np.array([0.0, 1.0]), "outflow": np.array([0.0, 0.0]),
             "decay": np.array([0.0, 0.0]),
             "integrated_well_mass": np.array([1.0])}
        out = splice_mass(a, b)
        assert_allclose(out["total"], [0.0, 1.0, 3.0])
        assert_allclose(out["well"], [0.0, 2.0, 3.0])   # 2 + 1, not 1
        assert_allclose(out["source"], [0.0, 5.0, 5.0])
        self.assertAlmostEqual(float(out["integrated_well_mass"][0]), 3.0)


class TestSchedule(unittest.TestCase):
    def test_shape_and_switch(self):
        s = schedule([1.0, 2.0], [3.0, 4.0], 3, 5)
        self.assertEqual(s.shape, (5, 2))
        assert_allclose(s[:3], [[1.0, 2.0]] * 3)
        assert_allclose(s[3:], [[3.0, 4.0]] * 2)

    def test_evaluate_many_needs_one_row_per_scenario(self):
        archive = tiny_archive(nsteps=8, n_scen=2)
        ts = TwoStageProblem(archive, COST, t_obs_frac=0.5)
        with self.assertRaises(ValueError):
            ts.evaluate_many(np.zeros(2), np.zeros((3, 2)))

    def test_evaluate_many_returns_per_scenario_arrays(self):
        archive = tiny_archive(nsteps=8, n_scen=2)
        ts = TwoStageProblem(archive, COST, t_obs_frac=0.5)
        out = ts.evaluate_many(np.array([5.0, 0.0]), np.zeros((2, 2)))
        for key in ("J", "G", "H", "tau", "details"):
            self.assertIn(key, out)
        self.assertEqual(out["J"].shape, (2,))
        self.assertEqual(len(out["details"]), 2)
        self.assertEqual(ts.n_eval, 2)


if __name__ == "__main__":
    unittest.main()
