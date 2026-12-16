"""The FNO surrogate of stage O-5: data path, operator, and the cost interface.

Two things are worth testing separately, and one of them is easy to get wrong.

The *operator* is the part that can be judged by its errors, and those are
reported by the runner rather than asserted here -- a test that pins a neural
network's accuracy is a test that fails whenever the seed changes.

The *interface* is the part that must be exact: the surrogate is only a
replacement for the PDE if the records it produces feed the unchanged cost model
in :mod:`stoch.objective` and come out with the same numbers.  So the test that
matters re-runs the cost model on the *exact* forward records and checks that it
reproduces the archive's own ``J``, ``G`` and ``tau``.  Whatever residual that
leaves is the subsampling error of the recording stride, and it bounds every
surrogate error computed downstream of it.

The last thing pinned is differentiability: a surrogate optimizer whose gradient
does not reach ``q`` is just a random search with extra steps, so
:func:`test_gradient_reaches_q` asserts a non-zero gradient at the input.
"""

from __future__ import annotations

import unittest

import numpy as np

from stoch.config import load_config
from stoch.objective import cvar
from stoch.surrogate import (
    HAS_TORCH,
    active_learning_round,
    append_surrogate_data,
    build_dataset,
    cost_config,
    decision_records,
    gate_report,
    make_rate_design,
    project_total,
    select_worst_scenarios,
)

if HAS_TORCH:  # pragma: no branch
    import torch

    from stoch.surrogate import (
        FNO2d,
        PointwiseSurrogate,
        _cvar_torch,
        _predict,
        surrogate_optimize,
        surrogate_saa_objective,
        surrogate_trust_region_optimize,
    )


def _quick_inputs(n_scen: int = 2):
    """A small instance: 30x15 cells, 40 steps, four wells."""
    from stoch.surrogate import _build_inputs

    cfg = load_config(None, quick=True)
    grid, aq, wells, scen, fwd, _ = _build_inputs(cfg, n_scen, 1000)
    return cfg, grid, aq, wells, scen, fwd


class RateDesignTest(unittest.TestCase):
    def test_design_is_in_the_box_and_hits_the_corners(self):
        q = make_rate_design(9, 50.0, 200.0, n_random=6, seed=0)
        self.assertEqual(q.shape[1], 9)
        self.assertTrue(np.all(q >= 0.0))
        self.assertTrue(np.all(q <= 50.0 + 1e-12))
        self.assertTrue(np.all(q.sum(axis=1) <= 200.0 + 1e-9))
        # the zero start and the full-capacity start must both be present: the
        # compass search starts from them, so a surrogate that never saw them
        # would be extrapolating exactly where the optimizer begins
        self.assertTrue(np.any(np.all(q == 0.0, axis=1)))
        self.assertTrue(np.any(np.isclose(q.sum(axis=1), 200.0)))

    def test_design_is_deterministic_and_seed_sensitive(self):
        a = make_rate_design(6, 50.0, 200.0, n_random=4, seed=1)
        b = make_rate_design(6, 50.0, 200.0, n_random=4, seed=1)
        c = make_rate_design(6, 50.0, 200.0, n_random=4, seed=2)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_project_total_rescales_a_cap_violation_without_clipping_wells(self):
        q = np.array([[40.0, 40.0, 40.0],     # sum 120 > 200? no
                      [90.0, 90.0, 90.0]])    # per-well clip then rescale
        out = project_total(q, q_max=50.0, Q_max=100.0)
        self.assertTrue(np.all(out <= 50.0 + 1e-12))
        self.assertTrue(np.all(out.sum(axis=1) <= 100.0 + 1e-9))
        # the clipped row must still be proportional to its clipped self
        np.testing.assert_allclose(out[1], np.full(3, 100.0 / 3.0), rtol=1e-12)


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.grid, cls.aq, cls.wells, cls.scen, cls.fwd = _quick_inputs(2)
        cls.rates = make_rate_design(cls.wells.shape[0], 50.0, 200.0, n_random=1)
        cls.d = build_dataset(cls.cfg, cls.grid, cls.aq, cls.wells, cls.scen,
                              cls.rates, stride=5)

    def test_shapes_follow_the_rate_design(self):
        d = self.d
        n_wells = self.wells.shape[0]
        self.assertEqual(d.n_samples, 2 * self.rates.shape[0])
        self.assertEqual(d.x.shape[0], d.n_samples)
        self.assertEqual(d.x.shape[1], n_wells + 3)      # logK + q channels + x, y
        self.assertEqual(d.y.shape[1], d.n_snap + 1)     # snapshots + head
        self.assertEqual(len(d.well_idx), n_wells)
        self.assertEqual(d.y.shape[-2:], (self.grid.ny, self.grid.nx))

    def test_inputs_are_standardised(self):
        """A non-standardised input is what made the first training runs diverge."""
        d = self.d
        # standardised against the PRIOR N(log k0, sigma^2), not against the
        # sample: one 30x15 draw spans ~2 correlation lengths, so its own mean can
        # sit a few tenths away without the normalisation being wrong
        logk = d.x[:, 0]
        self.assertLess(abs(float(logk.mean())), 0.35)
        self.assertLess(abs(float(logk.std()) - 1.0), 0.35)
        # a well channel must carry exactly q/q_max at its own cell and zero elsewhere
        q_max = d.q_max
        k = 0
        ch = d.x[:, 1 + k]
        wi = int(d.well_idx[k])
        flat = ch.reshape(ch.shape[0], -1)
        np.testing.assert_allclose(flat[:, wi], d.q[:, k] / q_max, rtol=1e-6, atol=1e-7)
        others = np.delete(flat, wi, axis=1)
        self.assertLess(float(np.abs(others).max()), 1e-6)

    def test_exact_records_reproduce_the_archive_objective(self):
        """The interface test: the cost model on the recorded fields must agree.

        This bounds the error of the recording stride alone, with no network in
        the way, so a surrogate that later misses the gate cannot hide behind the
        discretisation.
        """
        d = self.d
        cost = cost_config(self.cfg)
        conc = np.expm1(np.maximum(d.y[:, :-1], 0.0))
        flat = conc.reshape(d.n_samples, d.n_snap, -1)
        C_well = (np.einsum("wk,nck->ncw", d.well_weight, flat)
                  if d.well_weight is not None else flat[:, :, d.well_idx.astype(int)])
        C_rec = flat[:, :, d.comp_idx.astype(int)]
        C_final = flat[:, -1, :]
        dec = decision_records(C_well, C_rec, C_final, d, cost, self.grid)
        rel = np.abs(dec["J"] - d.J) / np.abs(d.J)
        self.assertLess(float(rel.max()), 0.05,
                        f"stride-{d.stride} subsampling costs {float(rel.max()):.3%} of J")
        np.testing.assert_allclose(dec["G"], d.G, atol=1e-6)   # max over a window
        # cleanup time can only be resolved to one recording interval
        self.assertLess(float(np.abs(dec["tau"] - d.tau).max()), d.stride * d.dt + d.dt)


@unittest.skipUnless(HAS_TORCH, "torch is optional for this module")
class OperatorTest(unittest.TestCase):
    def test_forward_shape(self):
        net = FNO2d(cin=12, cout=21, width=8, modes=(4, 4), layers=2)
        out = net(torch.zeros(3, 12, 16, 32))
        self.assertEqual(tuple(out.shape), (3, 21, 16, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_conditioned_operator_uses_the_rate_vector(self):
        """The hypernetwork makes the operator output depend on q, with a gradient."""
        net = FNO2d(cin=3, cout=2, width=4, modes=(4, 4), layers=1, cond_dim=2)
        x = torch.zeros(2, 3, 6, 10)
        qa = torch.zeros(2, 2)
        qb = torch.ones(2, 2)
        oa = net(x, qa)
        ob = net(x, qb)
        self.assertEqual(tuple(oa.shape), (2, 2, 6, 10))
        self.assertGreater(float((oa - ob).abs().max()), 0.0)
        q = torch.full((2, 2), 0.5, requires_grad=True)
        out = net(x, q)
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertGreater(float(q.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_pooled_operator_keeps_the_input_resolution(self):
        net = FNO2d(cin=3, cout=2, width=4, modes=(4, 4), layers=1, pool=2)
        out = net(torch.zeros(1, 3, 12, 20))
        self.assertEqual(tuple(out.shape), (1, 2, 12, 20))
        self.assertTrue(torch.isfinite(out).all())

    def test_modes_larger_than_grid_are_clamped(self):
        net = FNO2d(cin=3, cout=2, width=4, modes=(64, 64), layers=1)
        out = net(torch.zeros(1, 3, 6, 10))
        self.assertEqual(tuple(out.shape), (1, 2, 6, 10))

    def test_cvar_matches_the_numpy_estimator(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=200)
        for alpha in (0.05, 0.2, 0.5, 0.99):
            got = float(_cvar_torch(torch.tensor(x), alpha))
            self.assertAlmostEqual(got, cvar(x, alpha), places=5)

    def test_pointwise_delta_operator_uses_rate_and_base(self):
        """The fast pointwise operator is a zero-residual delta at init."""
        net = PointwiseSurrogate(cin=3, cout=2, width=4, layers=1, cond_dim=2)
        x = torch.zeros(2, 3, 6, 10)
        base = torch.randn(2, 2, 6, 10)
        qa = torch.zeros(2, 2)
        qb = torch.ones(2, 2)
        oa = net(x, qa, base=base)
        ob = net(x, qb, base=base)
        self.assertEqual(tuple(oa.shape), (2, 2, 6, 10))
        # zero-init output projection: at initialisation the prediction is base
        self.assertTrue(torch.allclose(oa, base))
        # after the first trained step the projection is non-zero and the rate
        # conditioning carries a gradient
        with torch.no_grad():
            net.p2.weight.normal_(0.0, 0.05)
            net.p2.bias.normal_(0.0, 0.05)
        oa = net(x, qa, base=base)
        ob = net(x, qb, base=base)
        self.assertGreater(float((oa - ob).detach().abs().max()), 0.0)
        q = torch.full((2, 2), 0.5, requires_grad=True)
        net(x, q, base=base).sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertGreater(float(q.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_delta_baseline_dataset_and_fast_predict(self):
        cfg, grid, aq, wells, scen, fwd = _quick_inputs(2)
        rates = make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1)
        d = build_dataset(cfg, grid, aq, wells, scen, rates, stride=5,
                          flow_features=True, delta_baseline=True)
        self.assertIsNotNone(d.base_y)
        self.assertEqual(d.base_y.shape[0], 2)
        self.assertEqual(d.base_y.shape[1:], d.y.shape[1:])
        net = PointwiseSurrogate(d.x.shape[1], d.y.shape[1], width=4,
                                 layers=1, cond_dim=wells.shape[0])
        pred = _predict(net, d, np.arange(d.n_samples), batch=4)
        np.testing.assert_allclose(
            pred, d.base_y[d.scen], rtol=0, atol=1e-6)

    def test_gradient_reaches_q(self):
        """A surrogate optimizer needs d(objective)/dq, not just a forward pass."""
        cfg, grid, aq, wells, scen, fwd = _quick_inputs(2)
        d = build_dataset(cfg, grid, aq, wells, scen,
                          make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1),
                          stride=5)
        net = FNO2d(d.x.shape[1], d.y.shape[1], width=8, modes=(4, 4), layers=2)
        cost = cost_config(cfg)
        q = torch.full((wells.shape[0],), 5.0, requires_grad=True)
        obj = surrogate_saa_objective(net, d, q, cost, 1e6, 1e6, 0.05, 0.01, grid=grid)
        obj.backward()
        self.assertIsNotNone(q.grad)
        self.assertGreater(float(q.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_optimize_returns_a_feasible_rate_vector(self):
        cfg, grid, aq, wells, scen, fwd = _quick_inputs(2)
        d = build_dataset(cfg, grid, aq, wells, scen,
                          make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1),
                          stride=5)
        net = FNO2d(d.x.shape[1], d.y.shape[1], width=8, modes=(4, 4), layers=2)
        out = surrogate_optimize(net, d, cost_config(cfg), 50.0, 200.0,
                                 iters=5, n_starts=2, grid=grid)
        q = out["q"]
        self.assertEqual(q.shape, (wells.shape[0],))
        self.assertTrue(np.all(q >= 0.0))
        self.assertTrue(np.all(q <= 50.0 + 1e-9))
        self.assertLessEqual(float(q.sum()), 200.0 + 1e-6)
        self.assertTrue(np.isfinite(out["objective"]))


class ActiveLearningTest(unittest.TestCase):
    def test_select_worst_and_append(self):
        class Ev:
            J = np.array([1.0, 5.0, 3.0])
            G = np.array([-1.0, 0.2, 0.5])
            H = np.array([1.0, -0.5, 0.2])
        self.assertEqual(list(select_worst_scenarios(Ev(), 2)), [2, 1])
        self.assertEqual(list(select_worst_scenarios(Ev(), 1, by="cost")), [1])
        cfg, grid, aq, wells, scen, fwd = _quick_inputs(1)
        rates = make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1)[:2]
        a = build_dataset(cfg, grid, aq, wells, scen, rates, stride=5)
        b = build_dataset(cfg, grid, aq, wells, scen, rates[:1], stride=5)
        c = append_surrogate_data(a, b)
        self.assertEqual(c.n_samples, a.n_samples + b.n_samples)
        self.assertEqual(len(np.unique(c.scen)), 2)
        self.assertEqual(c.y.shape[1], a.y.shape[1])

    def test_active_learning_round_adds_worst_scenarios(self):
        cfg, grid, aq, wells, scen, fwd = _quick_inputs(2)
        cost = cost_config(cfg)
        rates = make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1)[:2]
        d = build_dataset(cfg, grid, aq, wells, scen, rates, stride=5)
        _, d_aug, ev, widx, hist = active_learning_round(
            cfg, grid, aq, wells, scen, rates[:1], None, d,
            np.zeros(wells.shape[0]), cost, fwd=fwd, n_worst=1,
            retrain_kwargs=None)
        self.assertEqual(d_aug.n_samples, d.n_samples + len(rates[:1]))
        self.assertEqual(len(widx), 1)
        self.assertIsNone(hist)


@unittest.skipUnless(HAS_TORCH, "torch is optional for this module")
class TrustRegionTest(unittest.TestCase):
    def test_trust_region_returns_feasible_policy_and_history(self):
        from stoch.saa import Archive

        cfg, grid, aq, wells, scen, fwd = _quick_inputs(1)
        cost = cost_config(cfg)
        rates = make_rate_design(wells.shape[0], 50.0, 200.0, n_random=1)[:3]
        d = build_dataset(cfg, grid, aq, wells, scen, rates, stride=5,
                          flow_features=True, delta_baseline=True)
        net = PointwiseSurrogate(d.x.shape[1], d.y.shape[1], width=4,
                                 layers=1, cond_dim=wells.shape[0])
        arch = Archive(grid, aq, wells, scen, fwd)
        out = surrogate_trust_region_optimize(
            net, d, cost, 50.0, 200.0, arch, iters=1, inner_iters=2,
            grid=grid)
        q = out["q"]
        self.assertEqual(q.shape, (wells.shape[0],))
        self.assertTrue(np.all(q >= 0.0))
        self.assertTrue(np.all(q <= 50.0 + 1e-9))
        self.assertLessEqual(float(q.sum()), 200.0 + 1e-6)
        self.assertEqual(len(out["history"]), 1)


class GateReportTest(unittest.TestCase):
    def test_arithmetic_and_pass_flags(self):
        res = {
            "field_rel_l2_final": 0.04,
            "J_sur": np.array([110.0, 250.0, 300.0]),
            "J_true": np.array([102.0, 196.0, 300.0]),
            "tau_sur": np.array([10.0, 20.0, 30.0]),
            "tau_true": np.array([10.0, 20.0, 33.0]),
            "G_sur": np.array([-1.0, 0.5, -1.0]),
            "G_true": np.array([-1.0, -0.5, -1.0]),
            "H_sur": np.array([1.0, 0.0, -2.0]),
            "H_true": np.array([1.5, 0.0, -2.0]),
        }
        rep = gate_report(res)
        want = np.mean(np.abs(res["J_sur"] - res["J_true"]) / np.abs(res["J_true"]))
        self.assertAlmostEqual(rep["cost_rel_err"], float(want), places=9)
        self.assertAlmostEqual(rep["tau_rel_err"], (0.0 + 0.0 + 3.0 / 33.0) / 3.0, places=6)
        # one of three flips from compliant to violating
        self.assertAlmostEqual(rep["compl_prob_err"], 1.0 / 3.0, places=6)
        self.assertTrue(rep["gate"]["field_rel_l2"])
        self.assertFalse(rep["gate"]["cost_rel_err"])
        self.assertTrue(rep["gate"]["tau_rel_err"])
        self.assertFalse(rep["gate"]["compl_prob_err"])
        self.assertAlmostEqual(rep["head_margin_err"], 0.5 / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
