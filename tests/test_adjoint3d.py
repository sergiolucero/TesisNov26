"""Tests for the discrete-adjoint gradients (SCRIPTS/adjoint3d.py).

The interesting assertions are the finite-difference agreements: they are what
make the gradient trustworthy enough to optimise with.  ``h`` must be small
because the upwind operator is only piecewise linear in the rates -- a 0.5 m3/d
step straddles faces whose direction flips and the difference quotient itself is
off by ~1e-3.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SCRIPTS"))


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "SCRIPTS" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ad = _load("adjoint3d")
po = _load("pyomo_opt")
f3 = ad.f3


def _problem(m_train=3, m_test=4):
    cfg, grid, wells, train, test, cost, problem = po.build(
        "smoke", m_train, m_test, "float64", "cpu")
    return cfg, grid, wells, train, test, cost, problem


class TransposeIsTheTranspose(unittest.TestCase):
    def test_inner_products_match(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        step = ad.Step(train, np.array([5.0, 0.0, 0.0, 0.0]))
        x = torch.randn(step.A.diag.shape, dtype=torch.float64)
        y = torch.randn(step.A.diag.shape, dtype=torch.float64)
        lhs = float((step.A.apply(x) * y).sum())
        rhs = float((x * step.A.apply_transpose(y)).sum())
        self.assertAlmostEqual(lhs / rhs, 1.0, places=10)


class OperatorDerivativeIsExact(unittest.TestCase):
    def test_dA_dq_matches_a_small_step(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        q = np.array([5.0, 0.0, 2.0, 0.0])
        base = ad.Step(train, q)
        d = 0.01
        for i in (0, 2):
            qp = q.copy()
            qp[i] += d
            pert = ad.Step(train, qp)
            for name in ("diag", "xe", "xw", "yn", "ys", "zt", "zb"):
                num = (getattr(pert.A, name) - getattr(base.A, name)) / d
                ana = getattr(base.adv_unit[i], name)
                if name == "diag":
                    ana = ana + base.weights[i].reshape(base.A.diag.shape[1:])
                scale = max(float(ana.abs().max()), 1.0)
                self.assertLess(float((num - ana).abs().max()) / scale, 1e-8,
                                f"well {i} {name}")


class GradientMatchesFiniteDifferences(unittest.TestCase):
    def test_mean_cost_gradient(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        q = np.array([5.0, 0.0, 2.0, 0.0])
        res = ad.check_against_forward(train, cost, q, h=0.02)
        self.assertLess(res["max_rel"], 1e-4)

    def test_cvar_gradient(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        nsteps = int(train.fwd.nsteps)
        q = np.full(4, 5.0)
        out = ad.mean_cost_grad(train, q, cost, nsteps, cvar_alpha=cost.alpha,
                               rho_g=1e6)
        g = out["grad_cvar"][0].double().numpy()

        def cvar_of(x):
            ev = train.evaluate_many(torch.as_tensor(x, dtype=train.dtype), cost)
            return float(f3.cvar(ev.G.detach().cpu().numpy().ravel(), cost.alpha))

        h = 0.02
        for i in range(4):
            e = np.zeros(4)
            e[i] = h
            fd = (cvar_of(q + e) - cvar_of(q - e)) / (2 * h)
            self.assertLess(abs(fd - g[i]) / max(abs(fd), 1e-9), 1e-3, f"well {i}")

    def test_reported_value_equals_the_simulator(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        nsteps = int(train.fwd.nsteps)
        q = np.array([4.0, 1.0, 0.0, 3.0])
        out = ad.mean_cost_grad(train, q, cost, nsteps)
        ev = train.evaluate_many(torch.as_tensor(q, dtype=train.dtype), cost)
        theirs = float((ev.details["J_pump"][0].mean() + ev.details["J_treat"][0].mean()
                        + ev.details["J_res"][0].mean()).item())
        self.assertAlmostEqual(float(out["J"][0]) / theirs, 1.0, places=9)

    def test_cvar_matches_the_library_convention(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        nsteps = int(train.fwd.nsteps)
        q = np.full(4, 5.0)
        out = ad.mean_cost_grad(train, q, cost, nsteps, cvar_alpha=cost.alpha,
                               rho_g=1e6)
        ev = train.evaluate_many(torch.as_tensor(q, dtype=train.dtype), cost)
        lib = float(f3.cvar(ev.G.detach().cpu().numpy().ravel(), cost.alpha))
        self.assertAlmostEqual(float(out["cvar"][0]), lib, places=9)


class ChunkingIsEquivalent(unittest.TestCase):
    """Scenario chunking must change memory, not numbers.

    A chunk smaller than M switches to the two-pass evaluation (tail statistics
    over all scenarios, then frozen-weight gradients per chunk), which is what
    lets the paper grid run on a small machine.  The value, the CVaR, the
    reliability and both gradients have to agree with the single-pass run.
    """

    def test_two_pass_matches_single_pass(self):
        cfg, grid, wells, train, test, cost, problem = _problem(m_train=4)
        nsteps = int(train.fwd.nsteps)
        q = np.array([6.0, 0.0, 3.0, 0.0])
        full = ad.mean_cost_grad(train, q, cost, nsteps, cvar_alpha=cost.alpha,
                                 rho_g=1e6)
        parts = ad.mean_cost_grad(train, q, cost, nsteps, cvar_alpha=cost.alpha,
                                  rho_g=1e6, chunk=3)
        self.assertIsNone(parts["fields"])
        self.assertAlmostEqual(float(parts["J"][0]) / float(full["J"][0]), 1.0,
                               places=9)
        self.assertAlmostEqual(float(parts["cvar"][0]),
                               float(full["cvar"][0]), places=9)
        self.assertAlmostEqual(float(parts["f"][0]) / float(full["f"][0]), 1.0,
                               places=9)
        self.assertEqual(float(parts["reliability"][0]),
                         float(full["reliability"][0]))
        for key in ("grad", "grad_pen", "grad_cvar"):
            a, bb = full[key], parts[key]
            rel = float((a - bb).abs().max()) / max(float(a.abs().max()), 1.0)
            self.assertLess(rel, 1e-5, f"{key} rel {rel:.2e}")

    def test_chunk_size_at_or_above_m_takes_the_single_pass(self):
        cfg, grid, wells, train, test, cost, problem = _problem(m_train=3)
        nsteps = int(train.fwd.nsteps)
        q = np.array([5.0, 0.0, 0.0, 2.0])
        full = ad.mean_cost_grad(train, q, cost, nsteps)
        same = ad.mean_cost_grad(train, q, cost, nsteps, chunk=64)
        self.assertIsNotNone(same["fields"])
        self.assertAlmostEqual(float(same["J"][0]), float(full["J"][0]), places=12)


class CapacityAndReporting(unittest.TestCase):
    def test_penalty_is_zero_when_feasible(self):
        cfg, grid, wells, train, test, cost, problem = _problem()
        nsteps = int(train.fwd.nsteps)
        # a well-staffed, comfortably compliant policy
        q = np.full(4, 10.0)
        out = ad.mean_cost_grad(train, q, cost, nsteps, cvar_alpha=cost.alpha,
                                rho_g=1e6)
        if float(out["cvar"][0]) <= 0:
            self.assertAlmostEqual(float(out["penalty"][0]), 0.0, places=12)
            self.assertTrue(torch.allclose(out["grad_pen"], out["grad"]))
        else:  # pragma: no cover - depends on the random field
            self.assertGreater(float(out["penalty"][0]), 0.0)

    def test_wilson_brackets_the_estimate(self):
        lo, hi = ad.wilson(123, 128)
        self.assertLess(lo, 123 / 128)
        self.assertGreater(hi, 123 / 128)
        self.assertTrue(0.0 <= lo <= hi <= 1.0)


if __name__ == "__main__":
    unittest.main()
