"""Tests for the certification tooling (no GPU, no network).

Checks the statistics against known values, the merge logic against synthetic
shards, and -- most importantly -- that the specs baked into ``certify_gpu.py``
still match the artifacts they claim to have been copied from.  A certifier that
silently evaluates a different problem than the run it claims to certify would
be worse than no certifier at all.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "SCRIPTS" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


certify_policy = _load("certify_policy")
certify_gpu = _load("certify_gpu")


class WilsonMatchesKnownValues(unittest.TestCase):
    def test_papergpu_original_test_set(self):
        lo, hi = certify_policy.wilson(123, 128)
        self.assertAlmostEqual(lo, 0.9118, places=3)
        self.assertAlmostEqual(hi, 0.9832, places=3)
        # the whole point of the experiment: 128 scenarios cannot resolve 0.94
        self.assertLess(lo, 0.94)

    def test_ten_times_scenarios_resolves_it(self):
        lo, hi = certify_policy.wilson(1968, 2048)  # same 0.961 at 2048
        self.assertGreater(lo, 0.94)
        self.assertLess(hi - lo, 0.03)

    def test_extremes(self):
        self.assertAlmostEqual(certify_policy.wilson(0, 10)[0], 0.0, places=12)
        self.assertAlmostEqual(certify_policy.wilson(10, 10)[1], 1.0, places=12)

    def test_gpu_stats_agree_with_local(self):
        a = certify_policy.wilson(123, 128)
        b = certify_gpu._stats(123, 128)["wilson95"]
        self.assertAlmostEqual(a[0], b[0], places=12)
        self.assertAlmostEqual(a[1], b[1], places=12)

    def test_jeffreys_is_wider_at_the_edges(self):
        lo_j, hi_j = certify_policy.jeffreys(0, 50)
        lo_w, _ = certify_policy.wilson(0, 50)
        self.assertGreater(lo_j, 0.0)
        self.assertGreaterEqual(lo_j, lo_w)


class SpecIntegrity(unittest.TestCase):
    """The baked-in specs must equal the runs they certify."""

    def test_policies_match_their_runs(self):
        cases = {
            "paperGPU_2well": "run_paperGPU",
            "paper_4well": "run_paper_local",
            "paper_1well_m256": "run_paper_m256",
            "paper_1well_m64": "run_paper_torch",
            "big_capacity": "run_paperGPU_big_a100f64",
            "c2001_m256_t4": "run_2001_m256_t4",
        "c2001_m128_t4": "run_2001_m128c_t4",
        }
        for label, run in cases.items():
            spec = certify_gpu.SPEC[label]
            rd = ROOT / "out3d_colab" / run
            pol = json.loads((rd / "policy.json").read_text(encoding="utf-8"))
            cfg = json.loads((rd / "run_config.json").read_text(encoding="utf-8"))
            met = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            with self.subTest(label=label):
                self.assertEqual([float(x) for x in spec["q"]],
                                 [float(x) for x in pol["q"]])
                self.assertEqual(len(spec["wells"]), len(pol["wells"]))
                self.assertEqual(spec["n_kl"], met["kl"]["n_kl"])
                checked = 0
                for key in ("nx", "ny", "nz", "lx", "ly", "lz", "creg", "dt",
                            "nsteps", "sigma", "k0", "phi", "alpha"):
                    if key in spec and key in cfg:
                        self.assertEqual(spec[key], cfg[key], f"{label}.{key}")
                        checked += 1
                self.assertGreaterEqual(checked, 8)

    def test_big_capacity_uses_the_wide_domain(self):
        spec = certify_gpu.SPEC["big_capacity"]
        self.assertEqual((spec["nx"], spec["ny"], spec["nz"]), (64, 128, 16))
        self.assertAlmostEqual(spec["ly"], 400.0)
        self.assertAlmostEqual(sum(spec["q"]), 200.0, places=6)


class CapacityLadder(unittest.TestCase):
    """The 2001 ladder must be the certified 2001 problem with q changed."""

    LADDER = {"c2001_uniform_90": 90.0,
              "c2001_uniform_1125": 112.5,
              "c2001_uniform_135": 135.0,
              "c2001_uniform_180": 180.0,
              "c2001_capacity_200": 200.0}

    def test_every_rung_is_uniform_and_hits_its_total(self):
        for job, total in self.LADDER.items():
            with self.subTest(job=job):
                q = [float(x) for x in certify_gpu.SPEC[job]["q"]]
                self.assertEqual(len(q), 9)
                self.assertEqual(len(set(q)), 1, "ladder rungs pump uniformly")
                self.assertAlmostEqual(sum(q), total, places=6)
                self.assertLessEqual(max(q), 50.0 + 1e-12, "q_max")

    def test_only_q_differs_from_the_certified_2001_problem(self):
        base = certify_gpu.SPEC["paperGPU_2001_t4"]
        for job in self.LADDER:
            with self.subTest(job=job):
                spec = certify_gpu.SPEC[job]
                for key in base:
                    if key == "q":
                        continue
                    self.assertEqual(spec[key], base[key], f"{job}.{key}")

    def test_ladder_brackets_the_failed_policy(self):
        base = certify_gpu.SPEC["paperGPU_2001_t4"]
        self.assertAlmostEqual(sum(base["q"]), 76.171875, places=6)
        self.assertEqual(base["history_years"], 5.0)
        self.assertLess(min(self.LADDER.values()), 200.0)
        self.assertEqual(max(self.LADDER.values()), 200.0)


class MergeLogic(unittest.TestCase):
    """Two shards, same policy -> one ensemble with summed hits."""

    def test_hits_sum_and_interval_narrows(self):
        import tempfile

        cert = ROOT / "SCRIPTS" / "certify_report.py"
        spec = importlib.util.spec_from_file_location("certify_report", cert)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for card, hits in (("t4", 60), ("a100", 62)):
                d = td / f"certify_{card}"
                d.mkdir()
                G = [-1.0] * hits + [1.0] * (64 - hits)
                (d / "results.json").write_text(json.dumps({
                    "card": card, "dtype": "float32",
                    "results": {"p": {"job": "p", "grid": [8, 4, 2],
                                      "sum_q": 10.0, "n_scen": 64,
                                      "hits": hits, "reliability": hits / 64,
                                      "wilson95": list(mod.wilson(hits, 64)),
                                      "mean_J": 1.0e5,
                                      "wilson_excludes_094": False}}}),
                    encoding="utf-8")
            orig = mod.CERT
            mod.CERT = td
            try:
                data = mod.load()
            finally:
                mod.CERT = orig
        self.assertEqual(set(data), {"t4", "a100"})
        total_hits = sum(data[c]["results"]["p"]["hits"] for c in data)
        self.assertEqual(total_hits, 122)
        combined = mod.wilson(122, 128)
        single = mod.wilson(60, 64)
        self.assertLess(combined[1] - combined[0], single[1] - single[0])


if __name__ == "__main__":
    unittest.main()


class ShiftSweepSpec(unittest.TestCase):
    """The distribution-shift sweep must be the certified policy on a moved
    prior, not a new policy: every shift job must carry c2001_m256_t4's q and
    differ from it in exactly the one knob it is named for."""

    def _specs(self):
        root = Path(__file__).resolve().parents[1]
        base = json.loads((root / "SCRIPTS" / "_certify_spec.json").read_text())
        shift = json.loads((root / "SCRIPTS" / "_shift_spec.json").read_text())
        return base["c2001_m256_t4"], shift

    def test_every_shift_keeps_the_policy_and_the_wells(self):
        base, shift = self._specs()
        self.assertGreaterEqual(len(shift), 8)
        for name, cfg in shift.items():
            self.assertEqual(cfg["q"], base["q"], name)
            self.assertEqual(cfg["wells"], base["wells"], name)
            self.assertEqual(cfg["compliance_xyz"], base["compliance_xyz"], name)

    def test_a_shift_moves_at_least_one_prior_knob_and_keeps_the_grid(self):
        base, shift = self._specs()
        knobs = {"sigma", "ell_x", "ell_y", "ell_z", "source_c", "source_days",
                 "grad", "k0"}
        for name, cfg in shift.items():
            moved = {k for k in knobs if cfg[k] != base[k]}
            self.assertTrue(moved, name + " moves nothing")
            self.assertEqual(cfg["nx"], base["nx"], name)
            self.assertEqual(cfg["nsteps"], base["nsteps"], name)
            self.assertEqual(cfg["m_train"] if "m_train" in cfg else None,
                             base.get("m_train"), name)

    def test_certifier_accepts_an_extra_spec_file(self):
        root = Path(__file__).resolve().parents[1]
        src = (root / "SCRIPTS" / "certify_gpu.py").read_text(encoding="utf-8")
        self.assertIn('ap.add_argument("--spec"', src)
        self.assertIn("SPEC.update(json.loads(sp.read_text", src)
        self.assertIn("sp = _repo() / sp", src)
        maker = (root / "SCRIPTS" / "make_certify_gpu.py").read_text(encoding="utf-8")
        self.assertIn('ap.add_argument("--spec"', maker)
