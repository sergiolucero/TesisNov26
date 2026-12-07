"""Tests for the 2001 capacity-ladder report (no GPU, no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "SCRIPTS" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ladder_report = _load("certify_ladder_report")
certify_policy = _load("certify_policy")


def _result(job: str, hits: int, n: int, mean_J: float, mean_tau: float = 2000.0) -> dict:
    lo, hi = certify_policy.wilson(hits, n)
    return {"job": job, "n_scen": n, "hits": hits, "reliability": hits / n,
            "wilson95": [lo, hi], "mean_J": mean_J, "mean_tau": mean_tau,
            "wilson_excludes_094": bool(lo >= 0.94)}


class Statistics(unittest.TestCase):
    def test_wilson_matches_the_certifier(self):
        for k, n in ((0, 10), (11, 12), (980, 1024), (2048, 2048)):
            with self.subTest(k=k, n=n):
                self.assertAlmostEqual(ladder_report.wilson(k, n)[0],
                                       certify_policy.wilson(k, n)[0], places=12)

    def test_identical_proportions_are_not_distinguishable(self):
        z, p = ladder_report.two_proportion_z(1900, 2048, 1900, 2048)
        self.assertAlmostEqual(z, 0.0, places=12)
        self.assertAlmostEqual(p, 1.0, places=12)

    def test_a_real_gap_is_distinguishable(self):
        # 0.72 vs 0.95 at n=2048 -- the gap the ladder is built to resolve
        z, p = ladder_report.two_proportion_z(int(0.72 * 2048), 2048,
                                              int(0.95 * 2048), 2048)
        self.assertGreater(z, 0.0)
        self.assertLess(p, 1e-12)

    def test_ordering_of_the_test_statistic_follows_the_second_sample(self):
        z_up, _ = ladder_report.two_proportion_z(1400, 2048, 1900, 2048)
        z_dn, _ = ladder_report.two_proportion_z(1900, 2048, 1400, 2048)
        self.assertGreater(z_up, 0.0)
        self.assertLess(z_dn, 0.0)
        self.assertAlmostEqual(z_up, -z_dn, places=12)


class Pooling(unittest.TestCase):
    """Pooling must sum hits, weight cost by scenario count, and keep both cards."""

    def _results(self):
        return {"t4": {"results": {"rung_a": _result("rung_a", 950, 1024, 1.0e5)}},
                "a100": {"results": {"rung_a": _result("rung_a", 990, 1024, 1.2e5)}}}

    def test_hits_and_n_are_summed(self):
        merged = ladder_report._job("x", "rung_a", self._results())
        self.assertEqual(merged["hits"], 1940)
        self.assertEqual(merged["n"], 2048)
        self.assertAlmostEqual(merged["rel"], 1940 / 2048)

    def test_cost_is_scenario_weighted(self):
        merged = ladder_report._job("x", "rung_a", self._results())
        self.assertAlmostEqual(merged["mean_J"], 1.1e5)

    def test_both_cards_are_retained(self):
        merged = ladder_report._job("x", "rung_a", self._results())
        self.assertEqual(set(merged["cards"]), {"t4", "a100"})

    def test_missing_job_is_none(self):
        self.assertIsNone(ladder_report._job("x", "absent", self._results()))

    def test_single_card_still_pools(self):
        merged = ladder_report._job("x", "rung_a",
                                    {"t4": self._results()["t4"]})
        self.assertEqual(merged["n"], 1024)
        self.assertEqual(set(merged["cards"]), {"t4"})


class Verdicts(unittest.TestCase):
    def test_confidently_good_and_bad_are_labelled(self):
        good = ladder_report._job("x", "g", {"t4": {"results": {
            "g": _result("g", 1024, 1024, 1.0)}}})
        bad = ladder_report._job("x", "b", {"t4": {"results": {
            "b": _result("b", 700, 1024, 1.0)}}})
        self.assertTrue(good["excludes"])
        self.assertFalse(good["rejected"])
        self.assertFalse(bad["excludes"])
        self.assertTrue(bad["rejected"])

    def test_straddling_is_neither(self):
        # find a hit count whose interval genuinely contains the gate
        k = next(k for k in range(900, 1024)
                 if certify_policy.wilson(k, 1024)[0] < 0.94
                 <= certify_policy.wilson(k, 1024)[1])
        mid = ladder_report._job("x", "m", {"t4": {"results": {
            "m": _result("m", k, 1024, 1.0)}}})
        self.assertFalse(mid["excludes"])
        self.assertFalse(mid["rejected"])


class EndToEnd(unittest.TestCase):
    def test_report_runs_on_a_synthetic_tree(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            res = {"results": {
                "c2001_uniform_90": _result("c2001_uniform_90", 740, 1024, 6.9e5),
                "c2001_uniform_1125": _result("c2001_uniform_1125", 790, 1024, 7.7e5),
                "c2001_uniform_135": _result("c2001_uniform_135", 1000, 1024, 8.6e5),
                "c2001_uniform_180": _result("c2001_uniform_180", 1024, 1024, 1.02e6),
                "c2001_capacity_200": _result("c2001_capacity_200", 1024, 1024, 1.10e6)}}
            for card, seed0 in (("t4", 604096), ("a100", 605120)):
                d = td / f"certify_2001_ladder_{card}"
                d.mkdir(exist_ok=True)
                (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
                (d / "run_config_certify.json").write_text(json.dumps(
                    {"card": card, "dtype": "float32", "seed0": seed0,
                     "scenarios": 1024, "jobs": list(res["results"])}),
                    encoding="utf-8")

            orig = ladder_report.CERT
            orig_root = ladder_report.ROOT
            ladder_report.CERT = td
            ladder_report.ROOT = td
            try:
                out = td / "DOCS" / "certification_2001_capacity.txt"
                argv = sys.argv
                sys.argv = ["certify_ladder_report.py", "--write"]
                try:
                    rc = ladder_report.main()
                finally:
                    sys.argv = argv
            finally:
                ladder_report.CERT = orig
                ladder_report.ROOT = orig_root
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            text = out.read_text(encoding="utf-8")
            self.assertIn("CHEAPEST CERTIFIABLY COMPLIANT DESIGN", text)
            self.assertIn("135.00", text)
            # the anchor policy is absent from this tree, so the ladder alone decides
            self.assertNotIn("76.17", text)


if __name__ == "__main__":
    unittest.main()
