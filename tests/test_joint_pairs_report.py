import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SCRIPTS"))
import joint_pairs_report as jpr  # noqa: E402


class PairedStatsTest(unittest.TestCase):
    def test_counts_and_signs(self):
        gt = np.array([0.5, -1.0, 0.2, -0.5, 0.1, -2.0])
        go = np.array([0.4, -0.2, -0.1, 0.3, 0.05, -1.0])
        seeds = np.arange(10, 16)
        r = jpr.paired_stats(gt, go, seeds)
        self.assertEqual(r["n"], 6)
        self.assertEqual(r["fail_triple"], 3)
        self.assertEqual(r["fail_other"], 3)
        self.assertEqual(r["shared_fails"], 2)   # seeds 10 and 12
        self.assertEqual(r["triple_only"], 1)    # seed 14
        self.assertEqual(r["other_only"], 1)     # seed 13
        self.assertAlmostEqual(r["mean_diff"], float((gt - go).mean()))
        self.assertAlmostEqual(r["frac_lower"], float((gt < go).mean()))
        self.assertAlmostEqual(r["corr"], float(np.corrcoef(gt, go)[0, 1]))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(AssertionError):
            jpr.paired_stats(np.zeros(3), np.zeros(4), np.arange(3))


class LoadJobTest(unittest.TestCase):
    def test_seed_order_and_glob_does_not_cross_match(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run"
            run.mkdir()
            for name, seed0, gs in [
                ("joint_grad_k0", 100, [0.0, -1.0]),
                ("joint_grad_k0_sigma", 100, [1.0, -2.0]),
            ]:
                payload = {"G": gs, "seed0": seed0, "n": 2}
                (run / f"part_{name}_s{seed0}_n2.json").write_text(
                    json.dumps(payload), encoding="utf-8")
            g, seeds = jpr.load_job(root, "run", "joint_grad_k0")
            self.assertEqual(seeds.tolist(), [100, 101])
            np.testing.assert_allclose(g, [0.0, -1.0])

    def test_missing_job_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                jpr.load_job(Path(td), "run", "nope")


class MainTest(unittest.TestCase):
    def test_main_reports_unpaired_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "certify_joint"
            run.mkdir()
            for job, n, seed0 in [
                ("joint_grad_k0_sigma", 2, 1),
                ("joint_k0_sigma", 3, 1),
            ]:
                payload = {"G": [0.0] * n, "seed0": seed0, "n": n}
                (run / f"part_{job}_s{seed0}_n{n}.json").write_text(
                    json.dumps(payload), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = jpr.main(["--root", str(root)])
            self.assertEqual(rc, 0)
            self.assertIn("unpaired", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
