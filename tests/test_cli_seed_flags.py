"""Tests for the scenario-seed CLI flags (no GPU, no network).

Why these exist: ``--seed`` moves the *optimizer* seed, so two runs at the same
``--seed`` still share a training archive.  A sampling replica needs the scenario
draws to move, which is ``--seed-train``/``--seed-test``.  Before these flags the
only way to do it was to edit the preset, so a replica looked like a search
replica and could be mistaken for a sampling one.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import full3D_colab_run as f3  # noqa: E402


class DefaultsTest(unittest.TestCase):

    def test_preset_defaults_are_the_documented_ones(self):
        cfg = f3.build_config("paperGPU_2001", {})
        self.assertEqual(cfg["seed_train"], 1000)
        self.assertEqual(cfg["seed_test"], 500000)

    def test_a_replica_moves_both_bases(self):
        cfg = f3.build_config("paperGPU_2001",
                              {"seed_train": 9000, "seed_test": 700000})
        self.assertEqual(cfg["seed_train"], 9000)
        self.assertEqual(cfg["seed_test"], 700000)
        # the optimizer seed is a separate axis and must stay put
        self.assertEqual(cfg["seed"], 0)

    def test_optimizer_seed_does_not_move_the_archive(self):
        cfg = f3.build_config("paperGPU_2001", {"seed": 7})
        self.assertEqual(cfg["seed"], 7)
        self.assertEqual(cfg["seed_train"], 1000)

    def test_archives_are_disjoint_for_the_planned_replica(self):
        """9000..9255 / 700000..700127 vs 1000..1255 / 500000..500127."""
        base = f3.build_config("paperGPU_2001", {})
        rep = f3.build_config("paperGPU_2001",
                              {"seed_train": 9000, "seed_test": 700000})
        m = 256
        base_tr = set(range(base["seed_train"], base["seed_train"] + m))
        rep_tr = set(range(rep["seed_train"], rep["seed_train"] + m))
        self.assertFalse(base_tr & rep_tr)
        self.assertFalse(set(range(base["seed_test"], base["seed_test"] + 128))
                         & set(range(rep["seed_test"], rep["seed_test"] + 128)))


class CliTest(unittest.TestCase):

    def test_flags_are_documented(self):
        out = subprocess.run([sys.executable, str(ROOT / "full3D_colab_run.py"),
                              "--help"], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn("--seed-train", out.stdout)
        self.assertIn("--seed-test", out.stdout)

    def test_the_driver_forwards_them_or_the_replica_is_not_one(self):
        src = (ROOT / "SCRIPTS" / "run_detached_colab.py").read_text(encoding="utf-8")
        self.assertIn('"--seed-train"', src)
        self.assertIn('"--seed-test"', src)
        self.assertIn("seedtrain", src)


if __name__ == "__main__":
    unittest.main()


class PriorOverrideTest(unittest.TestCase):
    """--prior key=value is how a shifted-prior re-optimisation is launched; a
    typo must not silently optimise the unshifted problem."""

    def test_parse_types_and_multiple_knobs(self):
        d = f3.parse_prior_overrides(["grad=0.0005", "k0=7", "sigma=0.65",
                                      "source_xyz=1,2,3"])
        self.assertEqual(d["grad"], 0.0005)
        self.assertEqual(d["k0"], 7)
        self.assertIsInstance(d["k0"], int)
        self.assertEqual(d["sigma"], 0.65)
        self.assertEqual(d["source_xyz"], "1,2,3")   # unparsable -> string

    def test_empty_and_malformed_raise(self):
        for bad in (["grad"], ["=1"], ["grad="]):
            with self.assertRaises(ValueError):
                f3.parse_prior_overrides(bad)

    def test_a_prior_override_reaches_build_config(self):
        cfg = f3.build_config("paperGPU_2001",
                              f3.parse_prior_overrides(["grad=0.0005"]))
        self.assertEqual(cfg["grad"], 0.0005)
        self.assertEqual(cfg["k0"], 10.0)          # untouched knobs stay put
        self.assertEqual(cfg["sigma"], 0.5)

    def test_cli_help_mentions_prior(self):
        out = subprocess.run([sys.executable, str(ROOT / "full3D_colab_run.py"),
                              "--help"], cwd=str(ROOT), capture_output=True,
                             text=True).stdout
        self.assertIn("--prior", out)
        self.assertIn("KEY=VALUE", out)


class PinWellsTest(unittest.TestCase):
    """The paperGPU_2001 well layout is placed on the design plume, which moves
    when the prior moves; --pin-wells-json holds it fixed so a shifted-prior
    re-optimisation is comparable to the certified policy."""

    def test_nominal_wells_file_is_the_certified_layout(self):
        import json
        root = ROOT / "SCRIPTS"
        w = json.loads((root / "_nominal_wells.json").read_text())["wells"]
        spec = json.loads((root / "_certify_spec.json").read_text())
        self.assertEqual(w, spec["c2001_m256_t4"]["wells"])
        self.assertEqual(len(w), 9)

    def test_flag_is_documented(self):
        out = subprocess.run([sys.executable, str(ROOT / "full3D_colab_run.py"),
                              "--help"], cwd=str(ROOT), capture_output=True,
                             text=True).stdout
        self.assertIn("--pin-wells-json", out)
