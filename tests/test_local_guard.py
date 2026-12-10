"""Tests for ``local_guard`` — the rule that heavy simulations never run here.

Rule 0 of AGENTS.md is only worth anything if the code enforces it, so these
tests pin three things: the thresholds themselves, the exit code, and the list
of presets that must be refused.  If a future edit makes `paperGPU` runnable on
the laptop, one of these fails.

No simulation is started and nothing is written; the RAM probe is patched so a
busy machine cannot make the suite flaky.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import local_guard  # noqa: E402

# The laptop caps, repeated here on purpose: a change to the module must be a
# conscious change to this test too.
EXPECTED_CAPS = {
    "LOCAL_MAX_CELLS": 8_192,
    "LOCAL_MAX_M_TRAIN": 16,
    "LOCAL_MAX_SCENARIOS": 256,
    "LOCAL_MAX_STARTS": 1,
}

ROOMY = {"total_gb": 16.0, "free_gb": 12.0}


def _guard(**kw):
    """Run the guard on a fake roomy laptop with no Colab markers."""
    env = {k: v for k, v in os.environ.items()
           if k not in local_guard.COLAB_ENV_MARKERS
           and k not in (local_guard.ALLOW_ENV, local_guard.ON_COLAB_ENV)}
    with mock.patch.dict(os.environ, env, clear=True), \
            mock.patch.object(local_guard, "_mem", return_value=dict(ROOMY)), \
            mock.patch.object(local_guard, "on_colab", return_value=False):
        local_guard.guard("test-job", **kw)


class CapsTest(unittest.TestCase):
    def test_caps_are_the_documented_ones(self):
        for name, value in EXPECTED_CAPS.items():
            self.assertEqual(getattr(local_guard, name), value,
                             f"{name} changed -- update AGENTS.md rule 0 and "
                             f"tests/test_local_guard.py together")

    def test_exit_code_is_not_a_generic_failure(self):
        self.assertEqual(local_guard.EXIT_BLOCKED, 3)


class ThresholdTest(unittest.TestCase):
    def test_smoke_and_quick_costs_pass(self):
        self.assertIsNone(local_guard.heavy_reason(
            n_cells=216, m_train=6, n_starts=1))          # smoke
        self.assertIsNone(local_guard.heavy_reason(
            n_cells=1000, m_train=12, n_starts=1))        # quick
        self.assertIsNone(local_guard.heavy_reason())     # unconstrained call

    def test_each_knob_trips_on_its_own(self):
        cases = [
            dict(n_cells=8_193),
            dict(m_train=17),
            dict(n_scen=257),
            dict(n_starts=2),
        ]
        for kw in cases:
            with self.subTest(**kw):
                self.assertIsNotNone(local_guard.heavy_reason(**kw))

    def test_a_128_scenario_re_score_on_the_paper_grid_is_allowed(self):
        # SCRIPTS/certify_gpu.py --card local --scenarios 128 is a real smoke
        # test: 4,096 cells, one solve per scenario, no search.
        self.assertIsNone(local_guard.heavy_reason(n_cells=4096, n_scen=128))


class GuardTest(unittest.TestCase):
    def test_heavy_job_exits_3_with_a_readable_banner(self):
        with self.assertRaises(SystemExit) as cm:
            _guard(n_cells=32768, m_train=64, n_starts=3)
        self.assertEqual(cm.exception.code, local_guard.EXIT_BLOCKED)

    def test_banner_names_the_alternatives(self):
        import io
        from contextlib import redirect_stderr

        buf = io.StringIO()
        with self.assertRaises(SystemExit), redirect_stderr(buf):
            _guard(n_cells=32768)
        msg = buf.getvalue()
        for needle in ("BLOCKED", "run_detached_colab.py", "colab_runner.py",
                       "AGENTS.md", "nothing was computed"):
            self.assertIn(needle, msg)

    def test_smoke_job_passes_silently(self):
        _guard(n_cells=216, m_train=6, n_starts=1)  # no exception

    def test_a_swapping_machine_refuses_even_a_quick_job(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(local_guard, "on_colab", return_value=False), \
                mock.patch.object(local_guard, "_mem",
                                  return_value={"total_gb": 8.0, "free_gb": 0.20}):
            with self.assertRaises(SystemExit) as cm:
                local_guard.guard("test-job", n_cells=1_000)
        self.assertEqual(cm.exception.code, local_guard.EXIT_BLOCKED)

    def test_a_tiny_job_is_never_refused_for_ram(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(local_guard, "on_colab", return_value=False), \
                mock.patch.object(local_guard, "_mem",
                                  return_value={"total_gb": 8.0, "free_gb": 0.05}):
            local_guard.guard("test-job", n_cells=216)  # smoke size: allowed

    def test_a_runtime_stands_aside(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(local_guard, "on_colab", return_value=True):
            local_guard.guard("test-job", n_cells=262144, m_train=64, n_starts=3)

    def test_escape_hatch_allows_one_heavy_launch(self):
        with mock.patch.dict(os.environ, {local_guard.ALLOW_ENV: "1"}, clear=True), \
                mock.patch.object(local_guard, "on_colab", return_value=False):
            local_guard.guard("test-job", n_cells=32768)

    def test_env_markers_are_recognised(self):
        for marker in local_guard.COLAB_ENV_MARKERS:
            with self.subTest(marker=marker):
                with mock.patch.dict(os.environ, {marker: "1"}, clear=True), \
                        mock.patch.dict(sys.modules, {}), \
                        mock.patch.object(local_guard.Path, "is_dir",
                                          return_value=False):
                    os.environ.pop(local_guard.ON_COLAB_ENV, None)
                    self.assertTrue(local_guard.on_colab())


class PresetTest(unittest.TestCase):
    """The whole point: no shipping preset above `quick` may run locally."""

    ALLOWED = {"smoke", "quick"}

    @classmethod
    def setUpClass(cls):
        import full3D_colab_run as f3d

        cls.presets = sorted(f3d.PRESETS)

    def test_every_preset_is_classified(self):
        self.assertIn("paperGPU_2001", self.presets)
        for name in self.presets:
            cells, m_train, n_starts = local_guard.preset_cost(name)
            why = local_guard.heavy_reason(n_cells=cells, m_train=m_train,
                                           n_starts=n_starts)
            with self.subTest(preset=name):
                if name in self.ALLOWED:
                    self.assertIsNone(why, f"{name} must stay runnable locally")
                else:
                    self.assertIsNotNone(why, f"{name} must be refused locally")

    def test_run_us_is_blocked_before_anything_is_allocated(self):
        import tempfile

        import full3D_colab_run as f3d

        cfg = f3d.build_config("paperGPU", {})
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(local_guard, "on_colab", return_value=False), \
                mock.patch.object(local_guard, "_mem", return_value=dict(ROOMY)), \
                tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                f3d.run(cfg, Path(tmp), budget_s=1.0, plots=False,
                        zip_results=False)
        self.assertEqual(cm.exception.code, local_guard.EXIT_BLOCKED)


class CliTest(unittest.TestCase):
    def _run(self, *args, env=None):
        return subprocess.run([sys.executable, str(ROOT / "local_guard.py"), *args],
                              capture_output=True, text=True, env=env, timeout=180)

    def test_cli_reports_a_blocked_preset(self):
        env = {k: v for k, v in os.environ.items()
               if k not in local_guard.COLAB_ENV_MARKERS}
        env.pop(local_guard.ALLOW_ENV, None)
        res = self._run("--preset", "paperGPU_2001", env=env)
        self.assertEqual(res.returncode, local_guard.EXIT_BLOCKED, res.stderr)
        self.assertIn("BLOCKED", res.stdout)

    def test_cli_reports_the_local_cap_it_uses(self):
        try:
            import psutil  # type: ignore

            if psutil.virtual_memory().available / 2**30 < 0.7:
                self.skipTest("machine is nearly out of RAM; the floor would fire")
        except ImportError:
            pass
        res = self._run("--cells", "500", "--m-train", "4")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("allowed locally", res.stdout)


if __name__ == "__main__":
    unittest.main()
