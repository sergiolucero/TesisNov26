"""Tests for the Colab accelerator probe (no GPU, no network, no CLI).

The probe's whole job is classification and cleanup, so both are tested with an
injected runner: every case below is a real output string this project has
actually received from `colab new`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "SCRIPTS" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe = _load("colab_gpu_probe")


class FakeRunner:
    """Records argv and replays (rc, stdout, stderr) per command kind."""

    def __init__(self, replies: dict[str, tuple[int, str]]):
        self.replies = replies
        self.calls: list[list[str]] = []

    def __call__(self, cmd, capture_output=True, text=True, timeout=None):
        self.calls.append(list(cmd))
        key = next((k for k in self.replies if k in cmd), None)
        if key is None:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        rc, out = self.replies[key]
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")

    def commands_matching(self, token: str) -> list[list[str]]:
        return [c for c in self.calls if token in c]


READY = "[colab] Creating session '745dad'...\n[colab] Session READY.\n"


class ClassifyTest(unittest.TestCase):
    """Every signature is a failure mode this project has hit for real."""

    def test_ready_means_available(self):
        self.assertEqual(probe.classify(0, READY)[0], "available")

    def test_zero_exit_without_session_is_not_success(self):
        verdict, why = probe.classify(0, "[colab] Creating session '...'\n")
        self.assertEqual(verdict, "unknown")
        self.assertIn("no session id", why)

    def test_entitlement_rejection(self):
        verdict, _ = probe.classify(
            1, "[colab] Backend rejected accelerator 'A100'. You may not have quota "
               "or entitlement for this accelerator on your account.")
        self.assertEqual(verdict, "no-entitlement")

    def test_service_unavailable(self):
        verdict, why = probe.classify(
            1, "colab_cli.errors.ColabRequestError: Failed to issue request POST "
               "https://colab.research.google.com/tun/m/assign: Service Unavailable")
        self.assertEqual(verdict, "capacity-503")
        self.assertIn("retry later", why)

    def test_allocation_refused_is_a_stale_session(self):
        verdict, why = probe.classify(1, "Allocation refused (precondition failed)")
        self.assertEqual(verdict, "stale-session")
        self.assertIn("stop", why)

    def test_auth_failure(self):
        for text in ("DefaultCredentialsError: could not find credentials",
                     "invalid_grant: Token has been expired or revoked",
                     "reauth related error (invalid_rapt)"):
            self.assertEqual(probe.classify(1, text)[0], "auth", text)

    def test_timeout_is_its_own_verdict(self):
        self.assertEqual(probe.classify(124, "")[0], "timeout")

    def test_launcher_crash_is_not_a_missing_dll(self):
        # 0xC0000135 from a mis-fired .bat retry loop: the CLI never started.
        self.assertEqual(probe.classify(-1073741502, "")[0], "launcher")

    def test_unrecognised_failure_is_kept_as_error(self):
        verdict, why = probe.classify(7, "something new happened")
        self.assertEqual(verdict, "error")
        self.assertIn("rc=7", why)


class ProbeOneTest(unittest.TestCase):

    def test_success_stops_the_session_with_the_same_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "probe_t4.json"
            run = FakeRunner({"new": (0, READY), "stop": (0, "Session terminated.")})
            row = probe.probe_one(["colab"], "T4", cfg, "oauth2", 60, False, run)

        self.assertEqual(row["verdict"], "available")
        self.assertEqual(row["session"], "745dad")
        self.assertTrue(row["stopped"])
        stops = run.commands_matching("stop")
        self.assertEqual(len(stops), 1)
        # ''stop'' must carry the creating config, or the CLI answers "not found"
        # while the runtime keeps holding the GPU slot.
        self.assertIn(str(cfg), stops[0])
        self.assertIn("745dad", stops[0])

    def test_keep_leaves_the_session_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (0, READY)})
            row = probe.probe_one(["colab"], "T4", Path(tmp) / "c.json",
                                  "oauth2", 60, True, run)
        self.assertFalse(row["stopped"])
        self.assertEqual(run.commands_matching("stop"), [])

    def test_failed_stop_falls_back_to_the_config_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (0, READY),
                              "stop": (1, "Session '745dad' not found.")})
            row = probe.probe_one(["colab"], "T4", Path(tmp) / "c.json",
                                  "oauth2", 60, False, run)
        stops = run.commands_matching("stop")
        self.assertEqual(len(stops), 2)
        self.assertNotIn("-s", stops[1])  # second try: whatever the config holds
        self.assertFalse(row["stopped"])

    def test_failure_is_recorded_with_its_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (1, "Service Unavailable")})
            row = probe.probe_one(["colab"], "A100", Path(tmp) / "c.json",
                                  "oauth2", 60, False, run)
        self.assertEqual(row["verdict"], "capacity-503")
        self.assertIsNone(row["session"])


class MainTest(unittest.TestCase):

    def test_exit_code_zero_when_any_accelerator_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (0, READY)})
            rc = probe.main(["--gpus", "T4,A100", "--pause", "0",
                             "--state-dir", tmp], runner=run, colab=["colab"])
        self.assertEqual(rc, 0)

    def test_exit_code_two_when_none_are(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (1, "Service Unavailable")})
            rc = probe.main(["--gpus", "T4", "--pause", "0", "--state-dir", tmp],
                            runner=run, colab=["colab"])
        self.assertEqual(rc, 2)

    def test_auth_failure_stops_the_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = FakeRunner({"new": (1, "DefaultCredentialsError")})
            rc = probe.main(["--gpus", "T4,L4,A100", "--pause", "0",
                             "--state-dir", tmp], runner=run, colab=["colab"])
        self.assertEqual(rc, 3)
        self.assertEqual(len(run.commands_matching("new")), 1)

    def test_json_report_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.json"
            run = FakeRunner({"new": (0, READY)})
            probe.main(["--gpus", "T4", "--pause", "0", "--state-dir", tmp,
                        "--json", str(out)], runner=run, colab=["colab"])
            data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["rows"][0]["verdict"], "available")
        self.assertIn("probed_at", data)

    def test_dry_run_touches_nothing(self):
        run = FakeRunner({})
        rc = probe.main(["--dry-run", "--gpus", "T4"], runner=run, colab=["colab"])
        self.assertEqual(rc, 0)
        self.assertEqual(run.commands_matching("new"), [])


if __name__ == "__main__":
    unittest.main()
