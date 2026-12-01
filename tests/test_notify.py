"""Tests for SCRIPTS/notify.py and SCRIPTS/notify_runs.py.

The notifier must never be able to break a simulation, so the important
properties are: credentials resolve from env or a JSON file, an unconfigured
machine is a silent no-op (not an exception), a network failure returns False,
and the watcher only reports a run once and only on a real end-of-run marker.
"""

import importlib.util
import io
import json
import sys
import urllib.parse
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.error import URLError

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "SCRIPTS"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


notify = _load("notify")
notify_runs = _load("notify_runs")


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestCredentials(unittest.TestCase):
    def test_env_wins(self):
        with mock.patch.dict("os.environ",
                             {"TELEGRAM_BOT_TOKEN": "t0k", "TELEGRAM_CHAT_ID": "42"}):
            self.assertEqual(notify.credentials(), ("t0k", "42"))

    def test_incomplete_env_is_ignored(self):
        with mock.patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "t0k"},
                             clear=False):
            import os
            os.environ.pop("TELEGRAM_CHAT_ID", None)
            with mock.patch.object(notify, "CONFIG_CANDIDATES", ()):
                self.assertIsNone(notify.credentials())

    def test_config_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tg.json"
            path.write_text(json.dumps({"bot_token": "abc", "chat_id": 7}),
                            encoding="utf-8")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(notify.credentials(path), ("abc", "7"))

    def test_bad_json_is_skipped(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tg.json"
            path.write_text("{not json", encoding="utf-8")
            with mock.patch.dict("os.environ", {}, clear=True):
                with mock.patch.object(notify, "CONFIG_CANDIDATES", ()):
                    self.assertIsNone(notify.credentials(path))


class TestSend(unittest.TestCase):
    def test_no_credentials_returns_false_without_raising(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch.object(notify, "CONFIG_CANDIDATES", ()):
                self.assertFalse(notify.send("hello", quiet=True))

    def test_posts_to_the_bot_api(self):
        captured = {}

        def fake_urlopen(url, data, timeout=0):
            captured["url"] = url
            captured["data"] = data
            return _FakeResponse(b'{"ok": true}')

        with mock.patch.dict("os.environ",
                             {"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "9"}):
            with mock.patch("urllib.request.urlopen", fake_urlopen):
                self.assertTrue(notify.send("run done"))
        self.assertIn("/botT/sendMessage", captured["url"])
        self.assertIn(b"chat_id=9", captured["data"])
        self.assertIn(b"run+done", captured["data"])

    def test_network_error_returns_false(self):
        def boom(*a, **k):
            raise URLError("no route")

        with mock.patch.dict("os.environ",
                             {"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "9"}):
            with mock.patch("urllib.request.urlopen", boom):
                self.assertFalse(notify.send("x", quiet=True))

    def test_dry_run_needs_no_credentials(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch.object(notify, "CONFIG_CANDIDATES", ()):
                self.assertTrue(notify.send("body", dry_run=True))

    def test_clip_keeps_messages_under_the_api_limit(self):
        self.assertLessEqual(len(notify._clip("x" * 9000)), 4000)


class TestWatcher(unittest.TestCase):
    def test_success_markers(self):
        for line in ("results -> out3d_colab/run_x  (1234.5s)",
                     "[3d] 16:20:50 zipped -> .../colab3d_results.zip"):
            self.assertTrue(notify_runs.match_any(notify_runs.SUCCESS_PATTERNS, line))

    def test_budget_and_log_lines_are_not_markers(self):
        for line in ("[3d] 19:51:11 budget 5400s clamps max_evals 400 -> 66",
                     "[3d] 20:22:36     -> f=3.543e+08 nit=7 evals=66"):
            self.assertFalse(notify_runs.match_any(notify_runs.SUCCESS_PATTERNS, line))

    def test_failure_markers(self):
        for line in ("Traceback (most recent call last):",
                     "RuntimeError: Connection was lost",
                     "giving up after 10 attempts"):
            self.assertTrue(notify_runs.match_any(notify_runs.FAILURE_PATTERNS, line))

    def test_message_carries_the_headline_numbers(self):
        lines = [
            "[3d] 19:44:52 grid 64x128x16 = 131072 cells (3.1 x 3.1 x 1.2 m)",
            "[3d] 19:51:11 budget 5400s clamps max_evals 400 -> 66",
            "q* = [0.0, 22.2, 0.0] m3/d (total 22.2 m3/d, 1 active)",
            "test reliability = 0.961   mean cleanup = 141 d",
            "results -> out3d_colab/run_x  (8193.5s)",
        ]
        msg = notify_runs.build_message("T4 big", "ok", lines)
        self.assertIn("T4 big: finished", msg)
        self.assertIn("q* = [0.0, 22.2, 0.0]", msg)
        self.assertIn("reliability = 0.961", msg)
        self.assertNotIn("--- last lines ---", msg)

    def test_failure_message_says_failed(self):
        msg = notify_runs.build_message("A100", "fail",
                                        ["RuntimeError: boom"])
        self.assertIn("FAILED", msg)

    def test_parse_watch_label(self):
        label, path = notify_runs.parse_watch("T4 big=out3d_colab/x.log")
        self.assertEqual(label, "T4 big")
        self.assertEqual(path, ROOT / "out3d_colab" / "x.log")

    def test_watched_only_fires_on_new_bytes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.log"
            path.write_text("old results -> out3d_colab/run_old (1s)\n",
                            encoding="utf-8")
            w = notify_runs.Watched("x", path, from_start=False)
            self.assertEqual(w.poll(), (None, ""))       # existing text ignored
            with path.open("a", encoding="utf-8") as fh:
                fh.write("results -> out3d_colab/run_new (2s)\n")
            event, line = w.poll()
            self.assertEqual(event, "ok")
            self.assertIn("run_new", line)
            self.assertEqual(w.poll(), (None, ""))       # no repeat


class ReplyMarkupIsPassedThrough(unittest.TestCase):
    """Buttons are sent as a JSON-encoded reply_markup field."""

    ENV = {"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "9"}

    def _capture(self, **kwargs):
        captured = {}

        def fake_urlopen(url, data, timeout=0):
            captured["data"] = data
            return _FakeResponse(b'{"ok": true}')

        with mock.patch.dict("os.environ", self.ENV):
            with mock.patch("urllib.request.urlopen", fake_urlopen):
                ok = notify.send("hi", quiet=True, **kwargs)
        self.assertTrue(ok)
        return dict(urllib.parse.parse_qsl(captured["data"].decode("utf-8")))

    def test_payload_carries_the_keyboard(self):
        kb = {"inline_keyboard": [[{"text": "Jobs", "callback_data": "jobs"}]]}
        fields = self._capture(reply_markup=kb)
        self.assertEqual(json.loads(fields["reply_markup"]), kb)

    def test_no_markup_means_no_field(self):
        self.assertNotIn("reply_markup", self._capture())


if __name__ == "__main__":
    unittest.main()
