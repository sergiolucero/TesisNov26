"""Tests for the VPS deployment bot (SCRIPTS/telegram_bot_do.py).

Skipped entirely when python-telegram-bot is not installed: the workstation bot
is the stdlib one and must keep working without that dependency.

Nothing here touches the network.  The handlers are called with the same shapes
python-telegram-bot passes (``update.effective_chat``, ``context.args``), and the
sender is a recorded stub.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent

try:
    import telegram  # noqa: F401
    HAVE_PTB = True
except ModuleNotFoundError:      # pragma: no cover - deployment without PTB
    HAVE_PTB = False


def _load():
    os.environ["TELEGRAM_BOT_TOKEN"] = "123:test"
    os.environ["TELEGRAM_ALLOW"] = "1022593114"
    os.environ.setdefault("TESIS_ROOT", str(ROOT))
    spec = importlib.util.spec_from_file_location(
        "telegram_bot_do", ROOT / "SCRIPTS" / "telegram_bot_do.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["telegram_bot_do"] = module
    spec.loader.exec_module(module)
    return module


class FakeMessage:
    def __init__(self):
        self.sent = []

    async def reply_text(self, text, **kwargs):
        self.sent.append(text)
        return SimpleNamespace(message_id=1)


def _update(chat_id=1022593114, text="/help"):
    message = FakeMessage()
    chat = SimpleNamespace(id=chat_id, type="private")
    return SimpleNamespace(effective_chat=chat, effective_message=message,
                           message=message, text=text), message


def _context(args=None):
    return SimpleNamespace(args=list(args or []), bot=None)


@unittest.skipUnless(HAVE_PTB, "python-telegram-bot not installed")
class DeploymentBotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = _load()

    def setUp(self):
        # Inject the transport: _send() talks to this instead of Telegram.
        self.sent = []

        class StubBot:
            async def send_message(_self, **kwargs):
                self.sent.append(kwargs["text"])
                return SimpleNamespace(message_id=1)

        self.bot._BOT = StubBot()

    def tearDown(self):
        self.bot._BOT = None

    def run_coro(self, coro):
        return asyncio.run(coro)

    def test_application_builds_with_the_whole_command_surface(self):
        app = self.bot.build_application()
        commands = set()
        for group in app.handlers.values():
            for handler in group:
                commands.update(getattr(handler, "commands", set()))
        # PTB stores them lower-case, without the slash.
        self.assertTrue({"help", "start", "launch", "jobs", "runs", "status",
                         "logs", "presets", "ping", "id", "auth", "stop"} <= commands)

    def test_keyboard_is_the_shared_table(self):
        markup = self.bot._keyboard()
        labels = [b.text for row in markup.inline_keyboard for b in row]
        self.assertEqual(labels, [label for label, _ in self.bot.tb.BUTTONS])
        data = [b.callback_data for row in markup.inline_keyboard for b in row]
        self.assertEqual(set(data), self.bot.tb.BUTTON_COMMANDS)

    def test_allow_list_is_enforced_and_fails_closed(self):
        self.assertTrue(self.bot._authorised(1022593114))
        self.assertFalse(self.bot._authorised(999))
        self.assertFalse(self.bot._authorised(None))

    def test_stranger_gets_silence(self):
        update, message = _update(chat_id=999)
        self.run_coro(self.bot.cmd_help(update, _context()))
        self.assertEqual(message.sent, [])
        self.assertEqual(self.sent, [])

    def test_help_reaches_an_allowed_chat_with_the_extra_lines(self):
        update, message = _update()
        self.run_coro(self.bot.cmd_help(update, _context()))
        self.assertEqual(len(self.sent), 1)
        self.assertIn("/launch", self.sent[0])
        self.assertIn("only one process may poll", self.sent[0].lower())

    def test_presets_lists_every_whitelisted_preset(self):
        update, message = _update(text="/presets")
        self.run_coro(self.bot.cmd_presets(update, _context()))
        for preset in self.bot.tb.PRESETS:
            self.assertIn(preset, self.sent[0])

    def test_bad_launch_is_refused_without_registering_a_run(self):
        update, message = _update(text="/launch paperGPU A100; rm -rf /")
        before = dict(self.bot.REGISTRY.runs)
        self.run_coro(self.bot._launch(update, _context(
            ["paperGPU", "A100;", "rm", "-rf", "/"])))
        self.assertEqual(dict(self.bot.REGISTRY.runs), before)
        self.assertIn("not doing that", self.sent[0])

    def test_unknown_gpu_is_refused(self):
        update, message = _update(text="/launch smoke V100")
        self.run_coro(self.bot._launch(update, _context(["smoke", "V100"])))
        self.assertIn("unknown GPU", self.sent[0])

    def test_metrics_summary_reads_the_nested_schema(self):
        label = "_test_metrics_label"
        outdir = ROOT / "out3d_colab" / label
        outdir.mkdir(parents=True, exist_ok=True)
        payload = {"wall_clock_s": 123.4,
                   "opt": {"q_star": [0, 12.5, 0], "total_pumping": 12.5,
                           "active_wells": 1,
                           "train": {"reliability": 0.98},
                           "test": {"reliability": 0.96}}}
        path = outdir / "metrics.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            text = self.bot._metrics_summary(label)
        finally:
            path.unlink()
            outdir.rmdir()
        self.assertIn("12.50 total", text)
        self.assertIn("0.96", text)
        self.assertIn("123 s", text)

    def test_missing_metrics_is_silent_not_fatal(self):
        self.assertEqual(self.bot._metrics_summary("does_not_exist"), "")

    def test_id_answers_without_authorisation(self):
        update, message = _update(chat_id=424242)
        self.run_coro(self.bot.cmd_id(update, _context()))
        self.assertIn("424242", message.sent[0])
        self.assertIn("whitelisted: no", message.sent[0])


class CredentialSources(unittest.TestCase):
    """Env first, then <repo>/.telegram.json -- never a hard-coded secret."""

    def _load_with(self, creds, env):
        if str(ROOT / "SCRIPTS") not in sys.path:
            sys.path.insert(0, str(ROOT / "SCRIPTS"))
        import notify
        original = notify.credentials
        notify.credentials = lambda *a, **k: creds
        keys = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOW")
        saved = {k: os.environ.pop(k, None) for k in keys}
        os.environ.update(env)
        try:
            spec = importlib.util.spec_from_file_location(
                "telegram_bot_do_creds", ROOT / "SCRIPTS" / "telegram_bot_do.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["telegram_bot_do_creds"] = module
            spec.loader.exec_module(module)
            return module
        finally:
            notify.credentials = original
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    @unittest.skipUnless(HAVE_PTB, "python-telegram-bot not installed")
    def test_credential_file_supplies_token_and_allow_list(self):
        module = self._load_with(("123:file", "1022593114"), {})
        self.assertEqual(module.TOKEN, "123:file")
        self.assertEqual(module.ALLOWED, {1022593114})
        self.assertTrue(module._authorised(1022593114))

    @unittest.skipUnless(HAVE_PTB, "python-telegram-bot not installed")
    def test_environment_overrides_the_file(self):
        module = self._load_with(("123:file", "1022593114"),
                                 {"TELEGRAM_BOT_TOKEN": "999:env",
                                  "TELEGRAM_ALLOW": "5, 6"})
        self.assertEqual(module.TOKEN, "999:env")
        self.assertEqual(module.ALLOWED, {5, 6})
        self.assertFalse(module._authorised(1022593114))

    @unittest.skipUnless(HAVE_PTB, "python-telegram-bot not installed")
    def test_nothing_configured_fails_closed(self):
        module = self._load_with(None, {})
        self.assertEqual(module.TOKEN, "")
        self.assertEqual(module.ALLOWED, set())
        self.assertFalse(module._authorised(1022593114))


if __name__ == "__main__":
    unittest.main()
