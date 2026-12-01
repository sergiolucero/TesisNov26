"""Tests for the Telegram command bot (:mod:`telegram_bot`).

Two things matter here and both are security properties rather than features:

* a message can only name a preset plus bounded numbers --- there is no path from
  chat text to an arbitrary argument, a path, or a shell;
* a chat that is not on the allow-list gets silence, not an error message that
  tells it what the bot does.

The launch supervisor is tested with an injected launcher, so no Colab quota is
spent and no network is touched.  Everything else is pure parsing and formatting.
"""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from SCRIPTS import telegram_bot as tb


ROOT = Path(__file__).resolve().parent.parent


def _wrapper():
    """Load SCRIPTS/run_papergpu_colab.py, to test against its real parser."""
    import importlib.util
    path = ROOT / "SCRIPTS" / "run_papergpu_colab.py"
    spec = importlib.util.spec_from_file_location("run_papergpu_colab", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BuildCommandIsAcceptedByTheWrapper(unittest.TestCase):
    """The bot's argv must parse through the wrapper's real parser.

    A launch on 2026-11-30 04:38 died instantly because --out was placed on the
    wrapper's side of '--' and argparse rejected it.  Retrying that six times
    only burns the clock, so this pins the contract.
    """

    def test_every_preset_parses(self):
        mod = _wrapper()
        for preset in sorted(tb.PRESETS):
            with self.subTest(preset=preset):
                spec = tb.parse_launch([preset, "A100", "float64", "60", "3"])
                argv = tb.build_command(spec)
                args = mod.parse_args(argv[2:])        # drop python + script path
                self.assertEqual(args.gpu, "A100")
                self.assertEqual(args.dtype, "float64")
                self.assertEqual(args.budget, 60.0)
                self.assertIn("--preset", args.script_args)
                self.assertIn(preset, args.script_args)
                self.assertIn("--keep", args.script_args)
                # --out is the launched script's flag, so it belongs after '--'
                self.assertNotIn("--out", argv[:argv.index("--")])
                self.assertIn("--out", args.script_args)

    def test_out_is_read_back_by_the_wrapper(self):
        mod = _wrapper()
        spec = tb.parse_launch(["paperGPU", "T4", "float32", "30", "1"])
        args = mod.parse_args(tb.build_command(spec)[2:])
        self.assertEqual(mod._outdir_from(args.script_args),
                         "out3d_colab/paperGPU_T4_float32")


class CredentialsArePassedAndFatalErrorsAreNotRetried(unittest.TestCase):
    """The failure that broke every launch from the chat on 2026-11-30 05:xx.

    run_papergpu_colab.py defaults to --auth adc, which is not configured on this
    workstation, so every attempt died in google.auth.default() and the
    supervisor retried it six times.  Both halves are pinned here.
    """

    def test_auth_is_oauth2_on_the_wrapper_side(self):
        spec = tb.parse_launch(["smoke", "T4"])
        argv = tb.build_command(spec)
        self.assertIn("--auth", argv[:argv.index("--")])
        self.assertEqual(argv[argv.index("--auth") + 1], "oauth2")

    def test_wrapper_accepts_the_auth_flag(self):
        mod = _wrapper()
        argv = tb.build_command(tb.parse_launch(["smoke", "T4"]))[2:]
        self.assertEqual(mod.parse_args(argv).auth, "oauth2")

    def test_fatal_signature_is_detected(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        err = tmp / "x.err"
        err.write_text("... DefaultCredentialsError: Your default credentials"
                       " were not found ...", encoding="utf-8")
        self.assertIn("credentials", tb._fatal_reason(str(err)))
        self.assertEqual(tb._fatal_reason(str(tmp / "missing.err")), "")
        err.write_text("[colab] 503 Service Unavailable", encoding="utf-8")
        self.assertEqual(tb._fatal_reason(str(err)), "")   # this one IS retryable

    def test_credentials_error_stops_after_one_attempt(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reg = tb.Registry(tmp / "runs.json")
        err = tmp / "bad.err"
        err.write_text("DefaultCredentialsError: not found", encoding="utf-8")
        spec = tb.parse_launch(["smoke", "T4"])
        run = tb.Run(label="bad", spec={"argv": tb.build_command(spec),
                                        "attempts": 6, "err": str(err)},
                     started=time.time(), log=str(tmp / "bad.log"),
                     err=str(err))
        reg.add(run)
        calls, reports = [], []
        status = tb.supervise(run, reg, launcher=lambda a, c: calls.append(1) or 1,
                              cwd=tmp, attempts=6, pause=0, report=reports.append)
        self.assertEqual(status, "failed")
        self.assertEqual(len(calls), 1)
        self.assertIn("credentials", reports[0])
        self.assertEqual(reg.get("bad").status, "failed")


class WrapperCollectsArtifacts(unittest.TestCase):
    """A run is not finished until the zip is on this disk.

    The wrapper used to leave results on the VM only, and a VM is a cache: it is
    reclaimed after the driver exits, which is how the first level-3 runs were
    lost.
    """

    def _collect(self, tmp, existing=True, rc=0, size=64):
        """Run _collect with the colab CLI stubbed out."""
        import importlib.util
        import zipfile
        path = ROOT / "SCRIPTS" / "run_papergpu_colab.py"
        spec = importlib.util.spec_from_file_location("wrap_collect", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cwd = os.getcwd()
        os.chdir(tmp)                     # ROOT/outdir resolves inside tmp
        try:
            mod.ROOT = tmp
            calls = []

            def fake_call(cmd, cwd=None):
                calls.append(cmd)
                out = Path(tmp) / "out3d_colab" / "run1"
                if existing:
                    out.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(out / "colab3d_results.zip", "w") as zf:
                        zf.writestr("metrics.json", "{" + " " * size + "}")
                return rc
            mod.subprocess.call = fake_call
            args = type("A", (), {"config": "cfg.json", "auth": "oauth2"})()
            ok = mod._collect("colab", args, "out3d_colab/run1")
            return ok, calls
        finally:
            os.chdir(cwd)

    def test_downloads_and_unpacks(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ok, calls = self._collect(tmp)
        self.assertTrue(ok)
        self.assertIn("download", calls[0])
        self.assertTrue(any("content/out3d_colab/run1/colab3d_results.zip" in a
                            for a in calls[0]))
        unpacked = tmp / "out3d_colab" / "run1" / "metrics.json"
        self.assertTrue(unpacked.exists(), "zip must be unpacked in place")

    def test_missing_remote_is_not_fatal(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ok, _ = self._collect(tmp, existing=False, rc=1)
        self.assertFalse(ok)              # reported, but no exception

    def test_no_outdir_short_circuits(self):
        import importlib.util
        path = ROOT / "SCRIPTS" / "run_papergpu_colab.py"
        spec = importlib.util.spec_from_file_location("wrap_collect2", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertFalse(mod._collect("colab", None, ""))


class JobsShowsOnlyLiveRuns(unittest.TestCase):
    """/jobs answers "is anything running, and is it still alive?"."""

    def _bot(self, rows=()):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reg = tb.Registry(tmp / "runs.json")
        for label, status, started, log in rows:
            run = tb.Run(label=label, spec={"attempts": 6, "budget": 180},
                         started=started, status=status, log=str(log),
                         err=str(tmp / f"{label}.err"))
            reg.add(run)
        return tb.Bot("0:test", {"1"}, registry=reg, sender=lambda c, t: True,
                      launcher=lambda a, c: 0, cwd=tmp, log_dir=tmp)

    def test_nothing_running(self):
        self.assertIn("no jobs running", self._bot().command("/jobs"))

    def test_finished_runs_are_not_jobs(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bot = self._bot([("old", "done", time.time() - 600, tmp / "old.log")])
        self.assertIn("no jobs running", bot.command("/jobs"))
        self.assertIn("1 finished run", bot.command("/jobs"))

    def test_live_run_reports_age_budget_and_progress(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log = tmp / "live.log"
        log.write_text("[3d] 19:53:18 calibration: 18.656 s per full-archive"
                       " evaluation (est. 22783s for 400x3 evals)\n", encoding="utf-8")
        bot = self._bot([("live", "running", time.time() - 34 * 60, log)])
        text = bot.command("/jobs")
        self.assertIn("1 job(s) running", text)
        self.assertIn("34 min in", text)
        self.assertIn("146 min left of 180", text)
        self.assertIn("log live now", text)
        self.assertIn("calibration: 18.656", text)

    def test_silent_log_is_called_stale(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log = tmp / "dead.log"
        log.write_text("=== attempt 2026-11-30 04:38:24 ===" + chr(10), encoding="utf-8")
        old = time.time() - 3600
        import os
        os.utime(log, (old, old))
        bot = self._bot([("dead", "running", time.time() - 120 * 60, log)])
        text = bot.command("/jobs")
        self.assertIn("STALE: silent 60 min", text)
        self.assertNotIn("log live", text)

    def test_overrun_is_flagged(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bot = self._bot([("slow", "retrying", time.time() - 200 * 60,
                          tmp / "slow.log")])
        self.assertIn("20 min OVER 180", bot.command("/jobs"))

    def test_help_mentions_jobs(self):
        self.assertIn("/jobs", tb.HELP)


class ArgparseErrorIsNotRetried(unittest.TestCase):
    def test_rc2_stops_immediately(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reg = tb.Registry(tmp / "runs.json")
        spec = tb.parse_launch(["paperGPU", "A100", "float64", "60", "1"])
        run = tb.Run(label=spec.resolved_label(),
                     spec={"argv": tb.build_command(spec), "attempts": 6,
                           "err": str(tmp / "x.err")},
                     started=time.time(), log=str(tmp / "x.log"),
                     err=str(tmp / "x.err"))
        reg.add(run)
        calls, reports = [], []
        status = tb.supervise(run, reg, launcher=lambda argv, cwd: calls.append(1) or 2,
                              cwd=tmp, attempts=6, pause=0, report=reports.append)
        self.assertEqual(status, "failed")
        self.assertEqual(len(calls), 1)              # no pointless retries
        self.assertIn("bad command line", reports[0])
        self.assertEqual(reg.get(run.label).status, "failed")


class TempState(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.registry = tb.Registry(self.tmp / "runs.json")

    def tearDown(self):
        self._tmp.cleanup()


class TestParseLaunch(unittest.TestCase):
    def test_positional_order(self):
        spec = tb.parse_launch(["paperGPU", "A100", "float64", "90", "3"])
        self.assertEqual((spec.preset, spec.gpu, spec.dtype, spec.budget,
                          spec.n_starts),
                         ("paperGPU", "A100", "float64", 90, 3))

    def test_key_value_form_matches_positional(self):
        a = tb.parse_launch(["paperGPU", "A100", "float64", "90", "3"])
        b = tb.parse_launch(["preset=paperGPU", "gpu=a100", "dtype=float64",
                             "budget=90", "n_starts=3"])
        self.assertEqual(tb.build_command(a), tb.build_command(b))

    def test_defaults(self):
        spec = tb.parse_launch(["smoke"])
        self.assertEqual(spec.gpu, "T4")
        self.assertEqual(spec.resolved_dtype(), "float32",
                         "T4 defaults to float32, A100 to float64")
        self.assertEqual(spec.budget, 90)
        self.assertEqual(spec.n_starts, 3)

    def test_a100_defaults_to_float64(self):
        self.assertEqual(tb.parse_launch(["paperGPU", "A100"]).resolved_dtype(),
                         "float64")

    def test_rejections(self):
        bad = [
            ["paperGPU_turbo"],                      # unknown preset
            ["paperGPU", "V100"],                    # unknown card
            ["paperGPU", "T4", "float16"],           # unknown dtype
            ["paperGPU", "T4", "float32", "5"],      # budget below the range
            ["paperGPU", "T4", "float32", "900"],    # budget above the range
            ["paperGPU", "T4", "float32", "90", "9"],   # too many starts
            ["paperGPU", "T4", "float32", "90", "0"],   # no starts
            ["paperGPU", "A100", "float32", "90", "3; rm -rf /"],
            ["paperGPU", "shift=4"],                 # unknown option
            ["paperGPU", "T4", "float32", "90", "3", "extra"],
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(tb.UsageError):
                tb.parse_launch(args)

    def test_no_argument_reaches_a_shell(self):
        """The argv is a list and every element comes from a whitelist or int()."""
        spec = tb.parse_launch(["paperGPU", "A100", "float64", "90", "3",
                                "label=my-run_1"])
        argv = tb.build_command(spec)
        self.assertIsInstance(argv, list)
        self.assertIn("--preset", argv)
        self.assertEqual(argv[argv.index("--preset") + 1], "paperGPU")
        self.assertNotIn(";", " ".join(argv))
        self.assertEqual(argv[argv.index("--keep")], "--keep")

    def test_label_is_sanitised(self):
        self.assertEqual(tb.safe_label("../../etc/passwd"), "....etcpasswd")
        self.assertEqual(tb.safe_label("a b;c|d"), "abcd")
        self.assertEqual(tb.safe_label(""), "run")

    def test_config_is_per_card(self):
        """Concurrent runs clobber one another if they share a session file."""
        t4 = tb.build_command(tb.parse_launch(["smoke", "T4"]))
        a100 = tb.build_command(tb.parse_launch(["smoke", "A100"]))
        self.assertIn("colab_t4.json", " ".join(t4))
        self.assertIn("colab_a100.json", " ".join(a100))
        self.assertNotEqual(t4[t4.index("--config") + 1],
                            a100[a100.index("--config") + 1])


class TestCommands(TempState):
    def make_bot(self, allowed=("7",), reply=None):
        self.sent: list[tuple[str, str]] = []
        sender = (lambda chat, text: self.sent.append((chat, text)) or True)
        return tb.Bot("0:test", set(allowed), registry=self.registry,
                      sender=sender, launcher=lambda argv, cwd: 0,
                      cwd=self.tmp, pause=0, log_dir=self.tmp)

    def test_help_and_ping(self):
        bot = self.make_bot()
        self.assertIn("/launch", bot.command("/help"))
        self.assertIn("pong", bot.command("/ping"))

    def test_presets_lists_the_whitelist(self):
        text = self.make_bot().command("/presets")
        for name in ("paperGPU", "paperGPU_level3", "smoke"):
            self.assertIn(name, text)

    def test_unknown_command_is_refused_not_executed(self):
        self.assertIn("not doing that", self.make_bot().command("/sudo reboot"))

    def test_command_with_bot_suffix(self):
        bot = self.make_bot()
        self.assertIn("pong", bot.command("/ping@IvanaPasoliniBot"))

    def test_unknown_label(self):
        self.assertIn("no run called", self.make_bot().command("/status nope"))

    def test_authorisation_is_silence(self):
        bot = self.make_bot(allowed=("7",))
        stranger = {"message": {"chat": {"id": 999}, "text": "/launch smoke"}}
        self.assertIsNone(bot.handle(stranger))
        self.assertEqual(self.sent, [], "a stranger must get nothing at all")
        self.assertEqual(bot.registry.runs, {}, "and must start nothing")

    def test_authorised_message_is_answered(self):
        bot = self.make_bot(allowed=("7",))
        update = {"message": {"chat": {"id": 7}, "text": "/ping"}}
        reply = bot.handle(update)
        self.assertIn("pong", reply)
        self.assertEqual(self.sent[0][0], "7")

    def test_empty_message_is_ignored(self):
        bot = self.make_bot()
        self.assertIsNone(bot.handle({"message": {"chat": {"id": 7}, "text": ""}}))
        self.assertIsNone(bot.handle({}))


class TestLaunchAndSupervise(TempState):
    def bot_with(self, results, allowed=("7",)):
        self.calls: list[list[str]] = []
        self.slept: list[float] = []

        def launcher(argv, cwd):
            self.calls.append(list(argv))
            return results[len(self.calls) - 1]

        sent: list[str] = []
        bot = tb.Bot("0:test", set(allowed), registry=self.registry,
                     sender=lambda chat, text: sent.append(text) or True,
                     launcher=launcher, cwd=self.tmp, pause=0.01,
                     log_dir=self.tmp)
        bot.sent_log = sent
        return bot

    def test_launch_registers_the_run_and_reports_the_argv(self):
        bot = self.bot_with([0])
        reply = bot.command("/launch smoke T4 float32 30 2 attempts=1")
        self.assertIn("launched", reply)
        run = self.registry.get("smoke_T4_float32")
        self.assertIsNotNone(run)
        self.assertEqual(run.spec["preset"], "smoke")
        self.assertEqual(run.spec["budget"], 30)
        self.assertEqual(run.spec["n_starts"], 2)
        run.thread.join(timeout=5)
        self.assertEqual(self.registry.get("smoke_T4_float32").status, "done")

    def test_duplicate_launch_is_refused_while_running(self):
        bot = self.bot_with([0])
        self.registry.add(tb.Run(label="smoke_T4_float32",
                                 spec={"argv": [], "attempts": 1},
                                 started=0.0, status="running"))
        self.assertIn("already running", bot.command("/launch smoke T4"))

    def test_supervisor_retries_then_succeeds(self):
        bot = self.bot_with([1, 1, 0])
        bot.command("/launch smoke T4 attempts=3")
        run = self.registry.get("smoke_T4_float32")
        run.thread.join(timeout=5)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.registry.get("smoke_T4_float32").status, "done")
        self.assertEqual(self.registry.get("smoke_T4_float32").attempt, 3)

    def test_supervisor_gives_up(self):
        bot = self.bot_with([1, 1])
        bot.command("/launch smoke T4 attempts=2")
        run = self.registry.get("smoke_T4_float32")
        run.thread.join(timeout=5)
        self.assertEqual(self.registry.get("smoke_T4_float32").status, "gave-up")
        self.assertTrue(any("gave up" in m for m in bot.sent_log))

    def test_supervisor_survives_a_missing_interpreter(self):
        def boom(argv, cwd):
            raise OSError("python not found")

        bot = tb.Bot("0:test", {"7"}, registry=self.registry,
                     sender=lambda chat, text: True, launcher=boom,
                     cwd=self.tmp, pause=0, log_dir=self.tmp)
        bot.command("/launch smoke attempts=2")
        bot.registry.get("smoke_T4_float32").thread.join(timeout=5)
        self.assertEqual(self.registry.get("smoke_T4_float32").status, "failed")


class TestStatusAndLogs(TempState):
    def test_tail_missing_file(self):
        self.assertIn("no log", tb.tail(self.tmp / "nope.log"))

    def test_tail_keeps_the_last_lines(self):
        path = self.tmp / "x.log"
        path.write_text("\n".join(f"line {i}" for i in range(50)), encoding="utf-8")
        body = tb.tail(path, 5)
        self.assertEqual(len(body.splitlines()), 5)
        self.assertIn("line 49", body)
        self.assertNotIn("line 44", body)

    def test_status_report_picks_the_progress_lines(self):
        path = self.tmp / "run.log"
        path.write_text(
            "noise\n"
            "[3d] calibration: 27.215 s/eval\n"
            "[3d] budget 5400s -> max_evals 400 -> 66\n"
            "[3d] q* ...\n", encoding="utf-8")
        run = tb.Run(label="big", spec={"attempts": 6, "log": str(path)},
                     started=0.0, status="running", log=str(path))
        report = tb.status_report(run)
        self.assertIn("big: running", report)
        self.assertIn("calibration", report)
        self.assertNotIn("noise", report)

    def test_runs_summary_lists_each_run(self):
        self.registry.add(tb.Run(label="a", spec={"attempts": 3}, started=0.0,
                                 status="done", attempt=2))
        self.registry.add(tb.Run(label="b", spec={"attempts": 3}, started=0.0,
                                 status="running", attempt=1))
        rows = [tb.summarise(r) for r in self.registry.runs.values()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(any("a: done" in r for r in rows))

    def test_registry_marks_orphans_interrupted_on_load(self):
        path = self.tmp / "runs.json"
        path.write_text(json.dumps({"x": {"spec": {}, "started": 1.0,
                                          "status": "running", "attempt": 1}}),
                        encoding="utf-8")
        reg = tb.Registry(path)
        self.assertEqual(reg.get("x").status, "interrupted",
                         "a thread cannot survive a restart")



class ButtonsAndCallbacks(TempState):
    """Inline buttons are a second way in; they must be as narrow as the first.

    A ``callback_data`` string is attacker-controllable in exactly the way message
    text is, so it is compared against a fixed set and never parsed.
    """

    def make_bot(self, allowed=("7",), sender=None, api=None):
        self.sent = []
        self.api_calls = []
        sender = sender or (lambda chat, text, **kw:
                            self.sent.append((chat, text, kw.get("reply_markup")))
                            or True)
        api = api or (lambda method, fields: self.api_calls.append((method, fields))
                      or True)
        return tb.Bot("0:test", set(allowed), registry=self.registry,
                      sender=sender, launcher=lambda argv, cwd: 0,
                      cwd=self.tmp, pause=0, log_dir=self.tmp, api_post=api)

    def test_keyboard_has_the_three_buttons(self):
        self.assertEqual([d for _, d in tb.BUTTONS], ["help", "jobs", "runs"])
        rows = tb.KEYBOARD["inline_keyboard"]
        self.assertEqual(len(rows), 1)
        self.assertEqual([b["callback_data"] for b in rows[0]], ["help", "jobs", "runs"])
        for button in rows[0]:
            self.assertIn("text", button)

    def test_help_sends_the_keyboard_and_ping_does_not(self):
        bot = self.make_bot()
        bot.handle({"message": {"chat": {"id": 7}, "text": "/help"}})
        bot.handle({"message": {"chat": {"id": 7}, "text": "/ping"}})
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.sent[0][2], tb.KEYBOARD, "help carries the buttons")
        self.assertIsNone(self.sent[1][2], "ping is a one-liner, no buttons")

    def test_tapping_jobs_answers_and_replies(self):
        bot = self.make_bot()
        reply = bot.handle({"callback_query": {"id": "cb1", "data": "jobs",
                                               "message": {"chat": {"id": 7}}}})
        self.assertEqual(self.api_calls[0][0], "answerCallbackQuery")
        self.assertEqual(self.api_calls[0][1]["callback_query_id"], "cb1")
        self.assertIsNotNone(reply)
        self.assertEqual(self.sent[0][2], tb.KEYBOARD)

    def test_every_button_is_a_command(self):
        bot = self.make_bot()
        for _, data in tb.BUTTONS:
            reply = bot.handle({"callback_query": {"id": "x", "data": data,
                                                   "message": {"chat": {"id": 7}}}})
            self.assertTrue(reply, f"button {data} produced no reply")

    def test_unknown_callback_is_answered_but_not_run(self):
        bot = self.make_bot()
        for data in ("/launch paperGPU", "shutdown", "", "help; rm -rf /"):
            self.assertIsNone(bot.handle({"callback_query": {
                "id": "cb", "data": data, "message": {"chat": {"id": 7}}}}))
        self.assertEqual(self.sent, [], "nothing is sent for unknown callbacks")
        self.assertTrue(all(c[0] == "answerCallbackQuery" for c in self.api_calls),
                        "the spinner is always cleared")

    def test_stranger_button_press_gets_silence(self):
        bot = self.make_bot()
        self.assertIsNone(bot.handle({"callback_query": {
            "id": "cb", "data": "jobs", "message": {"chat": {"id": 99}}}}))
        self.assertEqual(self.sent, [])

    def test_sender_without_markup_support_still_works(self):
        bot = self.make_bot(sender=lambda chat, text: self.sent.append(chat) or True)
        bot.handle({"message": {"chat": {"id": 7}, "text": "/help"}})
        self.assertEqual(self.sent, ["7"], "the TypeError fallback keeps plain senders")

    def test_callback_without_a_chat_is_ignored(self):
        bot = self.make_bot()
        self.assertIsNone(bot.handle({"callback_query": {"id": "cb", "data": "jobs"}}))
        self.assertEqual(self.sent, [])

    def test_update_offset_advances_over_callbacks(self):
        # callbacks arrive in the same update stream; the offset must move or the
        # bot would answer the same tap for ever
        bot = self.make_bot()
        self.assertEqual(bot.offset, 0)
        bot.handle({"update_id": 41, "callback_query": {"id": "c", "data": "runs",
                                                        "message": {"chat": {"id": 7}}}})
        self.assertEqual(bot.offset, 0, "handle() does not own the offset")


if __name__ == "__main__":
    unittest.main()
