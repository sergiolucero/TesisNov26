#!/usr/bin/env python3
"""telegram_bot.py
==================

Launch and watch simulations from a Telegram chat.

The notifier in :mod:`notify` is fire-and-forget: a run finishes, a message goes
out.  This is the other direction --- a small long-polling bot so a run can be
*started* from a phone, from a train, or from whatever machine is not the one
with the GPU quota.

What it deliberately does not do
--------------------------------
It is not a remote shell.  A message can only name a *preset* and a handful of
bounded numbers, all checked against a whitelist before anything is executed::

    /launch paperGPU A100 float64 90 3

builds ``python SCRIPTS/run_papergpu_colab.py --gpu A100 --dtype float64
--budget 90 --config out3d_colab/colab_a100.json -- --preset paperGPU
--n-starts 3 --keep`` and nothing else.  There is no free-text argument, no
shell interpolation, no arbitrary path, and no way to run a command that is not
in the table below.  The allow-list of chat IDs is checked before a message is
parsed at all, so a stranger who finds the bot gets silence.

Commands
--------
``/help``                 what you can say
``/ping``                 liveness
``/presets``              the presets and their grids
``/launch`` ...             start a run (see above)
``/runs``                 registered runs with a one-line status each
``/status <label>``       calibration, budget clamp, best objective, gates
``/logs <label> [n]``      the last ``n`` lines of that run's driver log

The supervisor
--------------
``/launch`` starts a thread that re-invokes the launcher with a pause when the
attempt dies before the session is executing --- the same retry-loop logic the
``.bat`` launchers use, but in Python so the conversation can report it.  Each
attempt appends to ``out3d_colab/<label>.bot.log`` / ``.bot.err``, the run's
state lives in ``out3d_colab/bot/runs.json``, and the poll offset in
``out3d_colab/bot/offset.json`` so a restart does not replay old commands.

Running it
----------
    python SCRIPTS/telegram_bot.py --dry-run --once     # parse-only, no network
    python SCRIPTS/telegram_bot.py --once               # one poll, then exit
    python SCRIPTS/telegram_bot.py                      # long-poll forever

Detach it the same way the run launchers are detached (see
``DOCS/GPU_runs_Colab.md`` .2c); a foreground bot dies with the terminal.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SCRIPTS"))

import notify  # noqa: E402

API_ROOT = "https://api.telegram.org/bot{token}/{method}"
STATE_DIR = ROOT / "out3d_colab" / "bot"

# --- the whitelists ---------------------------------------------------------
# Grids as built by build_config() in full3D_colab_run.py; a preset name is the
# only way a message can reach the physics code.
PRESETS = {
    "smoke": "12x6x3, M=6/12, 20 evals",
    "quick": "20x10x5, M=12/24, 60 evals",
    "full": "24x12x6, M=24/48, 120 evals",
    "paper": "32x16x8, M=64/128, 400 evals",
    "size_mid": "40x20x10, M=24/48",
    "paperGPU": "64x32x16, M=64/128, torch",
    "paperGPU_level2": "96x48x24, M=64/128, chunked",
    "paperGPU_level3": "128x64x32, M=64/128, chunked",
    "paperGPU_big": "64x128x16 ly=400, M=64/128",
    "paperGPU_2001": "64x32x16 + 5y history",
    "paperGPU_2001_level3": "128x64x32 + 5y history",
}
GPUS = {"T4", "A100", "L4", "H100"}
DTYPES = {"float32", "float64"}
GPU_CONFIG = {  # one colab CLI state file per run, or sessions clobber each other
    "T4": "out3d_colab/colab_t4.json",
    "A100": "out3d_colab/colab_a100.json",
    "L4": "out3d_colab/colab_l4.json",
    "H100": "out3d_colab/colab_h100.json",
}
DTYPE_FOR_GPU = {"T4": "float32", "A100": "float64"}  # sensible defaults
BUDGET_RANGE = (10, 180)      # minutes of VM time; above this the clamp is moot
N_STARTS_RANGE = (1, 4)
ATTEMPTS_RANGE = (1, 20)
# The wrapper defaults to Application Default Credentials, which were never set up
# on this workstation: every .bat launcher that worked passed --auth oauth2.
AUTH = os.environ.get("COLAB_AUTH", "oauth2")
LIVE_STATUS = ("queued", "running", "retrying")  # a row only means something in here

# Failures waiting cannot fix: retrying them burns the clock and, on a shared
# GPU queue, other people's quota.  Matched against the attempt's err log.
FATAL_SIGNATURES = (
    ("DefaultCredentialsError",
     "no Google credentials -- run `colab auth` once on this machine"),
    ("unrecognized arguments", "the launch argv is wrong (bug in build_command)"),
    ("ModuleNotFoundError", "a module is missing on this machine or on the VM"),
    ("No such file or directory", "a path in the launch does not exist"),
)

HELP = """I can start and watch simulations.

/launch <preset> [gpu] [dtype] [budget] [n_starts]
    e.g. /launch paperGPU A100 float64 90 3
    defaults: gpu T4, dtype from the card, budget 90 min, 3 starts
/presets      the grids you may ask for
/jobs         what is running right now, and how recently it last said anything
/runs         registered runs, one line each
/status <label>
/logs <label> [n]
/ping
/help

Nothing else is accepted: I am not a shell."""

# Inline buttons: the three commands an operator reaches for while a run is in
# flight.  callback_data is short and whitelisted -- a callback never carries
# free text, for the same reason a message never does.
BUTTONS = (
    ("Help", "help"),
    ("Jobs", "jobs"),
    ("Runs", "runs"),
)
BUTTON_COMMANDS = {data for _, data in BUTTONS}
KEYBOARD = {"inline_keyboard": [[{"text": label, "callback_data": data}
                                 for label, data in BUTTONS]]}


class UsageError(ValueError):
    """A message that parsed but must not be executed."""


@dataclass
class LaunchSpec:
    preset: str
    gpu: str = "T4"
    dtype: str = ""
    budget: int = 90
    n_starts: int = 3
    label: str = ""
    attempts: int = 6

    def resolved_dtype(self) -> str:
        return self.dtype or DTYPE_FOR_GPU.get(self.gpu, "float32")

    def resolved_label(self) -> str:
        if self.label:
            return self.label
        return safe_label(f"{self.preset}_{self.gpu}_{self.resolved_dtype()}")


def safe_label(text: str, limit: int = 48) -> str:
    """A filename-safe label: the only place user text reaches the filesystem."""
    keep = [c for c in str(text) if c.isalnum() or c in "._-"]
    out = "".join(keep)[:limit]
    return out or "run"


def parse_launch(args: list[str]) -> LaunchSpec:
    """``/launch paperGPU A100 float64 90 3`` -> LaunchSpec, or UsageError.

    Positional in that fixed order, or ``key=value`` in any order.  Anything that
    is not one of those is rejected rather than ignored --- silently dropping an
    argument is how a run ends up with parameters nobody asked for.
    """
    spec = LaunchSpec(preset="")
    positional: list[str] = []
    for arg in args:
        if "=" in arg:
            key, _, value = arg.partition("=")
            key = key.strip().lower().lstrip("-")
            value = value.strip()
            if key in ("preset", "p"):
                spec.preset = value
            elif key in ("gpu", "g"):
                spec.gpu = value.upper()
            elif key in ("dtype", "d"):
                spec.dtype = value.lower()
            elif key in ("budget", "b"):
                spec.budget = _int(value, "budget")
            elif key in ("n_starts", "nstarts", "n"):
                spec.n_starts = _int(value, "n_starts")
            elif key == "label":
                spec.label = safe_label(value)
            elif key in ("attempts", "a"):
                spec.attempts = _int(value, "attempts")
            else:
                raise UsageError(f"unknown option {key!r}; see /help")
        else:
            positional.append(arg)

    if positional:
        spec.preset = positional[0]
    if len(positional) > 1:
        spec.gpu = positional[1].upper()
    if len(positional) > 2:
        spec.dtype = positional[2].lower()
    if len(positional) > 3:
        spec.budget = _int(positional[3], "budget")
    if len(positional) > 4:
        spec.n_starts = _int(positional[4], "n_starts")
    if len(positional) > 5:
        raise UsageError("too many arguments; see /help")

    validate(spec)
    return spec


def _int(value: str, name: str) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise UsageError(f"{name} must be a whole number, got {value!r}") from None


def validate(spec: LaunchSpec) -> None:
    if spec.preset not in PRESETS:
        raise UsageError(
            f"unknown preset {spec.preset!r}. Known: {', '.join(sorted(PRESETS))}")
    if spec.gpu not in GPUS:
        raise UsageError(f"unknown GPU {spec.gpu!r}. Known: {', '.join(sorted(GPUS))}")
    if spec.dtype and spec.dtype not in DTYPES:
        raise UsageError(f"dtype must be one of {', '.join(sorted(DTYPES))}")
    lo, hi = BUDGET_RANGE
    if not lo <= spec.budget <= hi:
        raise UsageError(f"budget must be {lo}-{hi} minutes, got {spec.budget}")
    lo, hi = N_STARTS_RANGE
    if not lo <= spec.n_starts <= hi:
        raise UsageError(f"n_starts must be {lo}-{hi}, got {spec.n_starts}")
    lo, hi = ATTEMPTS_RANGE
    if not lo <= spec.attempts <= hi:
        raise UsageError(f"attempts must be {lo}-{hi}, got {spec.attempts}")


def build_command(spec: LaunchSpec) -> list[str]:
    """The exact argv for one attempt.  Pure, so the test can assert on it."""
    return [
        sys.executable, "SCRIPTS/run_papergpu_colab.py",
        "--gpu", spec.gpu,
        "--dtype", spec.resolved_dtype(),
        "--budget", str(spec.budget),
        "--config", GPU_CONFIG[spec.gpu],
        "--auth", AUTH,  # the wrapper defaults to adc, which is not set up here
        "--notify-label", spec.resolved_label(),
        "--no-notify",  # the bot reports completion itself, with more context
        "--",
        # everything below is passed through to full3D_colab_run.py, so --out
        # and --keep belong here and not to the wrapper's own parser
        "--preset", spec.preset,
        "--n-starts", str(spec.n_starts),
        "--out", f"out3d_colab/{spec.resolved_label()}",
        "--keep",
    ]


# --- registry ---------------------------------------------------------------
def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return default


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


@dataclass
class Run:
    label: str
    spec: dict
    started: float
    status: str = "queued"
    attempt: int = 0
    log: str = ""
    err: str = ""
    finished: float = 0.0
    thread: threading.Thread | None = field(default=None, repr=False)


class Registry:
    """Runs by label, persisted so ``/runs`` survives a bot restart."""

    def __init__(self, path: Path | None = None):
        self.path = path or (STATE_DIR / "runs.json")
        self._lock = threading.Lock()
        self.runs: dict[str, Run] = {}
        for label, row in (load_json(self.path, {}) or {}).items():
            try:
                self.runs[label] = Run(label=label, spec=row.get("spec", {}),
                                       started=float(row.get("started", 0.0)),
                                       status=str(row.get("status", "unknown")),
                                       attempt=int(row.get("attempt", 0)),
                                       log=str(row.get("log", "")),
                                       err=str(row.get("err", "")),
                                       finished=float(row.get("finished", 0.0)))
            except (TypeError, ValueError):
                continue
        # A queued/running entry cannot survive the bot restarting: the thread
        # that owned it is gone.  Say so instead of reporting a live run forever.
        stale = [r for r in self.runs.values()
                 if r.status in LIVE_STATUS]
        for run in stale:
            run.status = "interrupted"
        if stale:
            self.save()

    def add(self, run: Run) -> None:
        with self._lock:
            self.runs[run.label] = run
        self.save()

    def get(self, label: str) -> Run | None:
        return self.runs.get(label)

    def update(self, run: Run, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(run, key, value)
        self.save()

    def save(self) -> None:
        with self._lock:
            rows = {label: {"spec": r.spec, "started": r.started,
                            "status": r.status, "attempt": r.attempt,
                            "log": r.log, "err": r.err,
                            "finished": r.finished}
                    for label, r in self.runs.items()}
        save_json(self.path, rows)

    def running(self) -> list[Run]:
        return [r for r in self.runs.values() if r.status in LIVE_STATUS]


# --- the supervisor thread ---------------------------------------------------
def _fatal_reason(err_path: str) -> str:
    """The first known-fatal signature in an attempt's stderr, or ''."""
    try:
        text = Path(err_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for needle, why in FATAL_SIGNATURES:
        if needle in text:
            return why
    return ""


def supervise(run: Run, registry: Registry, *, launcher, cwd: Path,
              attempts: int, pause: float, sleep=time.sleep,
              report=lambda text: None) -> str:
    """Run ``launcher(argv)`` until a session starts or ``attempts`` runs out.

    ``launcher`` is injected so the test can drive this with a stub instead of
    spending Colab quota.  Returns the final status string.
    """
    argv = run.spec["argv"]
    for attempt in range(1, attempts + 1):
        registry.update(run, attempt=attempt,
                        status="running" if attempt == 1 else "retrying")
        try:
            rc = launcher(argv, cwd)
        except OSError as exc:  # python missing, disk full, ...
            registry.update(run, status="failed")
            report(f"{run.label}: launcher error {exc}")
            return "failed"
        if rc == 0:
            registry.update(run, status="done", finished=time.time())
            report(f"{run.label}: finished (attempt {attempt})")
            return "done"
        if rc == 2:  # argparse usage error: our argv is wrong, retrying is useless
            registry.update(run, status="failed", finished=time.time())
            report(f"{run.label}: bad command line (rc=2), not retrying\n"
                   f"{tail(run.err, 4)}")
            return "failed"
        fatal = _fatal_reason(run.err or run.spec.get("err", ""))
        if fatal:  # credentials, missing module, bad path: waiting cannot help
            registry.update(run, status="failed", finished=time.time())
            report(f"{run.label}: {fatal} (rc={rc}), not retrying")
            return "failed"
        if attempt < attempts:
            sleep(pause)
    registry.update(run, status="gave-up", finished=time.time())
    report(f"{run.label}: gave up after {attempts} attempts")
    return "gave-up"


def default_launcher(argv: list[str], cwd: Path) -> int:
    """Run one attempt, appending to its own log files.  Returns the exit code."""
    label = "attempt"
    for i, arg in enumerate(argv):
        if arg == "--notify-label" and i + 1 < len(argv):
            label = argv[i + 1]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log = STATE_DIR / f"{safe_label(label)}.bot.log"
    err = STATE_DIR / f"{safe_label(label)}.bot.err"
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with open(log, "a", encoding="utf-8") as out, open(err, "a", encoding="utf-8") as errf:
        out.write(f"\n=== attempt {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        out.flush()
        try:
            return subprocess.call(argv, cwd=str(cwd), stdout=out, stderr=errf,
                                   creationflags=flags)
        except OSError:
            return 127


# --- log reading ------------------------------------------------------------
def tail(path: str | Path, n: int = 12) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(no log yet)"
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines[-n:]) if lines else "(log is empty)"


def summarise(run: Run) -> str:
    """One line for ``/runs``: label, status, and the log's last meaningful bit."""
    try:
        age = (run.finished or time.time()) - run.started
    except TypeError:
        age = 0.0
    return (f"{run.label}: {run.status} | {age / 60:.0f} min"
            f" | attempt {run.attempt}/{run.spec.get('attempts', '?')}")


def _quiet_minutes(paths: list[str], now: float) -> float | None:
    """Minutes since these files last changed; None if none of them exist."""
    stamps = []
    for p in paths:
        try:
            stamps.append(Path(p).stat().st_mtime)
        except OSError:
            continue
    return None if not stamps else max(0.0, now - max(stamps)) / 60.0


def _last_progress(path: str) -> str:
    """The last log line that looks like progress, not a bare attempt header."""
    keep = ("grid", "[kl]", "archives", "calibration", "budget",
            "multi-start", "-> f=", "results ->", "zipped ->")
    lines = [l.strip() for l in tail(path, 400).splitlines()
             if l.strip() and any(k in l for k in keep)]
    return lines[-1] if lines else ""


def jobs_report(registry: Registry, now: float | None = None,
                stale_min: float = 15.0) -> str:
    """``/jobs``: only what is live, with a freshness check per job.

    The registry alone cannot tell a working driver from a dead one, and that
    distinction is the whole question when a run is late.  So each job reports
    how long its log and err files have been silent: a run whose log has not
    grown for a quarter of an hour is called stale rather than healthy.
    """
    now = time.time() if now is None else now
    live = [r for r in registry.runs.values() if r.status in LIVE_STATUS]
    if not live:
        done = len(registry.runs)
        return "no jobs running" if not done else (
            f"no jobs running ({done} finished run(s) on file; /runs)")
    rows = []
    for run in sorted(live, key=lambda r: r.started):
        minutes = (now - run.started) / 60.0
        budget = float(run.spec.get("budget") or 0.0)
        parts = [f"{run.label}: {run.status}", f"{minutes:.0f} min in",
                 f"attempt {run.attempt}/{run.spec.get('attempts', '?')}"]
        if budget:
            left = budget - minutes
            parts.append(f"{left:.0f} min left of {budget:.0f}" if left >= 0
                         else f"{-left:.0f} min OVER {budget:.0f}")
        quiet = _quiet_minutes([run.log or run.spec.get("log", ""),
                                run.err or run.spec.get("err", "")], now)
        if quiet is None:
            parts.append("no log yet")
        elif quiet >= stale_min:
            parts.append(f"STALE: silent {quiet:.0f} min")
        else:
            parts.append("log live now" if quiet < 1
                         else f"log live {quiet:.0f} min ago")
        row = " | ".join(parts)
        last = _last_progress(run.log or run.spec.get("log", ""))
        rows.append(row + (f"\n  {last[:160]}" if last else ""))
    return f"{len(live)} job(s) running\n\n" + "\n".join(rows)


def status_report(run: Run) -> str:
    """``/status``: the same fields the notifier highlights, from the log."""
    path = run.log or run.spec.get("log", "")
    body = tail(path, 400)
    keep = ("grid", "[kl]", "archives", "calibration", "budget", "multi-start",
            "-> f=", "no_pump_reliability", "q*", "train J", "test reliability",
            "results ->", "zipped ->", "gate", "GATE")
    lines = [l.strip() for l in body.splitlines() if any(k in l for k in keep)]
    head = summarise(run)
    if not lines:
        return f"{head}\n(no progress lines yet)"
    return head + "\n\n" + "\n".join(lines[-14:])


# --- the bot ----------------------------------------------------------------
class Bot:
    def __init__(self, token: str, allowed: set[str], *, registry: Registry | None = None,
                 sender=None, launcher=None, cwd: Path = ROOT,
                 pause: float = 90.0, log_dir: Path | None = None,
                 api_post=None):
        self.token = token
        self.allowed = {str(a) for a in allowed}
        self.registry = registry or Registry()
        self.send = sender or (lambda chat, text, **kw: notify.send(text, chat_id=chat,
                                                                   **kw))
        self.api_post = api_post or self._post
        self.launcher = launcher or default_launcher
        self.cwd = cwd
        self.pause = pause
        self.log_dir = log_dir or STATE_DIR
        # state lives with the registry (out3d_colab/bot by default); using
        # STATE_DIR directly made the offset global and leaked into tests
        self.offset = int(load_json(self.log_dir / "offset.json", {}).get("offset", 0))

    # -- transport ----------------------------------------------------------
    def get_updates(self, timeout: int = 25) -> list[dict]:
        query = urllib.parse.urlencode({"offset": self.offset + 1,
                                        "timeout": timeout})
        url = API_ROOT.format(token=self.token, method="getUpdates") + "?" + query
        try:
            with urllib.request.urlopen(url, timeout=timeout + 10) as resp:
                payload = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"[bot] poll failed: {exc}", file=sys.stderr, flush=True)
            return []
        if not payload.get("ok"):
            print(f"[bot] API said no: {payload.get('description', '')}",
                  file=sys.stderr, flush=True)
            return []
        updates = payload.get("result") or []
        for upd in updates:
            self.offset = max(self.offset, int(upd.get("update_id", 0)))
        save_json(self.log_dir / "offset.json", {"offset": self.offset})
        return updates

    def _post(self, method: str, fields: dict) -> bool:
        """One API call.  Never raises: a dead network must not kill the loop."""
        url = API_ROOT.format(token=self.token, method=method)
        payload = urllib.parse.urlencode(fields).encode("utf-8")
        try:
            with urllib.request.urlopen(url, payload, timeout=15) as resp:
                body = resp.read().decode("utf-8", "replace")
                return 200 <= resp.status < 300 and '"ok":true' in body.replace(" ", "")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"[bot] {method} failed: {exc}", file=sys.stderr, flush=True)
            return False

    def answer_callback(self, callback_id: str | None, text: str = "") -> bool:
        """Stop the spinner on a tapped button (Telegram requires an answer)."""
        if not callback_id:
            return False
        fields = {"callback_query_id": str(callback_id)}
        if text:
            fields["text"] = text
        return bool(self.api_post("answerCallbackQuery", fields))

    def reply(self, chat: str, text: str, keyboard: bool = False) -> bool:
        """Send text, optionally with the command keyboard attached."""
        try:
            if keyboard:
                try:
                    return bool(self.send(chat, text, reply_markup=KEYBOARD))
                except TypeError:  # a sender that only takes (chat, text)
                    return bool(self.send(chat, text))
            return bool(self.send(chat, text))
        except Exception as exc:  # a dead network must not kill the loop
            print(f"[bot] reply failed: {exc}", file=sys.stderr, flush=True)
            return False

    # -- dispatch -----------------------------------------------------------
    def handle(self, update: dict) -> str | None:
        """Answer one update (message or tapped button); returns the reply."""
        if "callback_query" in update:
            return self.handle_callback(update["callback_query"])
        """Answer one update; returns the reply text (also sent)."""
        message = update.get("message") or update.get("edited_message") or {}
        chat = str((message.get("chat") or {}).get("id", ""))
        text = (message.get("text") or "").strip()
        if not chat or not text:
            return None
        if self.allowed and chat not in self.allowed:
            # Silence: a stranger learns nothing, and nothing runs.
            print(f"[bot] ignored message from chat {chat}", file=sys.stderr, flush=True)
            return None
        reply = self.command(text)
        if reply:
            name = text.split()[0].lower().split("@")[0]
            want_keys = name.lstrip("/") in BUTTON_COMMANDS
            self.reply(chat, reply, keyboard=want_keys)
        return reply

    def handle_callback(self, callback: dict) -> str | None:
        """A tapped inline button: same dispatch as a typed command."""
        message = callback.get("message") or {}
        chat = str((message.get("chat") or {}).get("id", ""))
        data = (callback.get("data") or "").strip()
        # Answer first so the spinner stops even if we then refuse to reply.
        self.answer_callback(callback.get("id"))
        if not chat or data not in BUTTON_COMMANDS:
            print(f"[bot] ignored callback {data!r} from chat {chat}",
                  file=sys.stderr, flush=True)
            return None
        if self.allowed and chat not in self.allowed:
            print(f"[bot] ignored callback from chat {chat}", file=sys.stderr,
                  flush=True)
            return None
        reply = self.command("/" + data)
        if reply:
            self.reply(chat, reply, keyboard=True)
        return reply

    def command(self, text: str) -> str:
        parts = text.split()
        name = parts[0].lower().split("@")[0]  # /cmd@BotName in groups
        args = parts[1:]
        try:
            if name in ("/help", "/start"):
                return HELP
            if name == "/ping":
                return f"pong | {len(self.registry.runs)} runs on file"
            if name == "/presets":
                return "\n".join(f"{k}: {v}" for k, v in sorted(PRESETS.items()))
            if name == "/launch":
                if not args:
                    raise UsageError("usage: /launch <preset> [gpu] [dtype]"
                                     " [budget] [n_starts]")
                spec = parse_launch(args)
                return self.launch(spec)
            if name == "/jobs":
                return jobs_report(self.registry)
            if name == "/runs":
                if not self.registry.runs:
                    return "no runs registered yet"
                return "\n".join(summarise(r) for r in
                                 sorted(self.registry.runs.values(),
                                        key=lambda r: r.started, reverse=True))
            if name in ("/status", "/logs"):
                if not args:
                    raise UsageError(f"usage: {name} <label> [n]")
                run = self.registry.get(safe_label(args[0]))
                if run is None:
                    return f"no run called {args[0]!r}; try /runs"
                if name == "/logs":
                    n = _int(args[1], "n") if len(args) > 1 else 12
                    return f"{run.label}:\n{tail(run.log or run.spec.get('log', ''), n)}"
                return status_report(run)
            if name in ("/quit", "/exit", "/stop"):
                return ("I cannot stop a run: the VM is released by the driver."
                        " Use /jobs to see what is live.")
            raise UsageError(f"unknown command {name!r}; try /help")
        except UsageError as exc:
            return f"not doing that: {exc}"
        except Exception as exc:  # never let one bad message kill the loop
            return f"error: {exc}"

    def launch(self, spec: LaunchSpec) -> str:
        label = spec.resolved_label()
        if label in self.registry.runs and \
                self.registry.runs[label].status in LIVE_STATUS:
            return f"{label} is already {self.registry.runs[label].status}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / f"{label}.bot.log"
        err = self.log_dir / f"{label}.bot.err"
        argv = build_command(spec)
        run = Run(label=label,
                  spec={"argv": argv, "preset": spec.preset, "gpu": spec.gpu,
                        "dtype": spec.resolved_dtype(), "budget": spec.budget,
                        "n_starts": spec.n_starts, "attempts": spec.attempts,
                        "log": str(log), "err": str(err)},
                  started=time.time(), status="queued", log=str(log), err=str(err))
        run.log = str(log)
        self.registry.add(run)
        thread = threading.Thread(
            target=supervise,
            args=(run, self.registry),
            kwargs={"launcher": self.launcher, "cwd": self.cwd,
                    "attempts": spec.attempts, "pause": self.pause,
                    "report": lambda text: self.send_all(text)},
            daemon=True, name=f"run-{label}")
        run.thread = thread
        thread.start()
        return (f"launched {label}\n" + " ".join(argv[4:]) +
                f"\nlogs: {log.name} | up to {spec.attempts} attempts")

    def send_all(self, text: str) -> None:
        for chat in sorted(self.allowed):
            try:
                self.send(chat, text)
            except Exception:
                pass

    # -- loop ---------------------------------------------------------------
    def run_forever(self, interval: float = 0.5) -> None:
        print(f"[bot] polling as @{self.token.split(':')[0]}... | "
              f"{len(self.allowed)} allowed chat(s)", flush=True)
        while True:
            for update in self.get_updates():
                self.handle(update)
            time.sleep(interval)


def main() -> int:
    ap = argparse.ArgumentParser(description="Telegram command bot for the runs")
    ap.add_argument("--config", default=None, help="telegram json with bot_token")
    ap.add_argument("--allow", action="append", default=[],
                    help="extra allowed chat id (repeatable)")
    ap.add_argument("--pause", type=float, default=90.0,
                    help="seconds between launch attempts")
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse and print, never call the API or launch")
    ap.add_argument("--command", default=None,
                    help="handle this text as if it arrived, then exit")
    args = ap.parse_args()

    creds = notify.credentials(args.config)
    if creds is None and not args.dry_run:
        print("[bot] no credentials: set TELEGRAM_BOT_TOKEN or .telegram.json",
              file=sys.stderr)
        return 1
    token, chat = creds or ("0:dry", "0")
    allowed = {chat} | set(args.allow)

    sender = None if not args.dry_run else (
        lambda target, text: print(f"[bot] -> {target}:\n{text}\n", flush=True) or True)
    launcher = None if not args.dry_run else (
        lambda argv, cwd: print(f"[bot] would run: {' '.join(argv)}", flush=True) and 0)
    registry = None
    if args.dry_run:
        import tempfile
        registry = Registry(Path(tempfile.gettempdir()) / "tesis_bot_dryrun.json")
    bot = Bot(token, allowed, sender=sender, launcher=launcher, pause=args.pause,
              registry=registry)

    if args.command:
        print(bot.command(args.command), flush=True)
        return 0
    if args.once:
        updates = bot.get_updates(timeout=0)
        print(f"[bot] {len(updates)} update(s)", flush=True)
        for update in updates:
            bot.handle(update)
        return 0
    bot.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
