#!/usr/bin/env python3
"""telegram_bot_do.py -- the same control channel, hosted on a VPS.

This is the *deployment* variant of ``SCRIPTS/telegram_bot.py``.  The workstation
version is deliberately stdlib-only so it cannot break when the environment
changes; this one swaps the transport for **python-telegram-bot** (asyncio,
long polling) so it can run as a systemd service on a Digital Ocean droplet and
keep answering while the laptop is asleep.

What is shared, and what is not
-------------------------------
Everything that decides *what may run* is imported from ``telegram_bot``:

    PRESETS / GPUS / DTYPES / BUDGET_RANGE ...   the whitelists
    parse_launch / validate / build_command      the argv, and only that
    Registry / Run / supervise / default_launcher the supervision and history
    jobs_report / status_report / summarise / tail the reporting
    HELP / KEYBOARD / BUTTON_COMMANDS            the command surface

Only the transport, the event loop and the authorisation are re-implemented
here.  There is therefore one definition of the launch grammar and one test
suite covering it (``tests/test_telegram_bot.py``); this file must never grow a
second parser.

Configuration (environment, or an EnvironmentFile under systemd)
---------------------------------------------------------------
    TELEGRAM_BOT_TOKEN   bot token from @BotFather                (required)
    TELEGRAM_ALLOW       comma-separated chat ids allowed to talk
    TESIS_ROOT           repository root; default: the parent of this file
    COLAB_AUTH           passed to the Colab CLI; default oauth2
    BOT_PAUSE            seconds between provisioning attempts; default 150
    BOT_ATTEMPTS         provisioning attempts per launch; default 6

The token and the allow-list may instead come from ``<repo>/.telegram.json``
(``{"bot_token": ..., "chat_id": ...}``), which is where the workstation bot and
``notify.py`` already keep them; the environment wins when both are present.

Unlike the workstation bot this one **fails closed**: with an empty allow-list
and no credential file nothing is accepted, and ``/id`` is the only command that
answers, so an operator can discover the chat id to whitelist.

Operational note: a Telegram bot token may only have ONE consumer of
``getUpdates``.  Do not leave the workstation bot polling the same token when
this one is up: the two would split updates arbitrarily, and a ``/launch`` typed
once could be executed twice.

Usage::

    TELEGRAM_BOT_TOKEN=... TELEGRAM_ALLOW=1022593114 python SCRIPTS/telegram_bot_do.py
    TELEGRAM_BOT_TOKEN=... TELEGRAM_ALLOW=1022593114 python SCRIPTS/telegram_bot_do.py --once
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("TESIS_ROOT") or
             Path(__file__).resolve().parent.parent).resolve()
sys.path.insert(0, str(ROOT / "SCRIPTS"))
sys.path.insert(0, str(ROOT))

try:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
    from telegram.ext import Application, CallbackQueryHandler, CommandHandler
    from telegram.ext import ContextTypes
except ModuleNotFoundError:  # pragma: no cover - a deployment error, not a bug
    sys.exit("python-telegram-bot is not installed: pip install -r "
             "deploy/requirements-bot.txt")

import notify  # noqa: E402  (resolves TELEGRAM_* from env then .telegram.json)
import telegram_bot as tb  # noqa: E402  (the shared grammar, registry, launcher)

LOG = logging.getLogger("tesis.bot")

# --- configuration -----------------------------------------------------------
# Two sources, the same two the workstation bot accepts:
#   environment (systemd EnvironmentFile, or a shell)
#   <repo>/.telegram.json / ~/.config/pi/telegram.json  {"bot_token":..., "chat_id":...}
# The env wins; the credential file is the fallback so a droplet can be brought
# up with `python SCRIPTS/telegram_bot_do.py` and nothing else.
_CREDS = notify.credentials()
TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
         or (_CREDS[0] if _CREDS else ""))
ALLOWED = {int(x) for x in os.environ.get("TELEGRAM_ALLOW", "").replace(",", " ").split()
           if x.strip().lstrip("-").isdigit()}
if not ALLOWED and _CREDS and _CREDS[1].lstrip("-").isdigit():
    ALLOWED = {int(_CREDS[1])}     # the chat the credential file talks to
PAUSE = float(os.environ.get("BOT_PAUSE", "150"))
ATTEMPTS = int(os.environ.get("BOT_ATTEMPTS", "6"))
if not os.environ.get("COLAB_AUTH"):
    os.environ["COLAB_AUTH"] = "oauth2"   # the wrapper's `adc` default is unset here

REGISTRY = tb.Registry()
# The registry is a dict mutated from threads; the workstation bot locks it and
# so do we, by only ever touching it through its own methods.
_LOOP: asyncio.AbstractEventLoop | None = None
_BOT = None          # telegram.Bot, set in post_init
_TASKS: set[asyncio.Task] = set()

EXTRA_HELP = """

Hosted on a VPS, so this instance also answers:
/id           your chat id (whitelist it in TELEGRAM_ALLOW)
/auth         how the Colab CLI credentials are set up on this machine

Reminder: only one process may poll a bot token.  Leave the workstation bot
stopped while this one runs."""


def _authorised(chat_id: int | None) -> bool:
    return bool(chat_id is not None and chat_id in ALLOWED)


def _keyboard() -> InlineKeyboardMarkup:
    """The same three buttons the workstation bot sends, from the same table."""
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(label, callback_data=data)
          for label, data in tb.BUTTONS]])   # tb.BUTTONS is one flat row


async def _send(chat_id: int, text: str, keyboard: bool = False) -> None:
    """Best-effort send; a dead network must not kill the handler."""
    if _BOT is None or not text:
        return
    try:
        await _BOT.send_message(chat_id=chat_id, text=text[:4000],
                                reply_markup=_keyboard() if keyboard else None,
                                disable_web_page_preview=True)
    except Exception as exc:  # noqa: BLE001 - never let a reply kill the loop
        LOG.warning("send to %s failed: %s", chat_id, exc)


def _report_from_thread(chat_id: int, text: str) -> None:
    """``supervise()`` calls this from a worker thread: hop back to the loop."""
    if _LOOP is None:
        LOG.info("(no loop yet) %s", text)
        return
    _LOOP.call_soon_threadsafe(lambda: _spawn(_send(chat_id, text)))


def _spawn(coro) -> None:
    task = asyncio.get_running_loop().create_task(coro)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


# --- the command surface ------------------------------------------------------
def _presets() -> str:
    return "\n".join(f"{k}: {v}" for k, v in sorted(tb.PRESETS.items()))


def _runs() -> str:
    if not REGISTRY.runs:
        return "no runs registered yet"
    rows = sorted(REGISTRY.runs.values(), key=lambda r: r.started, reverse=True)
    return "\n".join(tb.summarise(r) for r in rows)


def _status(label: str) -> str:
    run = REGISTRY.get(tb.safe_label(label))
    return tb.status_report(run) if run else f"no run called {label!r}; try /runs"


def _logs(label: str, n: int = 12) -> str:
    run = REGISTRY.get(tb.safe_label(label))
    if run is None:
        return f"no run called {label!r}; try /runs"
    return f"{run.label}:\n{tb.tail(run.log or run.spec.get('log', ''), n)}"


def _metrics_summary(label: str) -> str:
    """A one-paragraph result line, if the wrapper managed to download it."""
    path = ROOT / "out3d_colab" / tb.safe_label(label) / "metrics.json"
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        opt = metrics.get("opt") or {}
    except (OSError, json.JSONDecodeError):
        return ""
    try:
        q = [round(float(x), 2) for x in opt.get("q_star", [])]
        active = int(opt.get("active_wells", 0))
        total = float(opt.get("total_pumping", 0.0))
        train = (opt.get("train") or {}).get("reliability")
        test = (opt.get("test") or {}).get("reliability")
        walls = metrics.get("wall_clock_s")
        return (f"q* = {q} m3/d ({total:.2f} total, {active} active)\n"
                f"train reliability {train} | test reliability {test} | "
                f"wall {walls:.0f} s")
    except (TypeError, ValueError):
        return ""


async def _supervise(chat_id: int, run: tb.Run, attempts: int) -> None:
    """One launch, watched to the end, reported back to the chat that asked."""
    status = await asyncio.to_thread(
        tb.supervise, run, REGISTRY,
        launcher=tb.default_launcher, cwd=ROOT, attempts=attempts, pause=PAUSE,
        report=lambda text: _report_from_thread(chat_id, text))

    lines = tb.tail(run.log or run.spec.get("log", ""), 40).splitlines()
    message = (f"{run.label}: {status}\n" + _metrics_summary(run.label)).strip()
    if status != "done":
        message += "\n\n" + "\n".join(lines[-8:])
    await _send(chat_id, message)


async def _launch(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    try:
        spec = tb.parse_launch([str(a) for a in context.args])
    except tb.UsageError as exc:
        await _send(chat_id, f"not doing that: {exc}")
        return
    label = spec.resolved_label()
    existing = REGISTRY.get(label)
    if existing is not None and existing.status in tb.LIVE_STATUS:
        await _send(chat_id, f"{label} is already {existing.status}")
        return

    log_dir = tb.STATE_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{label}.bot.log"
    err = log_dir / f"{label}.bot.err"
    argv = tb.build_command(spec)
    run = tb.Run(label=label,
                 spec={"argv": argv, "preset": spec.preset, "gpu": spec.gpu,
                       "dtype": spec.resolved_dtype(), "budget": spec.budget,
                       "n_starts": spec.n_starts, "attempts": spec.attempts,
                       "log": str(log), "err": str(err)},
                 started=time.time(), status="queued",
                 log=str(log), err=str(err))
    REGISTRY.add(run)
    LOG.info("launch %s: %s", label, " ".join(argv))
    await _send(chat_id,
                f"launching {label}\n"
                f"{spec.preset} | {spec.gpu} {spec.resolved_dtype()} | "
                f"{spec.budget} min | {spec.n_starts} starts\n"
                f"up to {spec.attempts} provisioning attempts", keyboard=True)
    _spawn(_supervise(chat_id, run, spec.attempts))


# --- handlers -----------------------------------------------------------------
def _guard(func):
    """Authorise, then answer.  Strangers get silence and a log line."""
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat = update.effective_chat
        if chat is None:
            return
        if not _authorised(chat.id):
            text = getattr(update.effective_message, "text", None) or ""
            LOG.warning("ignored update from chat %s (%r)", chat.id, text[:60])
            return
        await func(update, context)
    wrapper.__name__ = func.__name__
    return wrapper


@_guard
async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id, tb.HELP + EXTRA_HELP, keyboard=True)


@_guard
async def cmd_ping(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id,
                f"pong | {len(REGISTRY.runs)} runs on file | "
                f"{len(REGISTRY.running())} live")


@_guard
async def cmd_presets(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id, _presets())


@_guard
async def cmd_jobs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id, tb.jobs_report(REGISTRY), keyboard=True)


@_guard
async def cmd_runs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id, _runs(), keyboard=True)


@_guard
async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await _send(update.effective_chat.id, "usage: /status <label>")
        return
    await _send(update.effective_chat.id, _status(str(context.args[0])))


@_guard
async def cmd_logs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await _send(update.effective_chat.id, "usage: /logs <label> [n]")
        return
    n = 12
    if len(context.args) > 1:
        try:
            n = int(context.args[1])
        except (TypeError, ValueError):
            await _send(update.effective_chat.id, "n must be a whole number")
            return
    await _send(update.effective_chat.id, _logs(str(context.args[0]), n))


@_guard
async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id,
                "I cannot stop a run: the driver releases the VM when the script "
                "ends. Use /jobs to see what is live.")


@_guard
async def cmd_auth(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send(update.effective_chat.id, (
        "Colab credentials are cached per user in ~/.config/colab-cli.\n"
        "Run this ONCE over ssh, in the service user's account:\n"
        "    colab new --auth oauth2\n"
        "Approve the URL it prints, paste the code back, then delete the VM:\n"
        "    colab stop\n"
        "The cached token is what /launch reuses (never --auth adc: ADC is not "
        "configured on a server)."))


async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Deliberately unguarded: it only echoes the caller's own chat id."""
    chat = update.effective_chat
    if chat is None:
        return
    allowed = "yes" if _authorised(chat.id) else "no"
    await update.effective_message.reply_text(
        f"chat id: {chat.id} ({chat.type})\nwhitelisted: {allowed}\n"
        f"add to TELEGRAM_ALLOW to authorise it")


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tapped inline button: whitelist the data, answer, then dispatch."""
    query = update.callback_query
    await query.answer()          # stop the spinner even if we refuse
    chat = query.message.chat if query.message else None
    data = (query.data or "").strip()
    if chat is None or not _authorised(chat.id):
        LOG.warning("ignored callback %r from %s", data, getattr(chat, "id", None))
        return
    if data not in tb.BUTTON_COMMANDS:
        LOG.warning("unknown callback data %r", data)
        return
    if data == "help":
        await _send(chat.id, tb.HELP + EXTRA_HELP, keyboard=True)
    elif data == "jobs":
        await _send(chat.id, tb.jobs_report(REGISTRY), keyboard=True)
    else:                                   # "runs"
        await _send(chat.id, _runs(), keyboard=True)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    LOG.exception("handler error: %s", context.error)


async def _post_init(application: Application) -> None:
    global _LOOP, _BOT
    _LOOP = asyncio.get_running_loop()
    _BOT = application.bot
    LOG.info("polling as @%s | %d allowed chat(s) | state %s",
             (await _BOT.get_me()).username, len(ALLOWED), tb.STATE_DIR)
    if not ALLOWED:
        LOG.warning("no chat is authorised (TELEGRAM_ALLOW empty and no "
                    ".telegram.json chat_id): every command is refused; /id "
                    "still answers so a chat id can be discovered")


def build_application() -> Application:
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")
    app = (Application.builder()
           .token(TOKEN)
           .concurrent_updates(True)      # a slow /status must not block /jobs
           .post_init(_post_init)
           .build())
    app.add_handler(CommandHandler(["help", "start"], cmd_help))
    app.add_handler(CommandHandler("ping", cmd_ping))
    app.add_handler(CommandHandler("presets", cmd_presets))
    app.add_handler(CommandHandler("jobs", cmd_jobs))
    app.add_handler(CommandHandler("runs", cmd_runs))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("logs", cmd_logs))
    app.add_handler(CommandHandler("launch", _launch))
    app.add_handler(CommandHandler(["stop", "quit", "exit"], cmd_stop))
    app.add_handler(CommandHandler("auth", cmd_auth))
    app.add_handler(CommandHandler("id", cmd_id))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_error_handler(on_error)
    return app


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)   # PTB's HTTP noise
    if "--once" in sys.argv:        # import/config check, then exit
        LOG.info("config ok: %d allowed chat(s), state %s", len(ALLOWED),
                 tb.STATE_DIR)
        return 0
    app = build_application()
    LOG.info("starting long polling (one consumer per token)")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
