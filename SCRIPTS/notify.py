#!/usr/bin/env python3
"""notify.py . best-effort Telegram notification for simulation runs.

Credentials are looked up in this order (first complete pair wins):

  1. environment        TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
  2. <repo>/.telegram.json          {"bot_token": "...", "chat_id": "..."}
  3. ~/.config/pi/telegram.json     same keys

Design rules
------------
* Never raise.  A notification failure must never take down a simulation, so
  every network/parse error is printed to stderr and swallowed.
* No credentials configured is not an error: the message is skipped with a
  one-line notice.  That keeps the repo runnable by anyone.
* Credentials are only read locally by the driver/watcher.  Nothing is ever
  uploaded to the Colab VM, so the bot token does not travel to a shared box.

Usage
-----
    python SCRIPTS/notify.py --test                 # confirm the setup works
    python SCRIPTS/notify.py --text "job finished"  # one-off message
    echo "body" | python SCRIPTS/notify.py --stdin
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.telegram.org/bot{token}/sendMessage"

CONFIG_CANDIDATES = (
    ROOT / ".telegram.json",
    Path.home() / ".config" / "pi" / "telegram.json",
)


def credentials(config: str | Path | None = None) -> tuple[str, str] | None:
    """Return (bot_token, chat_id) or None when nothing complete is configured."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if token and chat:
        return token, chat

    paths = ([Path(config)] if config else []) + list(CONFIG_CANDIDATES)
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        tok = str(data.get("bot_token") or data.get("token") or "").strip()
        cid = str(data.get("chat_id") or data.get("chat") or "").strip()
        if tok and cid:
            return tok, cid
    return None


def _api_description(body: str) -> str:
    """Pull Telegram's human explanation out of an API error payload."""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return ""
    if isinstance(data, dict):
        return str(data.get("description", ""))
    return ""


def send(text: str, *, config: str | Path | None = None, timeout: float = 15.0,
         dry_run: bool = False, quiet: bool = False,
         chat_id: str | None = None,
         reply_markup: dict | None = None) -> bool:
    """POST ``text`` to Telegram.  Returns True only when the API accepted it.

    ``chat_id`` overrides the configured recipient: the config carries a single
    chat id, but the command bot keeps an allow-list and must answer whoever
    asked.  ``reply_markup`` is passed through as-is (JSON-encoded) so a caller
    can attach an inline keyboard of buttons.
    """
    text = _clip(text)
    if dry_run:
        target = credentials(config)
        who = chat_id or (target[1] if target else "<unconfigured>")
        print(f"[notify] dry-run -> chat {who}:\n{text}", flush=True)
        return True
    creds = credentials(config)
    if creds is None:
        if not quiet:
            print("[notify] no Telegram credentials (set TELEGRAM_BOT_TOKEN/"
                  "TELEGRAM_CHAT_ID or create .telegram.json) -- skipped",
                  file=sys.stderr, flush=True)
        return False
    token, chat = creds
    if chat_id:
        chat = str(chat_id)

    fields = {
        "chat_id": chat,
        "text": text,
        "disable_web_page_preview": "true",
    }
    if reply_markup is not None:
        fields["reply_markup"] = json.dumps(reply_markup)
    payload = urllib.parse.urlencode(fields).encode("utf-8")
    try:
        with urllib.request.urlopen(API.format(token=token), payload,
                                    timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            ok = 200 <= resp.status < 300 and '"ok":true' in body.replace(" ", "")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")
        except OSError:
            pass
        detail = _api_description(detail)
        print(f"[notify] API rejected the message: HTTP {exc.code} "
              f"{detail or exc.reason}", file=sys.stderr, flush=True)
        return False
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[notify] send failed: {exc}", file=sys.stderr, flush=True)
        return False
    if not ok:
        print(f"[notify] API rejected the message: "
              f"{_api_description(body) or body[:200]}", file=sys.stderr,
              flush=True)
    elif not quiet:
        print("[notify] sent", flush=True)
    return ok


def notify(text: str, **kwargs) -> bool:
    """Alias for :func:`send` . the name used at call sites."""
    return send(text, **kwargs)


def _clip(text: str, limit: int = 3800) -> str:
    """Telegram caps a message at 4096 characters."""
    if len(text) <= limit:
        return text
    return text[: limit - 20] + "\n... (truncated)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default=None, help="message body")
    ap.add_argument("--stdin", action="store_true", help="read the body from stdin")
    ap.add_argument("--test", action="store_true",
                    help="send a timestamped test message")
    ap.add_argument("--config", default=None, help="path to a credentials JSON file")
    ap.add_argument("--dry-run", action="store_true", help="print, do not POST")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.test:
        import datetime as _dt
        host = (os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME")
                or "local")
        text = (f"[TESIS] test message\n"
                f"host: {host}\n"
                f"time: {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    elif args.stdin:
        text = sys.stdin.read()
    elif args.text is not None:
        text = args.text
    else:
        ap.error("give --text, --stdin or --test")

    ok = send(_clip(text), config=args.config, dry_run=args.dry_run,
              quiet=args.quiet)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
