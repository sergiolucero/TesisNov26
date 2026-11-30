#!/usr/bin/env python3
"""notify_runs.py — watch Colab driver logs and send a Telegram message when a
run finishes (or dies).

The Colab driver streams the whole run into ``out3d_colab/<name>.driver.log``,
so a local watcher is enough: no token ever goes to the VM.

    python SCRIPTS/notify_runs.py \
        --watch "T4 big=out3d_colab/big_t4.driver.log" \
        --watch "A100 big=out3d_colab/big_a100.driver.log"

Behaviour
---------
* Only lines written *after* the watcher starts are considered, so starting it
  mid-run does not fire on the previous run's ending; use ``--from-start`` to
  scan whole files instead.
* Success markers (``results ->``, ``zipped ->``) fire immediately, once per
  (label, marker).
* Failure markers (a traceback, ``RuntimeError``, ``gave up after`` ...) fire
  only when the log has then been quiet for ``--stale`` seconds, so a retry
  loop cycling through 503s does not spam.
* An unsent message (no credentials yet, network down, API rejection) stays
  pending and is retried on every poll instead of being dropped.
* Sent keys live in ``.notify_state.json``, so restarting the watcher does not
  resend.  ``--dry-run`` prints the message instead of POSTing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import notify  # noqa: E402  (same directory)

SUCCESS_PATTERNS = (
    re.compile(r"\bresults ->"),
    re.compile(r"\bzipped ->"),
    re.compile(r"\[papergpu-colab\] done"),
)
FAILURE_PATTERNS = (
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"RuntimeError"),
    re.compile(r"OutOfMemoryError|CUDA out of memory"),
    re.compile(r"giving up after \d+ attempts"),
    re.compile(r"Session run-\w+ not found"),
)

DIGEST_PATTERNS = (
    re.compile(r"grid \d+x\d+x\d+"),
    re.compile(r"KL: n_kl="),
    re.compile(r"archives ready"),
    re.compile(r"calibration:"),
    re.compile(r"budget \d+s clamps"),
    re.compile(r"multi-start \d+/\d+"),
    re.compile(r"-> f="),
    re.compile(r"^q\* ="),
    re.compile(r"^train J ="),
    re.compile(r"^test reliability"),
    re.compile(r"^results ->"),
    re.compile(r"^zipped ->"),
    re.compile(r"no_pump_reliability"),
)


def match_any(patterns, line: str) -> bool:
    return any(p.search(line) for p in patterns)


def digest(lines: list[str], limit: int = 14) -> list[str]:
    """The informative lines from a run, in order, de-duplicated by content."""
    out: list[str] = []
    for line in lines:
        text = line.rstrip()
        if not text or not match_any(DIGEST_PATTERNS, text):
            continue
        if text not in out:
            out.append(text)
    return out[-limit:]


_PREFIX = re.compile(r"^(\[[^\]]+\]\s*)?(\d{2}:\d{2}:\d{2}\s+)?")


def _bare(line: str) -> str:
    """Strip a leading [tag] and HH:MM:SS so digest and tail can be compared."""
    return _PREFIX.sub("", line).strip()


def build_message(label: str, status: str, lines: list[str],
                  tail: int = 12) -> str:
    body = digest(lines)
    kicker = {"ok": "finished", "fail": "FAILED"}.get(status, status)
    parts = [f"[TESIS] {label}: {kicker}"]
    if body:
        parts.append("\n".join(body))
    recent = [l.rstrip() for l in lines if l.strip()][-tail:]
    seen = {_bare(b) for b in body}
    extra = [l for l in recent if _bare(l) not in seen]
    if extra:
        parts.append("--- last lines ---\n" + "\n".join(extra))
    return "\n\n".join(parts)


def _load_state(path: Path) -> set[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return set(data) if isinstance(data, list) else set()
    except (OSError, json.JSONDecodeError):
        return set()


def _save_state(path: Path, keys: set[str]) -> None:
    try:
        path.write_text(json.dumps(sorted(keys), indent=1), encoding="utf-8")
    except OSError:
        pass


class Watched:
    def __init__(self, label: str, path: Path, from_start: bool):
        self.label = label
        self.path = path
        self.offset = 0 if from_start else self._size()
        self.quiet_since = time.time()
        self.lines: list[str] = []
        self.pending: tuple[str, str] | None = None   # (event, marker line)
        self.last_attempt = 0.0
        self.done = False

    def _size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def poll(self) -> tuple[str | None, str]:
        """Consume new bytes; return ('ok'|'fail'|None, marker line)."""
        try:
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
                self.offset = fh.tell()
        except OSError:
            return None, ""
        if not chunk:
            return None, ""
        new = chunk.decode("utf-8", "replace").splitlines()
        self.lines.extend(new)
        self.lines = self.lines[-400:]
        self.quiet_since = time.time()

        for line in new:
            if match_any(SUCCESS_PATTERNS, line):
                return "ok", line
        for line in new:
            if match_any(FAILURE_PATTERNS, line):
                return "fail", line
        return None, ""

    def quiet_for(self) -> float:
        return time.time() - self.quiet_since


def parse_watch(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, _, path = spec.partition("=")
        label, path = label.strip(), path.strip()
    else:
        path = spec.strip()
        label = Path(path).stem.replace(".driver", "")
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return label or "run", p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="append", default=[], metavar="LABEL=PATH",
                    help="log file to watch (repeatable)")
    ap.add_argument("--interval", type=float, default=30.0, help="poll seconds")
    ap.add_argument("--stale", type=float, default=600.0,
                    help="seconds of silence before a failure marker is reported")
    ap.add_argument("--retry", type=float, default=300.0,
                    help="seconds between retries of an undeliverable message")
    ap.add_argument("--state", default=str(ROOT / ".notify_state.json"))
    ap.add_argument("--from-start", action="store_true",
                    help="scan existing log content instead of only new lines")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true", help="single pass, then exit")
    args = ap.parse_args()

    if not args.watch:
        ap.error("at least one --watch LABEL=PATH is required")

    state_path = Path(args.state)
    if not state_path.is_absolute():
        state_path = ROOT / state_path
    sent = _load_state(state_path)
    watched = [Watched(*parse_watch(spec), from_start=args.from_start)
               for spec in args.watch]

    print(f"[notify_runs] watching {len(watched)} log(s), interval "
          f"{args.interval:.0f}s, state {state_path.name}", flush=True)
    for w in watched:
        print(f"[notify_runs]   {w.label}: {w.path} (from offset {w.offset})",
              flush=True)

    def flush_pending(w: Watched) -> bool:
        """Try to deliver w.pending.  True when nothing is left to send."""
        if w.pending is None:
            return True
        event, marker = w.pending
        key = f"{w.label}:{event}"
        if key in sent:
            w.pending = None
            w.done = True
            return True
        if time.time() - w.last_attempt < args.retry:
            return False
        w.last_attempt = time.time()
        msg = build_message(w.label, event, w.lines)
        ok = notify.send(msg, dry_run=args.dry_run)
        print(f"[notify_runs] {key} -> sent={ok} ({marker.strip()[:90]})",
              flush=True)
        if not ok:
            return False
        sent.add(key)
        _save_state(state_path, sent)
        w.pending = None
        w.done = True
        return True

    try:
        while True:
            pending_left = False
            for w in watched:
                if w.pending is not None:
                    if not flush_pending(w):
                        pending_left = True
                    continue
                if w.done:
                    continue
                event, line = w.poll()
                if event is None:
                    continue
                if event == "fail" and w.quiet_for() < args.stale:
                    continue
                w.pending = (event, line)
                if not flush_pending(w):
                    pending_left = True

            if args.once:
                return 0
            if pending_left:
                # keep the loop alive; the message is retried next poll
                pass
            elif all(w.done for w in watched):
                print("[notify_runs] all watched logs finished", flush=True)
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("[notify_runs] stopped", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
