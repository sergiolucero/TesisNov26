#!/usr/bin/env python
"""Probe which Colab accelerator classes will actually give us a runtime.

The fleet has two distinct failure modes and they need different responses:

* ``Service Unavailable`` / 503 -- the pool is out of capacity *right now*;
  waiting an hour and retrying is the right move.
* ``may not have quota or entitlement`` -- the account will not be given that
  accelerator at all; waiting is pointless, and the run has to change card or
  wait for the quota window to reset.

A launch that burns eight retries cannot tell them apart, because it is not
looking.  This script does one attempt per accelerator, classifies the answer,
and prints a table.  It stops every session it creates (a probe that leaves
sessions alive occupies the only free GPU slot and blocks the real run -- a
mistake this project has already made once).

Usage::

    python SCRIPTS/colab_gpu_probe.py                 # T4, L4, A100
    python SCRIPTS/colab_gpu_probe.py --gpus T4,A100 --json out3d_colab/probe.json
    python SCRIPTS/colab_gpu_probe.py --sessions      # just list live sessions
    python SCRIPTS/colab_gpu_probe.py --dry-run       # print the commands only

Exit codes: 0 at least one accelerator is available, 2 none, 3 authentication
failed (in which case nothing else was tried).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

# Accelerator classes the CLI accepts (colab new --help): T4, L4, G4, H100, A100.
DEFAULT_GPUS = ["T4", "L4", "A100"]

# (regex, verdict, what it means for the operator)
SIGNATURES: list[tuple[str, str, str]] = [
    (r"ready|run-[0-9a-z]{6}", "available", "a runtime was handed out"),
    (r"may not have quota or entitlement", "no-entitlement",
     "the account is not entitled to this accelerator; retrying will not help"),
    (r"allocation refused", "stale-session",
     "another session holds the slot; stop it (colab stop -s <id>)"),
    (r"service unavailable", "capacity-503",
     "the pool is empty right now; retry later"),
    (r"quota|resource[- ]exhausted|rate limit", "quota",
     "a use limit was hit; it resets on its own schedule"),
    (r"defaultcredentials|invalid_grant|authentication|reauth|401|403", "auth",
     "credentials are missing or expired; run: colab sessions --auth oauth2"),
    (r"unrecognized arguments|no such option", "cli",
     "this colab CLI does not support the flag (version mismatch)"),
]

# ``colab new`` prints "Creating session '745dad'..." and then "Session READY."
# The six-hex name is what ``stop -s`` wants, and it is NOT the long server-side
# name shown by ``colab sessions`` (gpu-t4-s-usc1a0-...), so both are captured.
SESSION_RE = re.compile(r"creating session '([A-Za-z0-9][A-Za-z0-9_-]{2,})'")
REMOTE_RE = re.compile(r"\b(run-[0-9a-z]{4,}|gpu-[a-z0-9]+-s-[a-z0-9]+-[a-z0-9]+)\b")


def log(msg: str) -> None:
    print(f"[probe] {msg}", flush=True)


def find_colab() -> list[str]:
    """Locate the ``colab`` executable (honours COLAB_BIN)."""
    override = os.environ.get("COLAB_BIN")
    if override:
        return shlex.split(override)
    found = shutil.which("colab")
    if not found:
        sys.exit(
            "ERROR: 'colab' not found on PATH.\n"
            "    pip install google-colab-cli\n"
            "    colab sessions --auth oauth2\n"
            "or set COLAB_BIN='/path/to/colab'."
        )
    return [found]


def classify(rc: int, out: str) -> tuple[str, str]:
    """Map one attempt's return code and output onto (verdict, explanation).

    Success is decided by the return code first: the CLI can print the word
    'ready' while failing, so a non-zero exit never counts as available.
    """
    text = out.lower()
    if rc == 124:
        return "timeout", "no answer inside the per-attempt budget (still queueing)"
    if rc == 0:
        # A zero exit is only a usable answer if a session was actually named.
        if SESSION_RE.search(out.lower()) or "session ready" in text:
            return "available", "a runtime was handed out"
        return "unknown", "exit 0 but no session id in the output"
    for pattern, verdict, why in SIGNATURES:
        if verdict == "available":
            continue  # only reachable with rc == 0, handled above
        if re.search(pattern, text):
            return verdict, why
    if rc == -1073741502:  # 0xC0000135: a mis-fired launcher, not a missing DLL
        return "launcher", "the CLI process never started (0xC0000135)"
    return "error", f"unrecognised failure (rc={rc})"


def run(cmd: Sequence[str], timeout: float,
        runner: Callable[..., subprocess.CompletedProcess] | None = None
        ) -> tuple[int, str, float]:
    """Run one command, returning (rc, combined output, seconds)."""
    runner = runner or subprocess.run
    t0 = time.time()
    try:
        proc = runner(list(cmd), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        partial = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", "replace")
        return 124, partial + f"\n(timed out after {timeout:.0f} s)", time.time() - t0
    except OSError as exc:
        return 127, str(exc), time.time() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out, time.time() - t0


def probe_one(colab: list[str], accel: str, config: Path, auth: str,
              timeout: float, keep: bool,
              runner: Callable[..., subprocess.CompletedProcess] | None = None
              ) -> dict:
    """One provisioning attempt for one accelerator, then clean up."""
    config.parent.mkdir(parents=True, exist_ok=True)
    new_cmd = list(colab) + ["--config", str(config), "--auth", auth,
                             "new", "--gpu", accel]
    rc, out, secs = run(new_cmd, timeout, runner)
    verdict, why = classify(rc, out)
    session = None
    match = SESSION_RE.search(out.lower())
    if match:
        session = match.group(1)

    row = {
        "accelerator": accel,
        "verdict": verdict,
        "rc": rc,
        "seconds": round(secs, 1),
        "session": session,
        "explanation": why,
        "output_tail": out.strip().splitlines()[-3:],
    }

    if verdict == "available" and session and not keep:
        # ``stop`` needs the SAME --config that created the session; without it
        # the CLI looks in the default state file and answers "not found" while
        # the runtime keeps running and holding the slot.
        stop = list(colab) + ["--config", str(config), "--auth", auth,
                              "stop", "-s", session]
        src, sout, _ = run(stop, min(timeout, 120), runner)
        if src != 0:  # fall back to the config's current session
            src, sout, _ = run(list(colab) + ["--config", str(config),
                                              "--auth", auth, "stop"],
                               min(timeout, 120), runner)
        row["stopped"] = src == 0
        row["stop_output_tail"] = sout.strip().splitlines()[-2:]
        log(f"{accel}: released {session} (rc={src})")
    elif verdict == "available" and session:
        row["stopped"] = False
        log(f"{accel}: kept {session} (--keep)")

    return row


def list_sessions(colab: list[str], auth: str,
                  runner: Callable[..., subprocess.CompletedProcess] | None = None
                  ) -> str:
    rc, out, _ = run(list(colab) + ["--auth", auth, "sessions"], 180, runner)
    return out.strip() if rc == 0 else f"(sessions listing failed, rc={rc})\n{out.strip()}"


def main(argv: Sequence[str] | None = None,
         runner: Callable[..., subprocess.CompletedProcess] | None = None,
         colab: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="One provisioning attempt per Colab accelerator class, "
                    "classified and cleaned up.")
    ap.add_argument("--gpus", default=",".join(DEFAULT_GPUS),
                    help=f"comma-separated accelerators (default {','.join(DEFAULT_GPUS)}; "
                         "the CLI accepts T4, L4, G4, H100, A100)")
    ap.add_argument("--auth", default=os.environ.get("COLAB_AUTH", "oauth2"),
                    choices=["oauth2", "adc"])
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="seconds per attempt (the CLI can spend ~200 s on its "
                         "own retries before answering)")
    ap.add_argument("--pause", type=float, default=15.0,
                    help="seconds between attempts, so a burst is not read as abuse")
    ap.add_argument("--state-dir", default="out3d_colab/probe",
                    help="where the per-accelerator session-state files live")
    ap.add_argument("--json", default=None, help="write the table as JSON here")
    ap.add_argument("--keep", action="store_true",
                    help="leave a provisioned session running (it then blocks the slot)")
    ap.add_argument("--sessions", action="store_true",
                    help="only list the live sessions, do not probe")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands that would be run")
    args = ap.parse_args(argv)

    cli = colab if colab is not None else find_colab()
    accels = [a.strip().upper() for a in args.gpus.split(",") if a.strip()]

    log("live sessions before the probe:")
    print(list_sessions(cli, args.auth, runner) or "(none)")

    if args.sessions:
        return 0

    if args.dry_run:
        for accel in accels:
            cfg = Path(args.state_dir) / f"probe_{accel.lower()}.json"
            print(" ".join(cli + ["--config", str(cfg), "--auth", args.auth,
                                  "new", "--gpu", accel]))
        return 0

    rows: list[dict] = []
    for i, accel in enumerate(accels):
        if i and args.pause:
            time.sleep(args.pause)
        cfg = Path(args.state_dir) / f"probe_{accel.lower()}.json"
        log(f"trying {accel} ...")
        row = probe_one(cli, accel, cfg, args.auth, args.timeout, args.keep, runner)
        log(f"{accel}: {row['verdict']} in {row['seconds']:.0f} s "
            f"-- {row['explanation']}")
        rows.append(row)
        if row["verdict"] == "auth":
            log("authentication failed; not trying further accelerators")
            break

    width = max(len(r["accelerator"]) for r in rows) if rows else 3
    print()
    print(f"{'gpu'.ljust(width)}  {'verdict':<13} {'time':>7}  explanation")
    print("-" * (width + 48))
    for r in rows:
        print(f"{r['accelerator'].ljust(width)}  {r['verdict']:<13} "
              f"{r['seconds']:>6.0f}s  {r['explanation']}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps({"auth": args.auth, "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "rows": rows}, indent=2), encoding="utf-8")
        log(f"wrote {args.json}")

    if any(r["verdict"] == "auth" for r in rows):
        return 3
    return 0 if any(r["verdict"] == "available" for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
