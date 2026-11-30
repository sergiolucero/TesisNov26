#!/usr/bin/env python3
"""Send ``full3D_colab_run.py`` (``paperGPU`` preset) to a fresh Colab GPU VM.

This is a thin wrapper around the ``colab`` CLI (``google-colab-cli``): it
provisions a GPU runtime, uploads the single self-contained script, runs the
``paperGPU`` preset on the batched torch backend, retrieves the output files
(``out3d_colab/run_paperGPU/`` including ``colab3d_results.zip``), and tears
the VM down -- one command, nothing else to manage.

Usage
-----
    python SCRIPTS/run_papergpu_colab.py                 # T4, float32, 60 min
    python SCRIPTS/run_papergpu_colab.py --gpu A100 --budget 90
    python SCRIPTS/run_papergpu_colab.py --gpu L4 --dtype float64
    python SCRIPTS/run_papergpu_colab.py -- --n-starts 4   # extra script args
    python SCRIPTS/run_papergpu_colab.py --dry-run          # print, don't run

    # concurrent runs: give each one its own --config state file, otherwise
    # the second `colab run` clobbers the first session's registry entry
    # (and a driverless VM gets reclaimed):
    python SCRIPTS/run_papergpu_colab.py --gpu T4   --config out3d_colab/colab_t4.json   -- --out ...
    python SCRIPTS/run_papergpu_colab.py --gpu A100 --config out3d_colab/colab_a100.json -- --out ...

Environment variables (overridden by the flags above)
------------------------------------------------------
    COLAB_AUTH    auth strategy: adc (default) | oauth2 | none
    COLAB_GPU     accelerator: T4 | L4 | G4 | H100 | A100   (default: T4)
    COLAB_DTYPE   torch dtype: float32 (default) | float64
    COLAB_BUDGET  optimizer wall-clock budget in minutes     (default: 60)

Prerequisites
-------------
    pip install google-colab-cli
    gcloud auth application-default login      # ADC, no keyring needed
    # or, if ADC is unavailable:
    colab auth && colab sessions --auth oauth2

``--timeout 0`` is always passed so a long, quiet optimization sweep cannot
trip the CLI's 30 s "no output" watchdog.  The reference one-liner is::

    colab --auth adc run --gpu T4 --timeout 0 full3D_colab_run.py \
        --preset paperGPU --backend torch --dtype float32 --budget 60 --zip
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "full3D_colab_run.py"
sys.path.insert(0, str(Path(__file__).resolve().parent))

GPU_CHOICES = ("T4", "L4", "G4", "H100", "A100")


def parse_args(argv: list[str]) -> argparse.Namespace:
    # Everything after ``--`` is forwarded verbatim to full3D_colab_run.py.
    if "--" in argv:
        sep = argv.index("--")
        runner_argv, script_args = argv[:sep], argv[sep + 1:]
    else:
        runner_argv, script_args = argv, []

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--gpu", default=os.environ.get("COLAB_GPU", "T4"),
                    choices=GPU_CHOICES,
                    help="Colab accelerator (default: T4, or $COLAB_GPU)")
    ap.add_argument("--dtype", default=os.environ.get("COLAB_DTYPE", "float32"),
                    choices=["float32", "float64"],
                    help="torch dtype (default: float32, or $COLAB_DTYPE)")
    ap.add_argument("--budget", type=float,
                    default=float(os.environ.get("COLAB_BUDGET", "60")),
                    help="optimizer wall-clock budget in minutes "
                         "(default: 60, or $COLAB_BUDGET)")
    ap.add_argument("--auth", default=os.environ.get("COLAB_AUTH", "adc"),
                    help="colab --auth value (default: adc, or $COLAB_AUTH)")
    ap.add_argument("--keep", action="store_true",
                    help="leave the VM running after the run (for `colab exec`)")
    ap.add_argument("--config", default=os.environ.get("COLAB_CONFIG"),
                    help="colab --config value: session-state file to use. "
                         "Use a SEPARATE file per concurrent run -- the CLI "
                         "keeps one session per config file and a second "
                         "`colab run` clobbers the first entry (and a "
                         "disconnected VM gets reclaimed). "
                         "(default: the CLI's own ~/.config file)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the command instead of running it")
    ap.add_argument("--no-notify", action="store_true",
                    help="do not send a Telegram message when the run ends")
    ap.add_argument("--no-download", action="store_true",
                    help="do not fetch colab3d_results.zip from the VM"
                         " (default: fetch and unpack it while the session is up)")
    ap.add_argument("--notify-label", default=None,
                    help="name used in the message (default: the --out name)")
    args = ap.parse_args(runner_argv)
    args.script_args = script_args
    return args


def _outdir_from(script_args: list[str]) -> str:
    for i, a in enumerate(script_args):
        if a == "--out" and i + 1 < len(script_args):
            return script_args[i + 1]
        if a.startswith("--out="):
            return a.split("=", 1)[1]
    return "out3d_colab/run_paperGPU"


def _notify_finish(rc: int, outdir: str, elapsed: float, label: str | None,
                   gpu: str, dtype: str) -> None:
    """Best-effort Telegram summary.  Never raises, never changes the exit code."""
    try:
        import notify  # same directory, stdlib only

        name = label or Path(outdir).name
        head = (f"[TESIS] {name} {'finished' if rc == 0 else 'FAILED'} "
                f"(rc={rc})")
        lines = [head, f"gpu: {gpu}, dtype: {dtype}, "
                        f"wall: {elapsed / 60.0:.0f} min", f"out: {outdir}"]
        metrics = Path(outdir) / "metrics.json"
        try:
            m = json.loads(metrics.read_text(encoding="utf-8"))
            opt = m.get("opt", {})
            test = opt.get("test", {}) or {}
            q = opt.get("q_star")
            if q is not None:
                lines.append("q* = [" + ", ".join(f"{float(v):.2f}" for v in q)
                             + f"] m3/d (total {float(opt.get('total_pumping', 0)):.2f})")
            if test:
                lines.append(f"test J = {float(test.get('mean_J', 0)):.0f}, "
                             f"reliability = {float(test.get('reliability', 0)):.3f} "
                             f"(M={test.get('M')})")
            gates = m.get("gates", {})
            if gates:
                failed = [k for k, v in gates.items() if v is False]
                lines.append("gates: " + ("all pass" if not failed
                                          else "FAIL " + ", ".join(failed)))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            lines.append("metrics.json not collected")
        notify.send("\n".join(lines))
    except Exception as exc:  # pragma: no cover - notification is best effort
        print(f"[papergpu-colab] notify skipped: {exc}", file=sys.stderr,
              flush=True)


def _collect(colab: str, args, outdir: str) -> bool:
    """Fetch ``colab3d_results.zip`` from the VM and unpack it locally.

    Without this the results exist only on the VM, and a VM is a cache: it is
    reclaimed once the driver exits, which is how the first level-3 runs were
    lost.  So the zip is pulled while the session is still up, right after a
    successful run, and unpacked next to where the local wrapper expects it.

    Returns True if the archive is on disk.  Never raises: a failed download
    must not turn a good run into a failed exit code.
    """
    if not outdir:
        print("[papergpu-colab] no --out given; not collecting artifacts",
              file=sys.stderr, flush=True)
        return False
    remote = f"content/{outdir.strip('/')}/colab3d_results.zip"
    local_dir = ROOT / outdir
    local_dir.mkdir(parents=True, exist_ok=True)
    local = local_dir / "colab3d_results.zip"
    cmd = [colab]
    if args.config:
        cmd += ["--config", args.config]
    if args.auth and args.auth != "none":
        cmd += ["--auth", args.auth]
    cmd += ["download", remote, str(local)]
    print(f"[papergpu-colab] $ {shlex.join(cmd)}", flush=True)
    try:
        rc = subprocess.call(cmd, cwd=ROOT)
    except OSError as exc:
        print(f"[papergpu-colab] download failed: {exc}", file=sys.stderr, flush=True)
        return False
    if rc != 0 or not local.exists():
        print(f"[papergpu-colab] could not fetch {remote} (rc={rc});"
              " results stay on the VM", file=sys.stderr, flush=True)
        return False
    # a download can be reported as done while the file is still 0 bytes, which
    # bit us once; re-stat before trusting it, then unpack in place
    size = local.stat().st_size
    try:
        import zipfile
        with zipfile.ZipFile(local) as zf:
            zf.extractall(local_dir)
        print(f"[papergpu-colab] collected {local} ({size} B) and unpacked it",
              flush=True)
    except Exception as exc:  # noqa: BLE001 - never fail a good run here
        print(f"[papergpu-colab] zip unreadable ({size} B): {exc}",
              file=sys.stderr, flush=True)
        return False
    return True


def main() -> int:
    args = parse_args(sys.argv[1:])

    colab = os.environ.get("COLAB_BIN") or shutil.which("colab")
    if not colab:
        print(
            "ERROR: 'colab' not found on PATH.\n"
            "Install the Colab client first:\n"
            "    pip install google-colab-cli\n"
            "then authenticate with `gcloud auth application-default login`\n"
            "or `colab auth` (and pass --auth oauth2).\n"
            "Or set COLAB_BIN=/path/to/colab.",
            file=sys.stderr,
        )
        return 2
    if not SCRIPT.exists():
        print(f"ERROR: script not found: {SCRIPT}", file=sys.stderr)
        return 2

    cmd = [colab]
    if args.config:
        cmd += ["--config", args.config]
    if args.auth and args.auth != "none":
        cmd += ["--auth", args.auth]
    cmd += ["run", "--gpu", args.gpu, "--timeout", "0"]
    if args.keep:
        cmd.append("--keep")
    cmd += [
        str(SCRIPT),
        "--preset", "paperGPU",
        "--backend", "torch",
        "--dtype", args.dtype,
        "--budget", str(args.budget),
        "--zip",
    ]
    cmd += args.script_args

    print(f"[papergpu-colab] $ {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return 0

    outdir = _outdir_from(args.script_args)
    started = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc == 0 and not args.no_download:
        _collect(colab, args, outdir)
    if not args.no_notify:
        _notify_finish(rc, outdir, time.time() - started, args.notify_label,
                       args.gpu, args.dtype)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
