#!/usr/bin/env python3
"""run_detached_colab.py -- run a long job on a Colab GPU without streaming it.

Why this exists
---------------
``run_papergpu_colab.py`` uses ``colab run``, which *streams* the whole job over
one websocket held open by the local process.  A brief local network blip kills
that socket and the run dies with ``RuntimeError: Connection was lost.`` --- this
has now happened three times (level-3 T4 first attempt, level-2, and the
M_train=1024 paper run at iteration 6), each time losing everything because
``full3D_colab_run.py`` writes its results only at the end.

This driver inverts the dependency: the job is started *detached inside the VM*
(a nohup-style process writing its own stdout to a log file), and the local
connection is only ever used for short round trips --- one to launch, then a poll
every ``--interval`` seconds that prints new log lines.  If a poll fails, the
job keeps running and the next poll picks the log back up.  When the job prints
its completion marker the artifacts are downloaded and unpacked.

Layout on the VM
----------------
    /content/tesis_repo        git clone of the public repo at COMMIT
    /content/tesis_repo/<outdir>/run.log   the job's stdout+stderr (tail = progress)
    /content/tesis_repo/<outdir>/colab3d_results.zip

The download path is therefore ``content/tesis_repo/<outdir>/...``, not
``content/<outdir>/...``: the job runs with the clone as its working directory.
Note that ``colab ls content`` is not reliable for confirming this --- it can
list unrelated files --- so the path is checked by downloading.

Usage::

    python SCRIPTS/run_detached_colab.py --preset paper --m-train 1024 \\
        --n-starts 3 --out out3d_colab/run_paper_m1024

    python SCRIPTS/run_detached_colab.py --dry-run ...   # print, do not launch
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB = os.environ.get("COLAB_EXE") or shutil.which("colab") or "colab"
REPO = "https://github.com/sergiolucero/TesisNov26"
DONE_MARK = "zipped ->"

START_CELL = '''\
import os, subprocess, sys, shlex
repo = "/content/tesis_repo"
url = {url!r}
commit = {commit!r}
if not os.path.isdir(os.path.join(repo, ".git")):
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", url, repo], check=True)
def _try(cmd):
    return subprocess.run(cmd, check=False, capture_output=True).returncode
if _try(["git", "-C", repo, "cat-file", "-e", commit + "^{commit}"]) != 0:
    # GitHub refuses `fetch origin <sha>` for non-tip commits, so fall back to
    # fetching every branch and checking out the commit from there.
    if _try(["git", "-C", repo, "fetch", "--quiet", "origin", commit]) != 0:
        subprocess.run(["git", "-C", repo, "fetch", "--quiet", "origin"], check=True)
subprocess.run(["git", "-C", repo, "checkout", "--quiet", commit], check=True)
subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], check=True)
os.makedirs({outdir!r}, exist_ok=True)
log = open(os.path.join({outdir!r}, "run.log"), "w", buffering=1)
cmd = [sys.executable, "-u", os.path.join(repo, "full3D_colab_run.py")] + shlex.split({args!r})
print("LAUNCHING", " ".join(cmd), flush=True)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")
p = subprocess.Popen(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True, env=env)
open(os.path.join({outdir!r}, "pid"), "w").write(str(p.pid))
print("LAUNCHED pid", p.pid, flush=True)
'''

POLL_CELL = '''\
import os
path = os.path.join({outdir!r}, "run.log")
if not os.path.exists(path):
    print("NOLOG", flush=True)
else:
    with open(path, "r", errors="replace") as f:
        text = f.read()
    print("SIZE", len(text), flush=True)
    print("----BEGIN----", flush=True)
    print(text[-{limit}:], flush=True)
    print("----END----", flush=True)
'''

ALIVE_CELL = '''\
import os
pid = os.path.join({outdir!r}, "pid")
print("PID", open(pid).read().strip() if os.path.exists(pid) else "NONE", flush=True)
print("ZIP", os.path.exists(os.path.join({outdir!r}, "colab3d_results.zip")), flush=True)
'''


def _colab(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([COLAB] + args, capture_output=True, text=True,
                          timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--budget", type=float, default=90.0)
    ap.add_argument("--config", default="out3d_colab/colab_t4.json",
                    help="colab CLI state file (one per card)")
    ap.add_argument("--auth", default="oauth2")
    ap.add_argument("--commit", default=None,
                    help="git commit of the repo to run (default: local HEAD)")
    ap.add_argument("--out", default=None, help="run dir, relative to the repo")
    ap.add_argument("--interval", type=float, default=60.0, help="poll seconds")
    ap.add_argument("--limit", type=int, default=1_500_000,
                    help="bytes of log to fetch per poll")
    ap.add_argument("--max-wait", type=float, default=3 * 3600.0)
    ap.add_argument("--attempts", type=int, default=12,
                    help="provisioning attempts (503s and capacity refusals are "
                         "transient on this account)")
    ap.add_argument("--pause", type=float, default=150.0,
                    help="seconds between provisioning attempts")
    ap.add_argument("--attach", action="store_true",
                    help="do not launch: poll and collect a job already running "
                         "in <out>/ on the session named by --config (use "
                         "after a driver lost its polls)")
    ap.add_argument("--prior", action="append", default=None,
                    metavar="KEY=VALUE",
                    help="forwarded to full3D_colab_run.py --prior (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--script-args", default="",
                    help="extra args for full3D_colab_run.py, e.g. '--zip'")
    # convenience passthroughs, appended to the script args
    for name, dst in (("--preset", "--preset"), ("--m-train", "--m-train"),
                      ("--n-starts", "--n-starts"), ("--max-evals", "--max-evals"),
                      ("--n-kl-cap", "--n-kl-cap"),
                      ("--cvar-margin", "--cvar-margin"),
                      ("--batch-chunk", "--batch-chunk"),
                      ("--flow-chunk", "--flow-chunk"),
                      ("--seed", "--seed"), ("--seed-train", "--seed-train"),
                      ("--seed-test", "--seed-test"),
                      ("--pin-wells-json", "--pin-wells-json")):
        ap.add_argument(name, dest=dst.replace("-", "").replace("--", ""),
                        default=None)
    args, unknown = ap.parse_known_args()
    if unknown:
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")

    commit = args.commit
    if not commit:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    outdir = args.out or "out3d_colab/run_detached"
    script_args = []
    if args.preset:
        script_args += ["--preset", args.preset]
    script_args += ["--backend", "torch", "--dtype", args.dtype,
                    "--budget", str(args.budget), "--zip"]
    if args.mtrain:
        script_args += ["--m-train", str(args.mtrain)]
    if args.nstarts:
        script_args += ["--n-starts", str(args.nstarts)]
    if args.maxevals:
        script_args += ["--max-evals", str(args.maxevals)]
    if args.cvarmargin:
        script_args += ["--cvar-margin", str(args.cvarmargin)]
    if args.nklcap:
        script_args += ["--n-kl-cap", str(args.nklcap)]
    if args.batchchunk:
        script_args += ["--batch-chunk", str(args.batchchunk)]
    if args.flowchunk:
        script_args += ["--flow-chunk", str(args.flowchunk)]
    for flag, dest in (("--seed", "seed"), ("--seed-train", "seedtrain"),
                       ("--seed-test", "seedtest")):
        val = getattr(args, dest, None)
        if val:
            script_args += [flag, str(val)]
    for val in (args.prior or []):
        script_args += ["--prior", str(val)]
    if args.pinwellsjson:
        script_args += ["--pin-wells-json", str(args.pinwellsjson)]
    if args.script_args:
        script_args += args.script_args.split()
    script_args += ["--out", outdir]

    print(f"[detached] repo {REPO} @ {commit[:12]}")
    print(f"[detached] script args: {' '.join(script_args)}")
    if args.dry_run:
        print("[detached] dry run: would create a session, run start cell, poll, download")
        return 0

    tmproot = Path(tempfile.mkdtemp(prefix="colab_detached_"))
    base = ["--config", args.config, "--auth", args.auth]
    started = time.time()

    # 1. rent the VM and launch detached (skipped with --attach)
    if args.attach:
        print("[detached] attach mode: polling an existing remote run", flush=True)
    start_py = tmproot / "start_cell.py"
    start_py.write_text(START_CELL.format(url=REPO, commit=commit, outdir=outdir,
                                          args=" ".join(script_args)),
                        encoding="utf-8")
    launch_cmd = [COLAB] + base + ["run", "--gpu", args.gpu, "--timeout", "0",
                                    "--keep", str(start_py)]
    rc = 0 if args.attach else 1
    for attempt in range(1, 1 if args.attach else args.attempts + 1):
        print(f"[detached] provisioning attempt {attempt}/{args.attempts} ...",
              flush=True)
        rc = subprocess.run(launch_cmd, cwd=ROOT, timeout=1800).returncode
        if rc == 0:
            break
        if attempt < args.attempts:
            print(f"[detached] attempt {attempt} failed rc={rc}; "
                  f"retrying in {args.pause:.0f}s", flush=True)
            time.sleep(args.pause)
    if rc != 0:
        print(f"[detached] launch gave up after {args.attempts} attempts", flush=True)
        return rc

    # 2. poll the remote log
    poll_py = tmproot / "poll_cell.py"
    poll_py.write_text(POLL_CELL.format(outdir=outdir, limit=args.limit),
                       encoding="utf-8")
    alive_py = tmproot / "alive_cell.py"
    alive_py.write_text(ALIVE_CELL.format(outdir=outdir), encoding="utf-8")

    seen_end = 0
    done = False
    poll_failures = 0
    while time.time() - started < args.max_wait:
        time.sleep(args.interval)
        try:
            proc = _colab(base + ["exec", "-f", str(poll_py),
                          "--timeout", "120"], timeout=300)
            out, err = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            # a hung poll says nothing about the job: count it and go on,
            # never let it kill the collector (a 3h run was lost this way)
            out, err = "", "poll timed out after 300s"
        if "----BEGIN----" in out and "----END----" in out:
            text = out.split("----BEGIN----", 1)[1].rsplit("----END----", 1)[0]
            if text:
                chunk = text.encode("utf-8", "replace")
                if len(chunk) > seen_end:
                    new = chunk[seen_end:].decode("utf-8", "replace")
                    for line in new.splitlines():
                        print("  | " + line, flush=True)
                    seen_end = len(chunk)
                for line in text.splitlines():
                    if DONE_MARK in line:
                        done = True
        else:
            msg = (err or out).strip()
            # The VM disappears when the job dies: only that is fatal.  A
            # poll timeout means the kernel is busy (the job pegs both T4
            # cores), so keep asking until --max-wait expires.
            gone = ("No active sessions" in msg
                    or "Session not found" in msg)
            if gone:
                print(f"[detached] session is gone: {msg[:160]}", flush=True)
                break
            poll_failures += 1
            print(f"[detached] poll {poll_failures} returned nothing "
                  f"(job keeps running): {msg[:120]}", flush=True)
            continue
        if done:
            break

    if not done:
        print("[detached] no completion marker; checking for a zip anyway", flush=True)

    # 3. collect artifacts
    local_out = ROOT / outdir
    local_out.mkdir(parents=True, exist_ok=True)
    remote_zip = f"content/tesis_repo/{outdir}/colab3d_results.zip"
    local_zip = local_out / "colab3d_results.zip"
    print(f"[detached] downloading {remote_zip}", flush=True)
    dl = None
    for attempt in range(1, 6):
        try:
            dl = _colab(base + ["download", remote_zip, str(local_zip)],
                        timeout=900)
        except subprocess.TimeoutExpired:
            dl = None
        ok = dl is not None and dl.returncode == 0 and local_zip.exists()
        if ok:
            break
        msg = "timed out" if dl is None else (dl.stderr or dl.stdout).strip()[:200]
        print(f"[detached] download attempt {attempt}/5 failed: {msg}", flush=True)
        time.sleep(30 * attempt)
    if dl is None or dl.returncode != 0 or not local_zip.exists():
        print("[detached] download gave up; the zip may still be on the VM",
              flush=True)
        return 1
    if local_zip.stat().st_size == 0:
        time.sleep(3)
    try:
        with zipfile.ZipFile(local_zip) as z:
            names = z.namelist()
            z.extractall(local_out)
        print(f"[detached] unpacked {len(names)} entries into {outdir}", flush=True)
    except zipfile.BadZipFile as exc:
        print(f"[detached] bad zip: {exc}", flush=True)
        return 1

    meta = {"commit": commit, "out": outdir, "script_args": script_args,
            "gpu": args.gpu, "dtype": args.dtype, "wall_s": round(time.time() - started, 1),
            "done_marker": done}
    (local_out / "detached_run.json").write_text(json.dumps(meta, indent=1),
                                                 encoding="utf-8")
    print(f"[detached] finished in {meta['wall_s']}s "
          f"({'complete' if done else 'marker not seen'})", flush=True)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
