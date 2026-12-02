#!/usr/bin/env python3
"""compliance_colab.py -- run the 2001 compliance-region presets on one Colab card.

The "2001 problem" presets (see DOCS/2001_problem.txt) monitor a 4x3 lattice over
the historical plume footprint instead of one downstream point.  This driver runs
the full compliance matrix on the two Colab cards with the established twin
protocol (RUNTIMES.txt: T4 float32 x A100 float64):

    A100 f64:  paperGPU_2001 (90 min) -> paperGPU_2001_level3 (210 min)
    T4   f32:  (collect the in-flight run_level3_ns3, stop its session)
               paperGPU_2001 (90 min) -> paperGPU_2001_level3 (210 min)

Every job passes ``--n-starts 3`` (the 2001 lesson: a single zero start
certifies do-nothing) and runs through SCRIPTS/run_detached_colab.py so a
dropped websocket cannot kill it -- the job is started detached inside the VM
and this driver only polls.

Usage (one process per card, one --config state file per card):
    python SCRIPTS/compliance_colab.py a100
    python SCRIPTS/compliance_colab.py t4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SCRIPTS"))

# pylint: disable=wrong-import-position
import notify  # noqa: E402  (same directory, stdlib only)

CARDS = {"t4": "T4", "a100": "A100"}

JOBS = {
    "a100": [
        dict(preset="paperGPU_2001", dtype="float64", budget=90.0,
             max_wait=10800.0, attempts=20,
             out="out3d_colab/run_paperGPU_2001_a100f64"),
        dict(preset="paperGPU_2001_level3", dtype="float64", budget=210.0,
             max_wait=18000.0, attempts=20,
             out="out3d_colab/run_paperGPU_2001_level3_a100f64"),
    ],
    "t4": [
        dict(preset="paperGPU_2001", dtype="float32", budget=90.0,
             max_wait=10800.0, attempts=12,
             out="out3d_colab/run_paperGPU_2001_t4f32"),
        dict(preset="paperGPU_2001_level3", dtype="float32", budget=210.0,
             max_wait=18000.0, attempts=12,
             out="out3d_colab/run_paperGPU_2001_level3_t4f32"),
    ],
}

# The in-flight T4 job that owns the card until it finishes (launched
# 2026-12-02 by the level3_ns3 detached driver, session in colab_t4.json).
LEVEL3_NS3 = "out3d_colab/run_level3_ns3"
LEVEL3_NS3_WATCH_S = 6 * 3600      # hard budget of the job is 12600 s
POLL_INTERVAL_S = 300
POLL_CELL = """\
import os
p = {out!r}
print("PID", open(os.path.join(p, "pid")).read().strip()
      if os.path.exists(os.path.join(p, "pid")) else "NONE", flush=True)
# the job runs with cwd=/content/tesis_repo, so the zip lands under the repo
# checkout while run.log/pid live at the kernel-relative path.
zip_repo = os.path.join("/content/tesis_repo", p, "colab3d_results.zip")
print("ZIP", "True" if os.path.exists(zip_repo) else "False", flush=True)
log = os.path.join(p, "run.log")
if os.path.exists(log):
    t = open(log, errors="replace").read()
    print("TAIL", t[-400:].replace("\\n", " | "), flush=True)
else:
    print("TAIL NOLOG", flush=True)
"""

PROBE_CELL = """\
import os
p = {out!r}
try:
    pid = open(os.path.join(p, "pid")).read().strip()
except OSError:
    pid = "NONE"
alive = False
if pid != "NONE":
    try:
        os.kill(int(pid), 0)
        alive = True
    except (OSError, ValueError):
        pass
print("ALIVE" if alive else "DEAD", pid, flush=True)
"""


def log(msg: str) -> None:
    print(f"[c2001] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def say(text: str) -> None:
    """Telegram ping.  Never raises; missing credentials are not an error."""
    try:
        notify.send(text)
        log("notified telegram")
    except Exception as exc:  # noqa: BLE001
        log(f"notify skipped: {exc}")


def colab_base(card: str) -> list[str]:
    return ["colab", "--config", f"out3d_colab/colab_{card}.json",
            "--auth", "oauth2"]


def stop_card_session(card: str) -> None:
    """Stop whatever session this card's state file points at, freeing quota."""
    cfg = ROOT / f"out3d_colab/colab_{card}.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    for name in list(data):
        log(f"stopping session {name}")
        subprocess.run(colab_base(card) + ["stop", "-s", name],
                       cwd=ROOT, capture_output=True, timeout=300)


def collect_level3_ns3(card_cfg: str) -> bool:
    """Wait for the in-flight level3_ns3 zip, download+unpack it, stop its VM.

    Returns True once the artifacts are local (or were already there).
    """
    out = ROOT / LEVEL3_NS3
    zip_local = out / "colab3d_results.zip"
    if zip_local.exists() and zip_local.stat().st_size > 0:
        log("level3_ns3 zip already local; skipping watch")
        return True

    poll_py = ROOT / "out3d_colab" / "poll_level3_ns3.py"
    poll_py.write_text(POLL_CELL.format(out=LEVEL3_NS3), encoding="utf-8")

    say("[TESIS] c2001 T4: waiting for level3_ns3 to finish, then "
        "paperGPU_2001 f32 -> paperGPU_2001_level3 f32")
    deadline = time.time() + LEVEL3_NS3_WATCH_S
    while time.time() < deadline:
        proc = subprocess.run(colab_base("t4")
                              + ["exec", "-f", str(poll_py), "--timeout", "120"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=420)
        txt = proc.stdout or ""
        if "ZIP True" in txt or "zipped ->" in txt:
            log("level3_ns3 zip ready on the VM; downloading")
            remote = (f"content/tesis_repo/{LEVEL3_NS3}/colab3d_results.zip")
            dl = subprocess.run(colab_base("t4")
                                + ["download", remote, str(zip_local)],
                                cwd=ROOT, capture_output=True, text=True,
                                timeout=900)
            if dl.returncode != 0 or not zip_local.exists():
                log(f"level3_ns3 download failed: "
                    f"{(dl.stderr or dl.stdout).strip()[:200]}")
                return False
            if zip_local.stat().st_size == 0:
                time.sleep(5)
            try:
                with zipfile.ZipFile(zip_local) as z:
                    z.extractall(out)
                log(f"level3_ns3 collected ({zip_local.stat().st_size} B, "
                    f"{len(zipfile.ZipFile(zip_local).namelist())} entries)")
            except zipfile.BadZipFile as exc:
                log(f"level3_ns3 zip unreadable: {exc}")
                return False
            stop_card_session("t4")
            say("[TESIS] c2001 T4: level3_ns3 collected, session stopped; "
                "launching paperGPU_2001 f32")
            return True
        tail = txt.split("TAIL ", 1)[1].strip() if "TAIL " in txt else "?"
        log(f"level3_ns3 still running ({tail[:160]})")
        time.sleep(POLL_INTERVAL_S)
    say("[TESIS] c2001 T4: level3_ns3 did not finish in the watch window")
    return False


def remote_job_alive(card: str, out: str) -> bool:
    """True if a detached job process for ``out`` is still alive on the VM."""
    probe = ROOT / "out3d_colab" / "probe_job.py"
    probe.write_text(PROBE_CELL.format(out=out), encoding="utf-8")
    try:
        proc = subprocess.run(colab_base(card)
                              + ["exec", "-f", str(probe), "--timeout", "120"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=420)
        return "ALIVE" in (proc.stdout or "")
    except subprocess.TimeoutExpired:
        return False


def run_job(card: str, job: dict) -> bool:
    """Run one compliance job through the detached driver, retry once on a
    provisioning/download failure.  Returns True if the zip is local."""
    cfg = f"out3d_colab/colab_{card}.json"
    argv_base = [sys.executable, "-u",
                 str(ROOT / "SCRIPTS" / "run_detached_colab.py"),
                 "--gpu", CARDS[card], "--dtype", job["dtype"],
                 "--budget", str(job["budget"]),
                 "--config", cfg, "--auth", "oauth2",
                 "--attempts", str(job["attempts"]),
                 "--max-wait", str(job["max_wait"]),
                 "--preset", job["preset"], "--n-starts", "3",
                 "--out", job["out"]]
    local_zip = ROOT / job["out"] / "colab3d_results.zip"
    label = f"{CARDS[card]} {job['preset']} {job['dtype']}"
    if local_zip.exists() and local_zip.stat().st_size > 0:
        log(f"job {label}: zip already local; skipping (restart safety)")
        return True
    say(f"[TESIS] c2001 {label}: launching "
        f"(budget {job['budget']:.0f} min, 3 starts)")
    for attempt in (1, 2):
        argv = list(argv_base)  # never mutate across attempts
        if not local_zip.exists() and remote_job_alive(card, job["out"]):
            argv += ["--attach"]
            log("remote job already alive; collecting with --attach")
        log(f"job {label} attempt {attempt}: {' '.join(argv)}")
        rc = subprocess.call(argv, cwd=ROOT)
        if local_zip.exists() and local_zip.stat().st_size > 0:
            say(f"[TESIS] c2001 {label}: DONE, results in {job['out']}")
            stop_card_session(card)
            return True
        log(f"job {label} attempt {attempt} rc={rc}, no zip; "
            f"{'retrying in 300 s' if attempt == 1 else 'giving up'}")
        if attempt == 1:
            time.sleep(300)
    say(f"[TESIS] c2001 {label}: FAILED after 2 attempts")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("card", choices=sorted(CARDS))
    args = ap.parse_args()
    card = args.card

    lock = ROOT / "out3d_colab" / f"c2001_{card}.lock"
    if lock.exists():
        log(f"lock {lock.name} exists; another {card} orchestrator may be "
            "running. Remove it to force.")
        return 1
    lock.write_text(str(time.time()), encoding="utf-8")

    log(f"compliance orchestrator for {CARDS[card]} "
        f"({len(JOBS[card])} jobs)")
    if card == "t4" and not collect_level3_ns3(f"out3d_colab/colab_{card}.json"):
        log("could not free the T4; running the jobs anyway (provisioning "
            "will retry)")
    ok = True
    for job in JOBS[card]:
        if not run_job(card, job):
            ok = False
    say(f"[TESIS] c2001 {CARDS[card]}: card plan "
        f"{'complete' if ok else 'finished with failures'}")
    log(f"card plan {'complete' if ok else 'finished with failures'}")
    lock.unlink(missing_ok=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
