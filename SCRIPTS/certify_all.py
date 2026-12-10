#!/usr/bin/env python3
"""certify_all.py -- the parallel reliability-certification experiment.

``certify_policy.py`` scores one policy on one shard of fresh scenarios.  This
driver runs the whole experiment: every gate-passing policy is re-scored on an
ensemble an order of magnitude larger than the 128 test scenarios the runs used,
with the *same* held-out seeds for policies that share a grid (so the comparison
is paired, scenario by scenario), and the scenario axis is sharded across
processes -- each flow + transport solve is independent, so the work is
embarrassingly parallel.

Design
------
* ``paperGPU`` (64x32x16): 1024 fresh scenarios -- enough that the Wilson
  half-width at p=0.96 is ~1.2%, i.e. the interval can actually resolve 0.94.
* ``paper`` grid (32x16x8), three policies on identical scenarios: the four-well
  4x12.5, the one-well m256 policy, and the fragile one-well m64 policy.
* ``paperGPU_big`` (64x128x16): 256 scenarios -- its reliability is ~0.10, far
  from the gate, so precision is cheap here.

The do-nothing baseline is skipped: it is already known to be 0.0 and would
double the cost.

Usage::

    python SCRIPTS/certify_all.py                 # 4 workers, full experiment
    python SCRIPTS/certify_all.py --workers 2 --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import local_guard  # noqa: E402  (rule 0: heavy jobs never run locally)

_spec = importlib.util.spec_from_file_location(
    "certify_policy", ROOT / "SCRIPTS" / "certify_policy.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

OUT = ROOT / "out3d_colab" / "certify"

# label, run dir, scenarios, shards  (shards run in parallel)
JOBS = [
    ("paperGPU_2well",   "run_paperGPU",            1024, 4),
    ("paper_4well",      "run_paper_local",         2048, 4),
    ("paper_1well_m256", "run_paper_m256",          2048, 4),
    ("paper_1well_m64",  "run_paper_torch",         2048, 4),
    ("big_capacity",     "run_paperGPU_big_a100f64", 256, 4),
    # small grids: these runs quoted reliabilities from 12, 24 and 48 test
    # scenarios, where the Wilson interval is +/-8 to +/-17 points -- wider than
    # the margin to the gate.  The grids are cheap (0.02-0.13 s/scenario on one
    # CPU core), so certifying them at n=2048 costs seconds, not minutes.
    ("smoke_12x6x3",     "run_smoke",               2048, 4),
    ("quick_4well",      "run_quick_numpy",         2048, 4),
    ("quick_1well",      "run_quick_torch",         2048, 4),
    ("full_4well",       "run_full",                2048, 4),
    # 8,000 cells: the mid rung of the 3D ladder, and the one row of it whose
    # policy file was lost, so it could not be certified at all.  The rerun
    # reports 0.833 on 48 test scenarios; this measures the real number.
    ("size_mid_2well",   "run_size_mid",            2048, 2),
    # M_train sweep: the same grid and wells, more training scenarios. Scored on
    # the SAME held-out seeds as the M=64/M=256 paper policies, so the basin
    # comparison is paired scenario by scenario.
    ("paper_1well_m1024", "run_paper_m1024",        2048, 4),
    # The 2001 problem (initial field + compliance lattice), both cards. The
    # runs report 0.8984 on 128 test scenarios on both cards; here is what that
    # number is worth at ten times the sample. Same held-out seeds as the
    # paperGPU policies above, so the comparison is paired.
    ("paperGPU_2001_t4",   "run_paperGPU_2001_t4f32",  1024, 4),
    ("paperGPU_2001_a100", "run_paperGPU_2001_a100f64", 1024, 4),
]

SEED0 = 600000  # disjoint from training seeds (1000...) and test seeds (500000...)


def _shard(job_label: str, run_dir: str, seed0: int, n: int, threads: int,
           dry: bool) -> dict:
    out = OUT / "shards" / f"{job_label}_s{seed0}_n{n}.json"
    cmd = [sys.executable, str(ROOT / "SCRIPTS" / "certify_policy.py"),
           "--run", str(ROOT / "out3d_colab" / run_dir),
           "--m-test", str(n), "--chunk", "32", "--seed0", str(seed0),
           "--threads", str(threads), "--no-baseline", "--out", str(out)]
    rec = {"job": job_label, "seed0": seed0, "n": n, "out": str(out),
           "cmd": cmd, "rc": None, "wall_s": None}
    if dry:
        print("  would run:", " ".join(cmd[1:]))
        return rec
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["rc"] = proc.returncode
    tail = [ln for ln in proc.stdout.splitlines() if "[certify]" in ln]
    rec["log"] = tail[-3:]
    if proc.returncode != 0:
        rec["err"] = proc.stderr[-1500:]
    print(f"  {job_label} s{seed0} n{n}: rc={rec['rc']} {rec['wall_s']}s", flush=True)
    return rec


def merge(job: str, shard_files: list[Path]) -> dict:
    G: list[float] = []
    J: list[float] = []
    meta = None
    for f in shard_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        meta = meta or d
        G.extend(d["policy"]["G"])
        # per-scenario J is not stored; recompute the mean from the shard mean
        J.append((d["policy"]["mean_J"], d["policy"]["n_scen"]))
    n = len(G)
    k = int(sum(1 for g in G if g <= 0.0))
    # the optimizer's tail statistics, at the same alpha the runs used: the
    # penalized objective is f = mean_J + rho_g * max(CVaR_alpha(G), 0)^2, and
    # comparing it across policies at large n says which basin a large-sample
    # search would prefer -- which is a different question from reliability.
    alpha = 0.05
    rho_g = 1.0e6
    Gs = sorted(G)
    kt = max(1, int(round(alpha * n)))
    cvar_G = sum(Gs[-kt:]) / kt
    mean_G = sum(G) / n
    rel = k / n
    lo_w, hi_w = cp.wilson(k, n)
    lo_j, hi_j = cp.jeffreys(k, n)
    return {
        "job": job,
        "grid": meta["grid"],
        "n_kl": meta["n_kl"],
        "n_scen": n,
        "hits": k,
        "reliability": rel,
        "wilson95": [lo_w, hi_w],
        "jeffreys95": [lo_j, hi_j],
        "wilson_excludes_094": bool(lo_w >= 0.94),
        "point_clears_094": bool(rel >= 0.94),
        "mean_J": sum(m * c for m, c in J) / sum(c for _, c in J),
        "mean_G": mean_G,
        "cvar_G": cvar_G,
        "pen_f": sum(m * c for m, c in J) / sum(c for _, c in J)
                 + rho_g * max(cvar_G, 0.0) ** 2,
        "active_wells": meta["policy"]["active_wells"],
        "sum_q": meta["policy"]["sum_q"],
        "n_failed_scen": n - k,
        "G": G,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent shard processes (1 thread each)")
    ap.add_argument("--only", default="", help="comma list of job labels")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--remerge", action="store_true",
                    help="rebuild the report from the shard files already "
                         "on disk, without simulating (a partial --only run "
                         "would otherwise replace the whole report)")
    ap.add_argument("--report", type=Path, default=OUT / "certification.json")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    jobs = [j for j in JOBS if not only or j[0] in only]
    if not (args.remerge or args.dry_run):
        # rule 0: this re-scores thousands of scenarios on the paper+ grids.
        local_guard.guard("certify_all",
                          n_scen=max((j[2] for j in jobs), default=0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    summary: list[dict] = []

    for label, run_dir, m_test, shards in jobs:
        per = m_test // shards
        assert per * shards == m_test, (label, m_test, shards)
        print(f"[{label}] {m_test} scenarios in {shards} shards of {per} "
              f"(grid {run_dir})", flush=True)
        t0 = time.time()
        if args.remerge:
            files = sorted((OUT / "shards").glob(f"{label}_s*.json"))
            if not files:
                print(f"[{label}] no shards on disk", flush=True)
                continue
            merged = merge(label, files)
            merged["wall_s"] = 0.0
            summary.append(merged)
            print(f"[{label}] remerged {merged['hits']}/{merged['n_scen']} "
                  f"rel {merged['reliability']:.4f}", flush=True)
            continue
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            recs = list(pool.map(
                lambda i: _shard(label, run_dir, SEED0 + i * per, per, 1,
                                 args.dry_run),
                range(shards)))
        files = [Path(r["out"]) for r in recs if r["rc"] == 0]
        if args.dry_run:
            continue
        bad = [r for r in recs if r["rc"] != 0]
        if bad:
            print(f"[{label}] {len(bad)} shard(s) FAILED", flush=True)
            for r in bad:
                print("  ", r.get("err", "")[-400:], flush=True)
            continue
        merged = merge(label, files)
        merged["wall_s"] = round(time.time() - t0, 1)
        summary.append(merged)
        print(f"[{label}] rel {merged['reliability']:.4f} "
              f"({merged['hits']}/{merged['n_scen']}) "
              f"Wilson [{merged['wilson95'][0]:.4f}, {merged['wilson95'][1]:.4f}] "
              f"{'EXCLUDES' if merged['wilson_excludes_094'] else 'straddles'} 0.94"
              f"  ({merged['wall_s']}s)", flush=True)

    if args.dry_run:
        return 0

    prev = {}
    if args.report.exists():
        try:
            prev = json.loads(args.report.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    payload = {"seed0": SEED0, "workers": args.workers,
               "wall_s": round(time.time() - t_all, 1),
               "results": {r["job"]: r for r in summary}}
    merged_all = {"seed0": SEED0, "workers": args.workers,
                  "wall_s": payload["wall_s"],
                  "results": {**prev.get("results", {}), **payload["results"]}}
    args.report.write_text(json.dumps(merged_all, indent=1), encoding="utf-8")
    print(f"\nwrote {args.report}  ({payload['wall_s']}s total)", flush=True)

    print(f"\n{'policy':<20}{'n':>6}{'rel':>8}{'wilson95':>22}{'0.94':>10}")
    for r in summary:
        lo, hi = r["wilson95"]
        print(f"{r['job']:<20}{r['n_scen']:>6}{r['reliability']:>8.4f}"
              f"   [{lo:.4f}, {hi:.4f}]{'  resolved' if r['wilson_excludes_094'] else '  unclear':>10}")
    try:
        sys.path.insert(0, str(ROOT / "SCRIPTS"))
        import notify  # noqa: E402

        lines = [f"{r['job']}: {r['reliability']:.2%} ({r['hits']}/{r['n_scen']}) "
                 f"Wilson [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]"
                 for r in summary]
        notify.send("[TESIS] certification at 10x more scenarios\n"
                    + "\n".join(lines), quiet=True)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
