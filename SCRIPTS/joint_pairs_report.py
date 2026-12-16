#!/usr/bin/env python3
"""Why the triple hydraulic shift scores above either sigma pair.

Reads the per-scenario G arrays from the certification shards (paired on the
same seeds) and compares the triple shift ``grad_lo + k0_lo + sigma_hi`` with
each pair for the three 2001 policies certified so far:

  * old nominal  107.11 m3/d, seeds 625152-625663 (certify_joint, n=512)
  * cross-prior  126.56 m3/d, seeds 631808-632831 (certify_joint_cross, n=1024)
  * re-optimised 143.75 m3/d, seeds 634880-635903 (certify_joint_opt2, n=1024;
    only k0_sigma and triple share seeds here)

Usage: python SCRIPTS/joint_pairs_report.py [--root out3d_colab]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

POLICIES = {
    "old_107.11": {
        "root": "certify_joint",
        "jobs": {
            "grad_k0": "joint_grad_k0",
            "grad_sigma": "joint_grad_sigma",
            "k0_sigma": "joint_k0_sigma",
            "triple": "joint_grad_k0_sigma",
        },
    },
    "pinopt_126.56": {
        "root": "certify_joint_cross",
        "jobs": {
            "grad_k0": "pinopt_joint_grad_k0",
            "grad_sigma": "pinopt_joint_grad_sigma",
            "k0_sigma": "pinopt_joint_k0_sigma",
            "triple": "pinopt_joint_grad_k0_sigma",
        },
    },
    "gradsig_143.75": {
        "root": "certify_joint_opt2",
        "jobs": {
            "k0_sigma": "gradsig_pin_on_k0sig",
            "triple": "gradsig_pin_on_triple",
        },
    },
}


def load_job(out_root: Path, run_dir: str, job: str) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate a job's shard G arrays in seed order; return G and seeds."""
    pattern = str(out_root / run_dir / f"part_{job}_s[0-9]*_n*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    gs, seeds = [], []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        n = int(d["n"])
        s0 = int(d["seed0"])
        gs.append(np.asarray(d["G"], dtype=float))
        seeds.extend(range(s0, s0 + n))
    return np.concatenate(gs), np.asarray(seeds, dtype=int)


def paired_stats(g_triple: np.ndarray, g_other: np.ndarray,
                 seeds: np.ndarray) -> dict:
    """Compare triple vs another shift on the same scenarios."""
    assert g_triple.shape == g_other.shape
    fail_t = g_triple > 0.0
    fail_o = g_other > 0.0
    st = set(seeds[fail_t].tolist())
    so = set(seeds[fail_o].tolist())
    return {
        "n": int(g_triple.size),
        "fail_triple": int(fail_t.sum()),
        "fail_other": int(fail_o.sum()),
        "reliability_triple": float(1.0 - fail_t.mean()),
        "reliability_other": float(1.0 - fail_o.mean()),
        "mean_g_triple": float(g_triple.mean()),
        "mean_g_other": float(g_other.mean()),
        "mean_diff": float((g_triple - g_other).mean()),
        "frac_lower": float((g_triple < g_other).mean()),
        "corr": float(np.corrcoef(g_triple, g_other)[0, 1]),
        "shared_fails": len(st & so),
        "triple_only": len(st - so),
        "other_only": len(so - st),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "out3d_colab"))
    args = ap.parse_args(argv)
    out_root = Path(args.root)

    for policy, meta in POLICIES.items():
        print(f"\n== {policy} ({meta['root']})")
        loaded = {}
        for name, job in meta["jobs"].items():
            try:
                g, seeds = load_job(out_root, meta["root"], job)
            except FileNotFoundError as exc:
                print(f"  {name:10s} missing ({exc})")
                continue
            loaded[name] = (g, seeds)
            print(f"  {name:10s} n={g.size:4d} rel={1.0 - (g > 0).mean():.4f} "
                  f"fails={int((g > 0).sum()):3d} meanG={g.mean():+.3f}")
        if "triple" not in loaded:
            continue
        gt, st = loaded["triple"]
        for name, (go, so) in loaded.items():
            if name == "triple":
                continue
            if gt.size != go.size or not np.array_equal(st, so):
                print(f"  triple vs {name:10s}: unpaired (different sizes/seeds)")
                continue
            r = paired_stats(gt, go, st)
            print(f"  triple vs {name:10s}: meanG diff {r['mean_diff']:+.4f}, "
                  f"triple lower in {r['frac_lower']:.3f}, corr {r['corr']:.3f}; "
                  f"fails {r['fail_triple']} vs {r['fail_other']} "
                  f"(shared {r['shared_fails']}, triple-only {r['triple_only']}, "
                  f"other-only {r['other_only']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
