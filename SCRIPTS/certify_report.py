#!/usr/bin/env python3
"""certify_report.py -- merge the two cards' certification results.

Each card evaluates the same policies on a *disjoint* seed range with its own
dtype (T4 float32, A100 float64).  Merging them gives one ensemble per policy
with twice the scenarios, and a free cross-dtype replication check: if the two
cards disagree by more than sampling noise, the dtype matters.

Usage::

    python SCRIPTS/certify_report.py            # prints and writes the table
    python SCRIPTS/certify_report.py --write    # also writes DOCS/certification.txt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERT = ROOT / "out3d_colab"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load() -> dict:
    out = {}
    for card in ("t4", "a100"):
        p = CERT / f"certify_{card}" / "results.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        out[card] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    data = load()
    if not data:
        print("no results yet")
        return 1

    jobs = []
    for card in data:
        for job in data[card]["results"]:
            if job not in jobs:
                jobs.append(job)
    # headline policies first
    order = ["paperGPU_2well", "paper_4well", "paper_1well_m256",
             "paper_1well_m64", "big_capacity"]
    jobs.sort(key=lambda j: order.index(j) if j in order else 99)

    lines = []
    lines.append("CERTIFICATION AT 10x THE ORIGINAL TEST SET")
    lines.append("=" * 96)
    lines.append("held-out seeds 600000+, disjoint from training (1000+) and test (500000+)")
    lines.append("")
    head = (f"{'policy':<20}{'grid':<14}{'q*':>8}  "
            f"{'card':<6}{'n':>6}{'rel':>8}   {'Wilson 95%':<20}{'gate 0.94':>12}")
    lines.append(head)
    lines.append("-" * 96)

    final = {}
    for job in jobs:
        per_card = []
        tot_k = tot_n = 0
        g_lo = g_hi = None
        for card in ("t4", "a100"):
            r = data.get(card, {}).get("results", {}).get(job)
            if not r:
                continue
            per_card.append((card, r))
            lo, hi = r["wilson95"]
            lines.append(
                f"{job:<20}{'x'.join(map(str, r['grid'])):<14}{r['sum_q']:>8.2f}  "
                f"{card:<6}{r['n_scen']:>6}{r['reliability']:>8.4f}   "
                f"[{lo:.4f}, {hi:.4f}]   "
                f"{'EXCLUDES' if r['wilson_excludes_094'] else 'straddles':>12}")
            tot_k += r["hits"]
            tot_n += r["n_scen"]
        if tot_n:
            lo, hi = wilson(tot_k, tot_n)
            rel = tot_k / tot_n
            final[job] = {"hits": tot_k, "n": tot_n, "rel": rel,
                          "wilson95": [lo, hi],
                          "excludes": bool(lo >= 0.94)}
            lines.append(
                f"{'  combined':<20}{'':<14}{'':>8}  "
                f"{'both':<6}{tot_n:>6}{rel:>8.4f}   "
                f"[{lo:.4f}, {hi:.4f}]   "
                f"{'EXCLUDES' if lo >= 0.94 else 'straddles':>12}")
            # cross-dtype agreement: are the two cards' intervals overlapping?
            if len(per_card) == 2:
                (c1, r1), (c2, r2) = per_card
                lo1, hi1 = r1["wilson95"]
                lo2, hi2 = r2["wilson95"]
                overlap = not (hi1 < lo2 or hi2 < lo1)
                lines.append(
                    f"{'':<20}{'':<14}{'':>8}  dtypes agree within noise: "
                    f"{'yes' if overlap else 'NO'}  "
                    f"({r1['reliability']:.4f} vs {r2['reliability']:.4f}, "
                    f"dJ {abs(r1['mean_J'] - r2['mean_J']) / max(r1['mean_J'], 1):.1e})")
        lines.append("")

    txt = chr(10).join(lines)
    txt += (chr(10) + "reliability >= 0.94 on held-out scenarios; EXCLUDES means the lower"
            + chr(10) + "Wilson bound clears the gate, i.e. the policy is certified at this"
            + chr(10) + "sample size rather than merely not yet refuted." + chr(10))
    print(txt)
    if args.write:
        out = ROOT / "DOCS" / "certification.txt"
        out.write_text(txt, encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
