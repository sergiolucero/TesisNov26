#!/usr/bin/env python3
"""certify_ladder_report.py -- merge the 2001 capacity-ladder certificates.

The ladder re-scores five *uniform* pumping designs on the certified 2001
problem (``DOCS/2001_capacity.md``), each card on its own disjoint seed range,
so the two cards give one ensemble per rung plus a cross-dtype replication
check.  It also pulls in the optimizer's concentrated 76.17 m3/d policy from
the earlier certificate so the curve starts at the failed point.

Usage::

    python SCRIPTS/certify_ladder_report.py            # print the table
    python SCRIPTS/certify_ladder_report.py --write    # + DOCS/certification_2001_capacity.txt
    python SCRIPTS/certify_ladder_report.py --figure   # + FIGURES/fig_capacity_ladder.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERT = ROOT / "out3d_colab"

# total pumping of each rung, in the order they were launched (low -> high)
RUNGS = [
    ("c2001_uniform_90", 90.0),
    ("c2001_uniform_1125", 112.5),
    ("c2001_uniform_135", 135.0),
    ("c2001_uniform_180", 180.0),
    ("c2001_capacity_200", 200.0),
]
# the optimizer's policy, certified earlier on seeds 602048+ / 603072+
ANCHOR = ("paperGPU_2001", 76.171875)


# the exact z used by certify_policy.py / certify_gpu.py, so every interval in
# the thesis is the same interval
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Pooled two-proportion z-test; returns (z, two-sided p)."""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    pv = math.erfc(abs(z) / math.sqrt(2.0))
    return z, pv


def _load(dirs: dict[str, Path]) -> dict:
    out = {}
    for card, d in dirs.items():
        p = d / "results.json"
        if p.exists():
            out[card] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _job(folder: str, name: str, results: dict) -> dict | None:
    """Pool one job over whichever cards produced it, keeping per-card detail."""
    per_card = {}
    for card in ("t4", "a100"):
        r = results.get(card, {}).get("results", {}).get(name)
        if r:
            per_card[card] = r
    if not per_card:
        return None
    k = sum(r["hits"] for r in per_card.values())
    n = sum(r["n_scen"] for r in per_card.values())
    # scenario-count-weighted means: each card solved its own draw
    mj = sum(r["mean_J"] * r["n_scen"] for r in per_card.values()) / n
    mt = sum(r["mean_tau"] * r["n_scen"] for r in per_card.values()) / n
    lo, hi = wilson(k, n)
    return {"name": name, "cards": per_card, "hits": k, "n": n,
            "rel": k / n, "wilson95": [lo, hi],
            "excludes": bool(lo >= 0.94),
            "rejected": bool(hi < 0.94),
            "mean_J": mj, "mean_tau": mt}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()

    ladder = _load({"t4": CERT / "certify_2001_ladder_t4",
                    "a100": CERT / "certify_2001_ladder_a100"})
    if not ladder:
        print("no ladder results yet")
        return 1

    rows = []
    anchor = _job("certify_2001", ANCHOR[0], _load(
        {"t4": CERT / "certify_2001_t4", "a100": CERT / "certify_2001_a100"}))
    if anchor:
        rows.append((ANCHOR[1], anchor, "optimizer, 4 active wells"))
    for name, total in RUNGS:
        r = _job("certify_2001_ladder", name, ladder)
        if r:
            rows.append((total, r, "uniform on 9 wells"))
    rows.sort(key=lambda x: x[0])

    lines = []
    lines.append("THE 2001 PROBLEM: HOW MUCH PUMPING DOES IT TAKE TO CERTIFY?")
    lines.append("=" * 100)
    lines.append("five-year spin-up, 4x3 compliance lattice over x=45-100 m; uniform rungs")
    lines.append("cloned from the certified 2001 spec (64x32x16, n_kl=3936).  Bands are")
    lines.append("fresh held-out seeds, disjoint from training/test and from every earlier")
    lines.append("certificate: 604096+ (T4 float32) and 605120+ (A100 float64).")
    lines.append("")
    lines.append(f"{'sum q*':>9}{'design':<26}{'n':>6}{'rel':>9}   "
                 f"{'Wilson 95%':<20}{'0.94 gate':>12}{'mean J':>11}")
    lines.append("-" * 100)
    for total, r, kind in rows:
        lo, hi = r["wilson95"]
        verdict = "EXCLUDES" if r["excludes"] else ("REJECTED" if r["rejected"] else "straddles")
        lines.append(f"{total:>9.2f}{kind:<26}{r['n']:>6}{r['rel']:>9.4f}   "
                     f"[{lo:.4f}, {hi:.4f}]  "
                     f"{verdict:>12}{r['mean_J']:>11.0f}")

    lines.append("")
    lines.append("CROSS-DTYPE REPLICATION  (each card on its own disjoint draw)")
    lines.append("-" * 100)
    for total, r, kind in rows:
        if len(r["cards"]) < 2:
            continue
        (c1, s1), (c2, s2) = sorted(r["cards"].items())
        lo1, hi1 = s1["wilson95"]
        lo2, hi2 = s2["wilson95"]
        overlap = not (hi1 < lo2 or hi2 < lo1)
        lines.append(f"{total:>9.2f}  {c1} {s1['reliability']:.4f} "
                     f"[{lo1:.4f}, {hi1:.4f}]   {c2} {s2['reliability']:.4f} "
                     f"[{lo2:.4f}, {hi2:.4f}]   "
                     f"agree: {'yes' if overlap else 'NO'}  "
                     f"dJ {abs(s1['mean_J'] - s2['mean_J']) / max(s1['mean_J'], 1.0):.1e}")

    # monotonicity: adjacent rungs are statistically distinguishable?
    lines.append("")
    lines.append("ADJACENT RUNGS, POOLED TWO-PROPORTION TEST")
    lines.append("-" * 100)
    for (t1, r1, _), (t2, r2, _) in zip(rows, rows[1:]):
        z, pv = two_proportion_z(r1["hits"], r1["n"], r2["hits"], r2["n"])
        lines.append(f"{t1:>9.2f} -> {t2:>9.2f}   z = {z:+.2f}   p = {pv:.3g}"
                     f"   {'DISTINGUISHABLE' if pv < 0.01 else 'not resolvable at 1%'}")

    safe = [t for t, r, _ in rows if r["excludes"]]
    lines.append("")
    if safe:
        lines.append(f"CHEAPEST CERTIFIABLY COMPLIANT DESIGN ON THIS LADDER: {min(safe):.2f} m3/d")
        below = [t for t in safe if t <= min(safe)]
    else:
        lines.append("NO RUNGS CERTIFIABLY COMPLIANT: every Wilson bound straddles or lies")
        lines.append("below 0.94, so the ladder does not establish a compliant capacity.")
    rejected = [t for t, r, _ in rows if r["rejected"]]
    if rejected:
        lines.append(f"CERTIFIABLY NON-COMPLIANT (upper bound below 0.94): "
                     f"{min(rejected):.2f} m3/d and below")

    txt = "\n".join(lines) + "\n"
    print(txt)
    if args.write:
        out = ROOT / "DOCS" / "certification_2001_capacity.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(txt, encoding="utf-8")
        print("wrote", out)

    if args.figure:
        _figure(rows, ROOT / "FIGURES" / "fig_capacity_ladder.png")
    return 0


def _figure(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    q = [r[0] for r in rows]
    rel = [r[1]["rel"] for r in rows]
    lo = [r[1]["rel"] - r[1]["wilson95"][0] for r in rows]
    hi = [r[1]["wilson95"][1] - r[1]["rel"] for r in rows]
    styles = ["o" if r[2].startswith("optimizer") else "s" for r in rows]

    for x, y, ylo, yhi, m in zip(q, rel, lo, hi, styles):
        ax.errorbar(x, y, yerr=[[ylo], [yhi]], fmt=m, ms=7, capsize=3,
                    color="#1f4e79" if m == "o" else "#a63a2a",
                    zorder=3)
    ax.axhline(0.94, color="k", ls="--", lw=1.2)
    ax.text(min(q), 0.9415, "0.94 gate", fontsize=8, va="bottom")
    ax.set_xlabel(r"total extraction $q^\star$  [m$^3$/d]")
    ax.set_ylabel("reliability on held-out scenarios")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(min(q) - 8, max(q) + 8)
    ax.grid(alpha=0.25)
    ax.plot([], [], "o", color="#1f4e79", label="optimizer (4 wells)")
    ax.plot([], [], "s", color="#a63a2a", label="uniform (9 wells)")
    ax.legend(fontsize=8, loc="lower right")

    ax2 = ax.twinx()
    ax2.plot(q, [r[1]["mean_J"] / 1e3 for r in rows], ":", color="0.45", lw=1.2,
             marker="", zorder=2)
    ax2.set_ylabel(r"mean cost $J$  [$10^3$]", color="0.35")
    ax2.tick_params(axis="y", colors="0.35")
    ax.set_title("2001 problem: reliability vs capacity (Wilson 95%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


if __name__ == "__main__":
    raise SystemExit(main())
