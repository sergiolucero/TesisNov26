#!/usr/bin/env python3
"""Two small summary-deck figures, from the numbers in DOCS/ (no simulation).

  shift_bars.png     reliability of the certified 107.11 m3/d policy under the
                     ten one-knob prior shifts (DOCS/2001_robustness.md)
  mtrain_ladder.png  the 2001 problem's archive-size ladder, with Wilson 95%
                     intervals (DOCS/certification.txt)

Numbers are transcribed from those documents and repeated in the labels, so a
caption can be checked against the source without reading this file.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

GATE = 0.94
FLOOR = 0.90


def shift_bars():
    # name, reliability, n (the three refilled are quoted at n=2048)
    rows = [
        ("gradient +50%", 1.0000, 512),
        ("heterogeneity $-$30%", 0.9961, 512),
        ("source strength $-$30%", 0.9883, 512),
        ("correlation length $-$40%", 0.9863, 512),
        ("correlation length $+$50%", 0.9727, 512),
        ("leak duration $+$25%", 0.9629, 512),
        ("source strength $+$30%", 0.9531, 512),
        ("heterogeneity $+$30%", 0.9448, 2048),
        ("conductivity $-$30%", 0.9307, 2048),
        ("gradient $-$50%", 0.9287, 2048),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    colors = ["#2e7d32" if v >= GATE else ("#b8860b" if v >= FLOOR else "#b71c1c")
              for v in vals]
    bars = ax.barh(y, vals, color=colors, edgecolor="#333", height=0.68)
    for i, (name, v, n) in enumerate(rows):
        if n == 2048:
            bars[i].set_hatch("//")
            bars[i].set_edgecolor("#111")
        ax.text(v + 0.002, i, "%.4f%s" % (v, "" if n == 512 else "  (n=2048)"),
                va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(min(vals) - 0.035, 1.13)
    ax.axvline(GATE, color="#1f3864", ls="--", lw=1.2, label="0.94 compliance gate")
    ax.axvline(FLOOR, color="#555", ls=":", lw=1.2, label="0.90 robustness floor")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.95)
    ax.set_xlabel("reliability under the shifted prior (one knob moved)", fontsize=9)
    ax.set_title("Reliability of the certified 107.11 m$^3$/d policy, one knob moved\n"
                 "(hatched: refilled at n=2048, seeds 616960-619007)",
                 fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p = OUT / "shift_bars.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


def mtrain_ladder():
    pts = [
        (64, 0.8975, 0.8836, 0.9099, 76.17),
        (128, 0.8911, 0.8769, 0.9039, 85.94),
        (256, 0.9844, 0.9780, 0.9889, 107.11),
    ]
    fig, ax = plt.subplots(figsize=(5.7, 3.6))
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts])
    lo = y - np.array([p[2] for p in pts])
    hi = np.array([p[3] for p in pts]) - y
    ax.errorbar(x, y, yerr=[lo, hi], fmt="o", color="#1f3864", capsize=4,
                markersize=7, lw=1.4)
    ax.axhline(GATE, color="#888", ls="--", lw=1.1)
    ax.text(60, GATE + 0.004, "0.94 gate", fontsize=8, color="#555")
    for m, rel, _, _, q in pts:
        ha, off = ("left", (10, 6)) if rel < 0.95 else ("center", (0, -22))
        ax.annotate("%.2f m$^3$/d" % q, xy=(m, rel), xytext=off,
                    textcoords="offset points", ha=ha, fontsize=8, color="#333")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["64", "128", "256"])
    ax.set_xlim(52, 320)
    ax.set_ylim(0.87, 1.005)
    ax.set_xlabel("training archive $M_{\\mathrm{train}}$ (scenarios)", fontsize=9)
    ax.set_ylabel("certified reliability (n=2048, Wilson 95%)", fontsize=9)
    ax.set_title("2001 problem: the archive-size curve is not monotone", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = OUT / "mtrain_ladder.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    shift_bars()
    mtrain_ladder()
