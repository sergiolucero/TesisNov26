"""Draw the two optimisation trajectories that Section 6.9.3 describes.

Left panel:  the compass on the paper grid at M_train = 40, best penalised f
             against simulator evaluations, read out of
             out3d_colab/pyomo_paper_compass.log (per-iteration lines).
Right panel: SLSQP with the exact adjoint on the same grid at M_train = 128,
             started in the cheap basin; empirical CVaR of the compliance
             violation (left axis) and the mean cost (right axis) against
             gradient index, read out of out3d_colab/nlp3d_paper_m128_basin.log.

Both panels are one method at one sample size, from its own log.  They are not a
head-to-head comparison -- the tables carry that -- they show the two shapes the
text argues about: a lattice that cannot move, and an oscillation that cannot
settle until it does.

Run:  python SCRIPTS/make_opt_figure.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "TEX" / "figs" / "opt_paths.png"

COMPASS_LOG = ROOT / "out3d_colab" / "pyomo_paper_compass.log"
COMPASS128_LOG = ROOT / "out3d_colab" / "compass_m128.driver.log"
SLSQP_LOG = ROOT / "out3d_colab" / "nlp3d_paper_m128_basin.log"

IT = re.compile(r"\[opt\] it=(\d+) evals=(\d+) step=([\d.]+) best=([\d.eE+]+)")
GRAD = re.compile(r"grad\s+(\d+)\s+[\d.]+s\s+J\s+([\d.]+)\s+cvar_G\s+([-+][\d.]+)")


def read_compass(path: Path | None = None) -> list[tuple[int, float]]:
    pts: list[tuple[int, float]] = []
    src = path or COMPASS_LOG
    if not src.exists():
        return pts
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        m = IT.search(line)
        if m:
            pts.append((int(m.group(2)), float(m.group(4))))
    return pts


def read_slsqp() -> list[tuple[int, float, float]]:
    pts: list[tuple[int, float, float]] = []
    for line in SLSQP_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = GRAD.search(line)
        if m:
            pts.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return pts


def main() -> int:
    compass = read_compass()
    compass128 = read_compass(COMPASS128_LOG)
    grads = read_slsqp()
    if not compass or not grads:
        raise SystemExit(f"no data: compass={len(compass)} slsqp={len(grads)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))
    ink, accent, soft = "#1b2b40", "#b4352a", "#8899aa"

    # ---- left: the compass cannot leave its lattice -----------------------
    ev = [p[0] for p in compass]
    bf = [p[1] for p in compass]
    ax1.plot(ev, bf, "-o", color=ink, ms=3.2, lw=1.4,
             label=r"$M_\mathrm{train}=40$ (CPU, 10.8 s/eval)")
    if compass128:
        ax1.plot([p[0] for p in compass128], [p[1] for p in compass128],
                 "--s", color=accent, ms=2.6, lw=1.1, alpha=0.9,
                 label=r"$M_\mathrm{train}=128$ (T4, 1.4 s/eval)")
        ax1.legend(fontsize=6.2, loc="upper right", frameon=False)
    plateau_end = max(e for e, f in compass if f == compass[0][1])
    ax1.axvspan(0, plateau_end, color=soft, alpha=0.18, lw=0)
    ax1.annotate(f"one design,\n{plateau_end} evaluations",
                 xy=(plateau_end * 0.62, compass[0][1]), xytext=(6, -30),
                 textcoords="offset points", fontsize=7.0, color=ink, ha="left",
                 arrowprops=dict(arrowstyle="-", color=soft, lw=0.8))
    end_note = f"{bf[-1]:,.0f} after {ev[-1]} evaluations"
    if compass128:
        end_note += "\n" + f"{compass128[-1][1]:,.0f} at $M=128$"
    ax1.annotate(end_note,
                 xy=(ev[-1], bf[-1]), xytext=(6, 539450),
                 textcoords="data",
                 fontsize=7.0, color=ink, ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=soft, lw=0.8,
                                 connectionstyle="angle3,angleA=0,angleB=90"))
    ax1.set_xlabel("simulator evaluations", fontsize=8)
    ax1.set_ylabel("best penalised $f$ found", fontsize=8)
    ax1.set_title("compass at two sample sizes", fontsize=8.5, color=ink)
    ax1.tick_params(labelsize=7)
    ax1.grid(alpha=0.25, lw=0.5)

    # ---- right: the gradient oscillates on the constraint boundary --------
    k = [g[0] for g in grads]
    cvar = [g[2] for g in grads]
    cost = [g[1] for g in grads]
    ax2.axhline(0.0, color=soft, lw=0.9, ls="--")
    ax2.plot(k, cvar, "-s", color=accent, ms=3.2, lw=1.4,
             label="CVaR$_{5\\%}$ of $G$ (mg/L)")
    ax2.set_xlabel("gradient evaluation", fontsize=8)
    ax2.set_ylabel("CVaR of compliance violation", fontsize=8, color=accent)
    ax2.tick_params(axis="y", labelsize=7, colors=accent)
    ax2.tick_params(axis="x", labelsize=7)
    ax2.set_title("SLSQP + adjoint, $M_\\mathrm{train}=128$", fontsize=8.5, color=ink)
    ax3 = ax2.twinx()
    ax3.plot(k, cost, "-o", color=ink, ms=2.4, lw=1.0, alpha=0.75,
             label="mean cost $\\bar J$")
    ax3.set_ylabel("mean cost $\\bar J$ (\\$)", fontsize=8, color=ink)
    ax3.tick_params(axis="y", labelsize=7, colors=ink)
    ax3.yaxis.set_major_formatter(plt.matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax2.grid(alpha=0.25, lw=0.5)
    ax2.set_ylim(-0.008, 0.084)
    ax2.annotate("feasible from here on", xy=(8, 0.0), xytext=(-46, 34),
                 textcoords="offset points", fontsize=7.0, color=accent,
                 arrowprops=dict(arrowstyle="->", color=accent, lw=0.8))
    ax2.annotate("two designs,\nalternating", xy=(1.9, cvar[1]), xytext=(4, -34),
                 textcoords="offset points", fontsize=7.0, color=ink, ha="left")

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220)
    print(f"wrote {OUT}  ({OUT.stat().st_size} bytes)")
    print("compass points:", len(compass), "| gradient points:", len(grads))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
