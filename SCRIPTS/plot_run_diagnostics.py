#!/usr/bin/env python3
"""plot_run_diagnostics.py -- the two pictures a completed 3D run has to produce.

Why this module exists
----------------------
A run leaves three things on disk: the policy (``q*``), the certificate numbers,
and the field snapshots the movie step captured.  The first two are read by the
certifier and end up in ``DOCS/certification.txt``; the third is normally thrown
away after a turntable render.  But the two questions a reader of the thesis
actually asks are

    * what did the policy *do* to the plume?  and
    * how did the search get to it, and why did it stop there?

and neither is answered by a number.  This module answers both from artifacts
alone.  It never calls the solver, so it is safe on the laptop while a
certification job owns the Colab GPU:

    plume    ``movies/fields.npz``   untreated and under q*, every captured frame
    search   the detached driver log per-iteration best objective, sum q, count
    units    ``metrics.json``        the four terms of eq:cost at q*, + penalty

What it writes (all relative to ``--out``, default the run directory)
--------------------------------------------------------------------
``figures/obj_evolution.png``  best penalised objective per iteration (log) and
                               the design that produced it (sum q, active wells)
``figures/obj_terms.png``      the eq:cost waterfall at q*, then the hinge
                               penalty -- what the last 1.4% of f* buys
``figures/plume_slices.png``   untreated vs q* on two planes at four times
``figures/plume_trace.png``    compliance-box and domain mean concentration
``movies/plume_slices.gif``    the same planes animated (mp4 when ffmpeg exists)
``diagnostics.json``           every number drawn, so a caption can quote it

Colour discipline
-----------------
Concentrations here span five decades: 12267 mg/L in the source cell of the
untreated plume at the first frame, 0.067 mg/L under q* at t = 3650 d.  A linear
scale shows the early frames and nothing else; a per-frame scale makes a
decaying plume look stationary.  So there is one logarithmic scale per artifact,
with its saturation limit printed on the colourbar, and the untreated and pumped
panels always share it -- the only way the pair can be compared by eye.

Usage
-----
    python SCRIPTS/plot_run_diagnostics.py --run out3d_colab/run_2001_m256_b1 \\
        --driver-log out3d_colab/m256b1.driver.log
    python SCRIPTS/plot_run_diagnostics.py --run out3d_colab/run_x --no-movie
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.colors import LogNorm                        # noqa: E402
from matplotlib.patches import Rectangle                     # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Saturation window for every concentration panel.  Below VMIN is background;
# above VMAX the source cell saturates on purpose so the dispersed plume -- the
# thing the policy is judged on -- keeps its contrast.
VMIN, VMAX = 0.02, 300.0
CTICKS = [0.1, 1.0, 10.0, 100.0]
GATE = 1.0                     # compliance concentration, mg/L
FIG_KW = dict(dpi=110, bbox_inches="tight")


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def load_run(run_dir: Path) -> dict:
    """Read the three JSON artifacts a run writes."""
    if not (run_dir / "metrics.json").exists():
        raise SystemExit(f"[diag] no metrics.json in {run_dir}")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    cfg = dict(metrics.get("config") or {})
    rc = run_dir / "run_config.json"
    if rc.exists():
        cfg = {**json.loads(rc.read_text(encoding="utf-8")), **cfg}
    pol = run_dir / "policy.json"
    policy = (json.loads(pol.read_text(encoding="utf-8")) if pol.exists()
              else {"q": metrics["opt"]["q_star"]})
    return {"dir": run_dir, "metrics": metrics, "config": cfg, "policy": policy}


def parse_driver_log(path: Path) -> dict:
    """Pull the ``[opt] it=.. evals=.. best=..`` lines out of a detached run.

    The detached driver prefixes each streamed line with ``| `` and, because it
    strips the log tag's opening bracket inconsistently, some lines arrive as
    ``| 3d] 03:05:13   [opt] it=1 ...``.  Matching on the key=value pairs rather
    than on a line prefix keeps that from mattering.
    """
    rows, final, calib = [], {}, {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.replace("|", " ")
        if "it=" in line and "best=" in line:
            f = dict(kv.split("=", 1) for kv in line.split() if "=" in kv)
            try:
                rows.append({"it": int(f["it"]), "evals": int(f["evals"]),
                             "step": float(f["step"]), "best": float(f["best"]),
                             "sum_q": float(f["sum_q"]), "active": int(f["active"])})
            except (KeyError, ValueError):
                continue
        elif "calibration:" in line and "per full-archive" in line:
            for tok in line.split():
                if tok.endswith("s") and tok[:-1].replace(".", "").isdigit():
                    calib["per_eval_s"] = float(tok[:-1])
                    break
        elif "nit=" in line and "->" in line:
            for kv in line.split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    if k in ("f", "nit", "evals"):
                        try:
                            final[k] = float(v)
                        except ValueError:
                            pass
    return {"rows": rows, "final": final, "calib": calib}


def cost_terms(metrics: dict) -> dict:
    """The eq:cost split at q*, plus the hinge penalty the search actually used.

    ``f* = J_train + rho_g * max(CVaR_G, 0)^2`` is checked, not assumed: if a
    future run changes the penalty, this must fail loudly rather than draw a
    waterfall that does not add up.
    """
    opt = metrics["opt"]
    tr = opt["train"]
    cfg = metrics.get("config") or {}
    rho = float(cfg.get("rho_g", 1.0e6))
    cvar = float(tr.get("cvar_G", 0.0))
    parts = {k: float(tr[k]) for k in ("J_pump", "J_treat", "J_res", "J_time")}
    j_train = float(tr["mean_J"])
    pen = rho * max(cvar, 0.0) ** 2
    f_star = float(opt["f_star"])
    if abs(sum(parts.values()) - j_train) > 1e-6 * max(j_train, 1.0):
        raise SystemExit(f"[diag] cost terms {sum(parts.values()):.4f} != "
                         f"J_train {j_train:.4f}")
    if abs(j_train + pen - f_star) > 5e-3 * max(f_star, 1.0):
        raise SystemExit(f"[diag] J_train + penalty = {j_train + pen:.4f} != "
                         f"f* {f_star:.4f}: the penalty is not "
                         "rho*max(CVaR_G,0)^2")
    te = opt.get("test", {})
    np_test = opt.get("no_pump_test") or {}
    return {"parts": parts,
            "no_pump": {"mean_J": np_test.get("mean_J"),
                        "reliability": np_test.get("reliability"),
                        "cvar_G": np_test.get("cvar_G")}, "j_train": j_train, "penalty": pen, "f_star": f_star,
            "rho": rho, "cvar": cvar,
            "q_star": list(opt.get("q_star") or []),
            "reliability_train": float(tr.get("reliability", float("nan"))),
            "M_train": int(tr.get("M", 0)),
            "mean_J_test": float(te.get("mean_J", float("nan"))),
            "reliability_test": float(te.get("reliability", float("nan"))),
            "M_test": int(te.get("M", 0))}


def load_fields(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = {}
    if "meta" in z.files:
        try:
            meta = json.loads(str(z["meta"]))
        except Exception:                                    # pragma: no cover
            meta = {}
    return {"C_none": z["C_none"].astype(np.float32),
            "C_opt": z["C_opt"].astype(np.float32),
            "times": z["times"].astype(float), "meta": meta}


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def grid_of(cfg: dict, fields: dict) -> dict:
    """Grid spacing and the two plane indices we draw, from the config."""
    T, nz, ny, nx = fields["C_opt"].shape
    nx = int(cfg.get("nx", nx)); ny = int(cfg.get("ny", ny))
    nz = int(cfg.get("nz", nz))
    lx = float(cfg.get("lx", nx)); ly = float(cfg.get("ly", ny))
    lz = float(cfg.get("lz", nz))
    comp = cfg.get("compliance_xyz") or []
    z_target = float(comp[0][2]) if comp else 10.0
    # Nearest cell centre, ties going to the lower cell (the one whose top face
    # is the target plane) -- deterministic, and the choice among neighbours
    # cannot matter at dz << plume thickness.
    iz = int(np.argmin(np.abs((np.arange(nz) + 0.5) * (lz / nz) - z_target)))
    wells = fields["meta"].get("wells") or []
    y_target = float(np.median([w[1] for w in wells])) if wells else 0.5 * ly
    iy = int(np.argmin(np.abs((np.arange(ny) + 0.5) * (ly / ny) - y_target)))
    return {"nx": nx, "ny": ny, "nz": nz, "lx": lx, "ly": ly, "lz": lz,
            "dx": lx / nx, "dy": ly / ny, "dz": lz / nz, "iz": iz, "iy": iy,
            "z": float((iz + 0.5) * lz / nz), "y": float((iy + 0.5) * ly / ny)}


def _crossing(times: np.ndarray, series: np.ndarray) -> Optional[float]:
    """First time the series is at or below the gate *after* its peak."""
    ip = int(np.argmax(series))
    under = np.where((series <= GATE) & (np.arange(len(series)) > ip))[0]
    return float(times[under[0]]) if under.size else None


def compliance_box(cfg: dict) -> Optional[tuple]:
    comp = cfg.get("compliance_xyz") or []
    if not comp:
        return None
    xs = [p[0] for p in comp]; ys = [p[1] for p in comp]
    return (min(xs), min(ys), max(xs), max(ys))


def box_mean(C: np.ndarray, g: dict, box) -> np.ndarray:
    """Mean concentration inside the compliance box, for every frame.

    Taken on the compliance plane (``g["iz"]``), because that is where the
    constraint is evaluated: the 12 compliance points are a lattice in x-y at a
    single z, so averaging the whole box in depth would dilute the very quantity
    the chance constraint sees by the thickness of the aquifer.
    """
    x0, y0, x1, y1 = box
    xm = (np.arange(g["nx"]) + 0.5) * g["dx"]
    ym = (np.arange(g["ny"]) + 0.5) * g["dy"]
    mj = (xm >= x0) & (xm <= x1); mi = (ym >= y0) & (ym <= y1)
    sub = C[:, g["iz"]][:, mi][..., mj]
    return sub.mean(axis=(1, 2))


# --------------------------------------------------------------------------
# figures: the search
# --------------------------------------------------------------------------
def plot_objective(trace: dict, terms: dict, out: Path) -> Optional[str]:
    rows = trace["rows"]
    if not rows:
        return None
    ev = np.array([r["evals"] for r in rows], float)
    best = np.array([r["best"] for r in rows], float)
    sumq = np.array([r["sum_q"] for r in rows], float)
    act = np.array([r["active"] for r in rows], float)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    ax.plot(ev, best, "-o", ms=4, lw=1.4, color="#1f4e79")
    ax.set_yscale("log")
    ax.set_ylim(bottom=best.min() * 0.45)
    ax.set_xlabel("evaluations")
    ax.set_ylabel(r"best penalised objective  $f$")
    ax.set_title("two decades of $f$ in %d evaluations" % int(ev[-1]), fontsize=10)
    ax.grid(alpha=0.3, which="both", lw=0.5)
    half = [r for r in rows if abs(r["step"] - rows[0]["step"]) > 1e-9]
    if half:
        ax.axvline(half[0]["evals"], color="0.5", ls=":", lw=1.2)
        ax.annotate("step %g m$^3$/d halves" % half[0]["step"],
                    xy=(half[0]["evals"], best.max()), xytext=(-7, -4),
                    textcoords="offset points", ha="right", va="top",
                    fontsize=7.5, color="0.35")
    npref = terms.get("no_pump") or {}
    if npref.get("mean_J"):
        ax.text(0.03, 0.06,
                "no pumping: $J=%.0fk$ but compliant %.1f%% of the time"
                % (npref["mean_J"] / 1e3, 100.0 * float(npref.get("reliability") or 0.0)),
                transform=ax.transAxes, fontsize=7.5, color="0.35", va="bottom")
    ax.annotate(r"$f^\ast=%.3g$" % terms["f_star"], xy=(ev[-1], best[-1]),
                xytext=(-6, 12), textcoords="offset points", ha="right",
                fontsize=8.5)

    ax2.step(ev, sumq, where="post", color="#a33", lw=1.7,
             label=r"$\sum_i q_i$ of the best point")
    ax2.set_xlabel("evaluations")
    ax2.set_ylabel(r"$\sum_i q_i$  [m$^3$/d]", color="#a33")
    ax2.tick_params(axis="y", labelcolor="#a33")
    ax2.set_ylim(0, max(sumq.max() * 1.22, 1.0))
    ax2.grid(alpha=0.3, lw=0.5)
    axb = ax2.twinx()
    axb.step(ev, act, where="post", color="#2b6", lw=1.0, ls="--")
    axb.set_ylabel("active wells", color="#2b6")
    axb.tick_params(axis="y", labelcolor="#2b6")
    axb.set_ylim(0, 10)
    ax2.set_title("wells open, then the search stops itself", fontsize=10)
    drop = np.where(np.diff(sumq) < -1e-9)[0]
    if drop.size:
        i = drop[-1]
        ax2.text(0.50, 0.07,
                 "last accepted move: $-$%g m$^3$/d, at %.0f of %.0f"
                 % (sumq[i] - sumq[i + 1], sumq[i + 1], sumq.max()),
                 transform=ax2.transAxes, fontsize=7.5, color="#a33", ha="center")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, **FIG_KW); plt.close(fig)
    return str(out)


def plot_terms(terms: dict, out: Path) -> str:
    """Waterfall of eq:cost at q*, then the hinge penalty the search paid."""
    p = terms["parts"]
    names = [r"$J_{\mathrm{pump}}$", r"$J_{\mathrm{treat}}$", r"$J_{\mathrm{res}}$",
             r"$J_{\mathrm{time}}$"]
    vals = [p["J_pump"], p["J_treat"], p["J_res"], p["J_time"]]
    colors = ["#1f4e79", "#2e75b6", "#9dc3e6", "#d6e2f0"]
    fig, ax = plt.subplots(figsize=(6.9, 4.1))
    cum = 0.0
    for i, (v, c) in enumerate(zip(vals, colors)):
        ax.bar(i, v, bottom=cum, width=0.62, color=c, edgecolor="white", lw=0.8)
        if v > 0.03 * terms["j_train"]:
            ax.text(i, cum + 0.5 * v, "%.0fk" % (v / 1e3), ha="center", va="center",
                    fontsize=8.5, color="white" if i < 2 else "#1f2b3a")
        cum += v
    ax.bar(4, terms["j_train"], width=0.62, color="#1f4e79", edgecolor="white")
    ax.text(4, 0.5 * terms["j_train"], "%.0fk" % (terms["j_train"] / 1e3),
            ha="center", va="center", fontsize=8.5, color="white")
    ax.bar(5, terms["penalty"], bottom=terms["j_train"], width=0.62,
           color="#c0504d", edgecolor="white")
    ax.bar(6, terms["f_star"], width=0.62, color="#7f2f2c", edgecolor="white")
    ax.text(6, 0.5 * terms["f_star"], "%.0fk" % (terms["f_star"] / 1e3),
            ha="center", va="center", fontsize=8.5, color="white", rotation=90)
    ax.set_xticks(range(7))
    ax.set_xticklabels(names + [r"$J_{\mathrm{train}}$", "hinge\npenalty",
                                r"$f^\ast$"], fontsize=8.5)
    ax.set_ylabel(r"cost units  ($c_e=c_w=c_m=c_\tau=1$)")
    ax.set_title(r"where $f$ at $\mathbf{q}^\ast$ goes", fontsize=10)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.set_ylim(0, terms["f_star"] * 1.14)
    txt = (r"$f^\ast = J_{\mathrm{train}} + \rho_g\,"
           r"\max(\mathrm{CVaR}_G,0)^2$" "\n"
           + r"$\mathrm{CVaR}_G=+%.3f$ mg/L,  $\rho_g=%.0e$" % (terms["cvar"], terms["rho"])
           + "\n"
           + r"penalty $=%.1fk = %.1f$\%% of $f^\ast$"
           % (terms["penalty"] / 1e3, 100 * terms["penalty"] / terms["f_star"]))
    ax.text(2.5, 0.30 * terms["f_star"],
            "res %.1fk + time %.1fk\n(invisible at this scale)"
            % (p["J_res"] / 1e3, p["J_time"] / 1e3),
            ha="center", va="center", fontsize=7.5, color="#3a3f4b")
    ax.text(5.56, terms["j_train"] + 0.55 * terms["penalty"] + 0.012 * terms["f_star"],
            "%.1fk" % (terms["penalty"] / 1e3), fontsize=7.5, color="#c0504d",
            ha="right", va="bottom")
    ax.text(0.015, 0.985, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.4", fc="#fdf6e3", ec="0.7"))
    ax.text(0.5, -0.17,
            "train $M=%d$, rel. %.4f   |   test $M=%d$, rel. %.4f"
            % (terms["M_train"], terms["reliability_train"],
               terms["M_test"], terms["reliability_test"]),
            transform=ax.transAxes, ha="center", fontsize=8, color="0.3")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, **FIG_KW); plt.close(fig)
    return str(out)


# --------------------------------------------------------------------------
# figures and movie: the plume
# --------------------------------------------------------------------------
def _cmap_norm():
    return matplotlib.colormaps["inferno"], LogNorm(vmin=VMIN, vmax=VMAX)


def _qstar(fields: dict, policy: dict) -> np.ndarray:
    """Per-well rates, from the field metadata if it carries them."""
    meta = fields.get("meta") or {}
    q = np.asarray(meta.get("wells_q") or [], float)
    n = len(meta.get("wells") or [])
    if q.size != n:
        q = np.asarray(policy.get("q") or [], float)
    return q if q.size == n else np.zeros(n)


def _decorate_xy(ax, box, wells, q, g):
    if box:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                               fill=False, ec="#00d1a0", lw=1.0, ls="--", alpha=0.9))
    for w, qi in zip(wells, q):
        ax.plot(w[0], w[1], marker="o",
                ms=3.2 + 2.8 * math.sqrt(max(float(qi), 0.0) / 50.0),
                mfc=("#00d1a0" if qi > 0 else "none"), mec="#00d1a0", mew=0.9)
    ax.set_xlabel("x [m]", fontsize=7.5); ax.set_ylabel("y [m]", fontsize=7.5)
    ax.tick_params(labelsize=7)


def _decorate_xz(ax, box, wells, q):
    for w, qi in zip(wells, q):
        z0, z1 = float(w[-2]), float(w[-1])
        ax.plot([w[0], w[0]], [min(z0, z1), max(z0, z1)], color="#00d1a0",
                lw=1.0 + 3.0 * max(float(qi), 0.0) / 50.0, solid_capstyle="butt")
    if box:
        ax.axvspan(box[0], box[2], color="#00d1a0", alpha=0.10, lw=0)
    ax.set_xlabel("x [m]", fontsize=7.5); ax.set_ylabel("z [m]", fontsize=7.5)
    ax.tick_params(labelsize=7)


def plot_slices(fields: dict, g: dict, cfg: dict, policy: dict, out: Path,
                picks: Sequence[int] = (0, 7, 13, 23)) -> str:
    """Untreated vs q*, on the compliance plane and on a section through a well."""
    cmap, norm = _cmap_norm()
    box = compliance_box(cfg)
    wells = (fields.get("meta") or {}).get("wells") or []
    q = _qstar(fields, policy)
    picks = [p for p in picks if 0 <= p < len(fields["times"])]
    fig = plt.figure(figsize=(2.3 * len(picks) + 2.0, 6.6))
    gs = fig.add_gridspec(4, len(picks), height_ratios=[1.0, 0.42, 1.0, 0.42],
                          hspace=0.14, wspace=0.16, left=0.10, right=0.865,
                          top=0.88, bottom=0.07)
    lead = {0: "untreated", 1: "untreated", 2: r"$\mathbf{q}^\ast$", 3: r"$\mathbf{q}^\ast$"}
    what = {0: "x-y plane, z=%.1f m", 1: "x-z section, y=%.0f m",
            2: "x-y plane, z=%.1f m", 3: "x-z section, y=%.0f m"}
    im = None
    for c, f in enumerate(picks):
        t = fields["times"][f]
        for r in range(4):
            key = "C_none" if r < 2 else "C_opt"
            A = fields[key][f]
            ax = fig.add_subplot(gs[r, c])
            if r % 2 == 0:
                im = ax.imshow(A[g["iz"]], origin="lower", cmap=cmap, norm=norm,
                               extent=(0, g["lx"], 0, g["ly"]), aspect="auto",
                               interpolation="nearest")
                _decorate_xy(ax, box, wells, q, g)
                ax.tick_params(labelbottom=False)
                if c == 0:
                    ax.set_ylabel("%s\n%s\ny [m]"
                                  % (lead[r], what[r] % g["z"]), fontsize=7.5)
                else:
                    ax.set_ylabel("y [m]", fontsize=7)
            else:
                im = ax.imshow(A[:, g["iy"], :].T, origin="lower", cmap=cmap,
                               norm=norm, extent=(0, g["lx"], 0, g["lz"]),
                               aspect="auto", interpolation="nearest")
                _decorate_xz(ax, box, wells, q)
                ax.tick_params(labelbottom=False)
                if c == 0:
                    ax.set_ylabel("%s\n%s\nz [m]"
                                  % (lead[r], what[r] % g["y"]), fontsize=7.5)
                else:
                    ax.set_ylabel("z [m]", fontsize=7)
            if r == 3:
                ax.tick_params(labelbottom=True)
            else:
                ax.set_xlabel("")
            if r == 0:
                ax.set_title("t = %.0f d" % t, fontsize=8.5, pad=4)
    fig.suptitle("the plume the policy inherits and the plume it leaves",
                 fontsize=10.5)
    cax = fig.add_axes([0.895, 0.30, 0.013, 0.52])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      ticks=CTICKS)
    cb.set_label("$C$ [mg/L]", fontsize=8, labelpad=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, **FIG_KW); plt.close(fig)
    return str(out)


def plot_trace(fields: dict, g: dict, cfg: dict, out: Path) -> Optional[str]:
    """The quantity the chance constraint sees: mean C in the compliance box."""
    box = compliance_box(cfg)
    if not box:
        return None
    t = fields["times"]
    mn, mo = box_mean(fields["C_none"], g, box), box_mean(fields["C_opt"], g, box)
    dn = fields["C_none"].mean(axis=(1, 2, 3))
    do = fields["C_opt"].mean(axis=(1, 2, 3))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.7))
    for a, n, o, lbl in ((ax, mn, mo, "mean $C$ in compliance box [mg/L]"),
                         (ax2, dn, do, "domain mean $C$ [mg/L]")):
        a.semilogy(t, np.maximum(n, 1e-9), "-o", ms=3, lw=1.5, color="#a33",
                   label="untreated")
        a.semilogy(t, np.maximum(o, 1e-9), "-o", ms=3, lw=1.5, color="#1f4e79",
                   label=r"under $\mathbf{q}^\ast$")
        a.set_xlabel("time [d]"); a.set_ylabel(lbl)
        a.grid(alpha=0.3, lw=0.5, which="both"); a.legend(fontsize=8, frameon=False)
    ax.axhline(GATE, color="0.3", ls="--", lw=1.0)
    ax.text(t[-1], GATE * 1.2, "gate %g mg/L" % GATE, ha="right", fontsize=7.5,
            color="0.3")
    ax.set_title("the quantity the chance constraint sees", fontsize=10)
    r = dn[-1] / max(do[-1], 1e-12)
    ax2.set_title("final frame: %.0f$\\times$ less mass" % r, fontsize=10)
    ip = int(np.argmax(mo))
    ax.text(0.03, 0.94, "peak %.1f vs %.1f mg/L" % (mn.max(), mo.max()),
            transform=ax.transAxes, fontsize=7.5, color="0.3", va="top")
    # The crossing that matters is the one *after* the peak: the box is empty
    # before the plume arrives, so a naive first-crossing reads t = 36 d.
    under = np.where((mo <= GATE) & (np.arange(len(mo)) > ip))[0]
    if under.size:
        td = float(t[under[0]])
        ax.axvline(td, color="#1f4e79", ls=":", lw=1.0)
        ax.annotate("under $\\mathbf{q}^\\ast$: out of violation\nafter %.0f d" % td,
                    xy=(td, GATE), xytext=(7, -34), textcoords="offset points",
                    fontsize=7.5, color="#1f4e79")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, **FIG_KW); plt.close(fig)
    return str(out)


def _ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:                                                   # bundled wheel
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode(frames: Sequence, mp4: Path, gif: Path, fps: float = 6.0) -> dict:
    """mp4 when an encoder exists, a gif always -- the rule plume_movie3d uses."""
    out = {"mp4": None, "gif": None, "fps": fps, "n_frames": len(frames)}
    if not frames:
        return out
    ff = _ffmpeg()
    if ff:
        with tempfile.TemporaryDirectory() as td:
            for i, im in enumerate(frames):
                im.save(Path(td) / ("f%05d.png" % i))
            cmd = [ff, "-y", "-loglevel", "error", "-framerate", str(fps),
                   "-i", str(Path(td) / "f%05d.png"),
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                   "-movflags", "+faststart", str(mp4)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and mp4.exists():
                out["mp4"] = str(mp4)
            else:                                          # pragma: no cover
                out["mp4_error"] = (r.stderr or "").strip()[:300]
    gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(gif, save_all=True, append_images=list(frames[1:]),
                   duration=int(round(1000 / max(fps, 1e-6))), loop=0, optimize=True)
    if gif.exists():
        out["gif"] = str(gif)
    return out


def render_frame(fields, g, box, wells, q, f, trace_n, trace_o, bg="#0b0b12"):
    """One animation frame: both planes, both cases, and the moving trace."""
    from PIL import Image
    cmap, norm = _cmap_norm()
    t = fields["times"][f]
    fig = plt.figure(figsize=(7.6, 5.0), dpi=100, facecolor=bg)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.62], hspace=0.46,
                          wspace=0.10, left=0.075, right=0.885, top=0.90, bottom=0.08)
    for r, key in enumerate(("C_none", "C_opt")):
        A = fields[key][f]
        for c in (0, 1):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor(bg)
            if c == 0:
                im = ax.imshow(A[g["iz"]], origin="lower", cmap=cmap, norm=norm,
                               extent=(0, g["lx"], 0, g["ly"]), aspect="auto",
                               interpolation="nearest")
                _decorate_xy(ax, box, wells, q, g)
            else:
                im = ax.imshow(A[:, g["iy"], :].T, origin="lower", cmap=cmap,
                               norm=norm, extent=(0, g["lx"], 0, g["lz"]),
                               aspect="auto", interpolation="nearest")
                _decorate_xz(ax, box, wells, q)
            ax.tick_params(colors="#cfd3da", labelsize=6.5)
            for sp in ax.spines.values():
                sp.set_color("#3a3f4b")
            if r == 0:
                ax.set_xlabel("")
            else:
                ax.xaxis.label.set_fontsize(6.5)
            if r == 0:
                ax.set_title("x-y @ z=%.1f m" % g["z"] if c == 0 else
                             "x-z @ y=%.0f m" % g["y"], color="#cfd3da",
                             fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel("untreated" if r == 0 else r"$\mathbf{q}^\ast$",
                              color="#e8b45a" if r == 0 else "#00d1a0", fontsize=9)
    ax = fig.add_subplot(gs[2, :])
    ax.set_facecolor(bg)
    m = fields["times"] <= t + 1e-9
    ax.semilogy(trace_n[0], np.maximum(trace_n[1], 1e-6), color="#e8b45a", lw=1.0,
                alpha=0.40)
    ax.semilogy(trace_o[0], np.maximum(trace_o[1], 1e-6), color="#00d1a0", lw=1.0,
                alpha=0.40)
    ax.semilogy(trace_n[0][m], np.maximum(trace_n[1][m], 1e-6), color="#e8b45a", lw=1.8)
    ax.semilogy(trace_o[0][m], np.maximum(trace_o[1][m], 1e-6), color="#00d1a0", lw=1.8)
    if m.any():
        i = int(np.where(m)[0][-1])
        ax.plot(trace_n[0][i], max(trace_n[1][i], 1e-6), "o", color="#e8b45a", ms=5)
        ax.plot(trace_o[0][i], max(trace_o[1][i], 1e-6), "o", color="#00d1a0", ms=5)
    ax.axhline(GATE, color="#8b8f9a", ls="--", lw=0.9)
    ax.set_xlim(fields["times"][0], fields["times"][-1])
    lo = min(1e-6, float(np.nanmin(trace_o[1])))
    hi = float(np.nanmax(trace_n[1]))
    ax.set_ylim(lo, hi * 12.0)
    ax.tick_params(colors="#cfd3da", labelsize=6.5)
    for sp in ax.spines.values():
        sp.set_color("#3a3f4b")
    ax.set_ylabel("compliance-box mean [mg/L]", color="#cfd3da", fontsize=7)
    ax.set_xlabel("time [d]", color="#cfd3da", fontsize=7)
    ax.text(0.010, 0.93, "t = %.0f d" % t, transform=ax.transAxes, color="white",
            fontsize=10.5, va="top", family="monospace")
    ax.text(0.995, 0.93, "peak %.0f / %.1f mg/L      sum q = %.1f m3/d" % (
        fields["C_none"][f].max(), fields["C_opt"][f].max(), float(np.sum(q))),
        transform=ax.transAxes, color="#cfd3da", fontsize=6.5, ha="right", va="top")
    cax = fig.add_axes([0.905, 0.40, 0.014, 0.48])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      ticks=CTICKS)
    cb.ax.tick_params(colors="#cfd3da", labelsize=6)
    cb.set_label("C [mg/L]", color="#cfd3da", fontsize=7)
    cb.outline.set_edgecolor("#3a3f4b")
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return Image.fromarray(arr)


def make_movie(fields, g, cfg, policy, movdir: Path, fps: float,
               stride: int = 1) -> dict:
    box = compliance_box(cfg)
    wells = (fields.get("meta") or {}).get("wells") or []
    q = _qstar(fields, policy)
    trace_n = (fields["times"], box_mean(fields["C_none"], g, box)) if box else None
    trace_o = (fields["times"], box_mean(fields["C_opt"], g, box)) if box else None
    if trace_n is None:                     # no compliance box: use the domain
        trace_n = (fields["times"], fields["C_none"].mean(axis=(1, 2, 3)))
        trace_o = (fields["times"], fields["C_opt"].mean(axis=(1, 2, 3)))
    idx = list(range(0, len(fields["times"]), max(int(stride), 1)))
    frames = [render_frame(fields, g, box, wells, q, f, trace_n, trace_o)
              for f in idx]
    movdir.mkdir(parents=True, exist_ok=True)
    rep = encode(frames, movdir / "plume_slices.mp4",
                 movdir / "plume_slices.gif", fps=fps)
    rep["frames"] = idx
    rep["tiles"] = "xy @ compliance plane | xz @ middle well column, untreated | q*"
    return rep


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run(run_dir: Path, driver_log: Optional[Path] = None, out_dir: Optional[Path] = None,
        movie: bool = True, fps: float = 6.0, stride: int = 1,
        picks: Sequence[int] = (0, 7, 13, 23), verbose: bool = True) -> dict:
    """Write every artifact for one completed run and return a manifest."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or run_dir)
    art = load_run(run_dir)
    metrics, cfg, policy = art["metrics"], art["config"], art["policy"]
    terms = cost_terms(metrics)
    trace = {"rows": [], "final": {}, "calib": {}}
    if driver_log is not None and Path(driver_log).exists():
        trace = parse_driver_log(Path(driver_log))
    rep: dict = {"run": str(run_dir), "driver_log": str(driver_log) if driver_log else None,
                 "figures": {}, "movies": {}, "terms": terms,
                 "trace": {"rows": trace["rows"], "final": trace["final"],
                           "calib": trace["calib"]},
                 "sources": {}}

    figdir = out_dir / "figures"
    if trace["rows"]:
        rep["figures"]["obj_evolution"] = plot_objective(trace, terms,
                                                         figdir / "obj_evolution.png")
    rep["figures"]["obj_terms"] = plot_terms(terms, figdir / "obj_terms.png")

    npz = run_dir / "movies" / "fields.npz"
    if npz.exists():
        fields = load_fields(npz)
        g = grid_of(cfg, fields)
        rep["sources"]["fields"] = str(npz)
        rep["fields"] = {"frames": int(len(fields["times"])),
                         "times": [float(x) for x in fields["times"]],
                         "peak_none": float(fields["C_none"].max()),
                         "peak_opt": float(fields["C_opt"].max()),
                         "final_peak_none": float(fields["C_none"][-1].max()),
                         "final_peak_opt": float(fields["C_opt"][-1].max())}
        box = compliance_box(cfg)
        if box:
            mn = box_mean(fields["C_none"], g, box)
            mo = box_mean(fields["C_opt"], g, box)
            rep["compliance_box"] = {"extent": list(box),
                                     "peak_none": float(mn.max()),
                                     "peak_opt": float(mo.max()),
                                     "final_none": float(mn[-1]),
                                     "final_opt": float(mo[-1]),
                                     "days_under_gate_opt":
                                         _crossing(fields["times"], mo)}
        rep["figures"]["plume_slices"] = plot_slices(fields, g, cfg, policy,
                                                     figdir / "plume_slices.png", picks)
        rep["figures"]["plume_trace"] = plot_trace(fields, g, cfg,
                                                   figdir / "plume_trace.png")
        if movie:
            rep["movies"]["plume_slices"] = make_movie(fields, g, cfg, policy,
                                                       out_dir / "movies", fps, stride)
    else:
        rep["sources"]["fields"] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnostics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if verbose:
        print_summary(rep)
    return rep


def _stack(paths: Sequence[Optional[str]], out: Path, pad: int = 26) -> Optional[str]:
    """Stack figures vertically at one common print width, on a white canvas.

    The thesis includes these at ``0.86\\linewidth``; panel widths of 1066 and
    748 px do not line up on their own, and a figure whose two halves have
    different scales reads as if the axes were not comparable.
    """
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths if p and Path(p).exists()]
    if not ims:
        return None
    w = max(im.width for im in ims)
    rows = [im if im.width == w else
            im.resize((w, int(round(im.height * w / im.width))), Image.LANCZOS)
            for im in ims]
    H = sum(r.height for r in rows) + pad * (len(rows) + 1)
    canvas = Image.new("RGB", (w + 2 * pad, H), "white")
    y = pad
    for r in rows:
        canvas.paste(r, (pad, y))
        y += r.height + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return str(out)


def montage(rep: dict, out_dir: Path, tag: str = "t2001_replica") -> dict:
    """The two print-width panels the thesis includes: search, then plume."""
    f = rep.get("figures", {})
    res: dict = {}
    s = _stack([f.get("obj_evolution"), f.get("obj_terms")],
               Path(out_dir) / ("%s_search.png" % tag))
    if s:
        res["search"] = s
    q = _stack([f.get("plume_slices"), f.get("plume_trace")],
               Path(out_dir) / ("%s_plume.png" % tag))
    if q:
        res["plume"] = q
    return res


def print_summary(rep: dict) -> None:
    t = rep["terms"]
    p = t["parts"]
    print("[diag] run %s" % rep["run"])
    print("       f*        %.1f   (J_train %.1f + penalty %.1f)"
          % (t["f_star"], t["j_train"], t["penalty"]))
    print("       terms     pump %.0f  treat %.0f  res %.0f  time %.0f"
          % (p["J_pump"], p["J_treat"], p["J_res"], p["J_time"]))
    print("       hinge     CVaR_G %+.4f mg/L, rho %.0e -> %.1f (%.1f%% of f*)"
          % (t["cvar"], t["rho"], t["penalty"], 100 * t["penalty"] / t["f_star"]))
    print("       rel.      train %.4f (M=%d)   test %.4f (M=%d)"
          % (t["reliability_train"], t["M_train"], t["reliability_test"], t["M_test"]))
    rows = rep["trace"]["rows"]
    if rows:
        print("       search    %d iterations, %.3g -> %.3g, sum_q %.1f -> %.1f"
              % (len(rows), rows[0]["best"], rows[-1]["best"],
                 rows[0]["sum_q"], rows[-1]["sum_q"]))
    else:
        print("       search    no driver log given; objective panel skipped")
    if "fields" in rep:
        f = rep["fields"]
        print("       plume     %d frames, peak %.0f / %.1f mg/L, final max %.2f / %.3f"
              % (f["frames"], f["peak_none"], f["peak_opt"],
                 f["final_peak_none"], f["final_peak_opt"]))
    if rep.get("compliance_box"):
        b = rep["compliance_box"]
        print("       box %s  peak %.1f / %.1f mg/L, final %.2f / %.3f"
              % (b["extent"], b["peak_none"], b["peak_opt"],
                 b["final_none"], b["final_opt"]))
    for k, v in rep["figures"].items():
        print("       fig       %-13s %s" % (k, v))
    for k, v in rep["movies"].items():
        print("       movie     %-13s gif=%s mp4=%s" % (k, v.get("gif"), v.get("mp4")))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Figures and a movie for one completed 3D run, from artifacts "
                    "only (no solver is called).")
    ap.add_argument("--run", required=True, help="run directory (metrics.json, "
                    "policy.json, movies/fields.npz)")
    ap.add_argument("--driver-log", default=None,
                    help="detached driver log with the per-iteration [opt] lines")
    ap.add_argument("--out", default=None, help="output directory (default: --run)")
    ap.add_argument("--no-movie", action="store_true", help="skip the animation")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--picks", default="0,7,13,23",
                    help="frame indices for the slice figure")
    ap.add_argument("--montage", default=None,
                    help="also stack the panels into two print-width figures "
                         "in this directory (e.g. TEX/figs)")
    ap.add_argument("--tag", default="t2001_replica",
                    help="filename prefix for --montage (default: t2001_replica)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    picks = [int(x) for x in str(a.picks).replace(" ", "").split(",") if x != ""]
    rep = run(Path(a.run), Path(a.driver_log) if a.driver_log else None,
              Path(a.out) if a.out else None, not a.no_movie, a.fps, a.stride,
              picks, not a.quiet)
    if a.montage and rep.get("figures"):
        got = montage(rep, Path(a.montage), a.tag)
        rep["montage"] = got
        if not a.quiet:
            for k, v in got.items():
                print("       montage   %-13s %s" % (k, v))
    return 0 if rep.get("figures") else 2


if __name__ == "__main__":
    raise SystemExit(main())
