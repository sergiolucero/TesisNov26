"""Plot one conductivity realization per grid preset.

Samples the same KL coefficients (seed 1000 = the first training scenario) on
every grid and writes, under ``hydrologies/conductivity/``:

  conductivity_<preset>.png   two views of log10 K (map slice + vertical section)
  montage.png                 all map views on one shared colour scale
  K_<preset>.npz              the raw K arrays (plus grid metadata)

All figures share one log10(K) scale (the exp(+-3.5 sigma) clip bounds), so the
grids are directly comparable.

Usage:  python SCRIPTS/plot_conductivity.py [preset ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import full3D_colab_run as runner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hydrologies" / "conductivity"

DEFAULT_PRESETS = [
    "smoke", "quick", "full", "paper", "size_mid",
    "paperGPU", "paperGPU_level2", "paperGPU_level3", "paperGPU_big",
]

KMIN, KMAX = 1.7, 58.0  # exp(+-3.5 sigma) clip bounds of the generator


def field_for(preset: str, seed: int) -> tuple[dict, "runner.Grid3D", "runner.KL3D", np.ndarray]:
    cfg = runner.build_config(preset, {})
    grid = runner.Grid3D(nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"],
                         lx=cfg["lx"], ly=cfg["ly"], lz=cfg["lz"])
    kl = runner.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"],
                     cfg["ell_z"], n_kl=cfg["n_kl"], k0=cfg["k0"],
                     kv_ratio=cfg["kv_ratio"],
                     target_variance=cfg["target_variance"],
                     n_kl_cap=cfg["n_kl_cap"])
    scen = runner.sample_scenarios(grid, kl, [seed])[0]  # first training seed
    return cfg, grid, kl, scen.K


def map_view(ax, grid: "runner.Grid3D", K: np.ndarray, cfg: dict):
    kz = grid.nz // 2
    img = ax.imshow(np.log10(K[kz]), origin="lower",
                    extent=[grid.x0, grid.x0 + grid.lx, grid.y0, grid.y0 + grid.ly],
                    vmin=np.log10(KMIN), vmax=np.log10(KMAX),
                    cmap="viridis", aspect="auto")
    sx, sy, _ = cfg["source_xyz"]
    ax.plot(sx, sy, marker="*", ms=16, mfc="crimson", mec="k", mew=0.8,
            label="source")
    for cx, cy, _ in cfg["compliance_xyz"]:
        ax.plot(cx, cy, marker="x", ms=7, mfc="none", mec="k", mew=1.6)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    return img


def section_view(ax, grid: "runner.Grid3D", K: np.ndarray, cfg: dict):
    jy = int(round(0.5 * grid.ly / grid.dy))
    jy = min(max(jy, 0), grid.ny - 1)
    img = ax.imshow(np.log10(K[:, jy, :]), origin="lower",
                    extent=[grid.x0, grid.x0 + grid.lx, grid.z0, grid.z0 + grid.lz],
                    vmin=np.log10(KMIN), vmax=np.log10(KMAX),
                    cmap="viridis", aspect="auto")
    sx, _, sz = cfg["source_xyz"]
    ax.plot(sx, sz, marker="*", ms=16, mfc="crimson", mec="k", mew=0.8)
    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    ax.axhline(z_mid - half, color="w", ls="--", lw=1.0)
    ax.axhline(z_mid + half, color="w", ls="--", lw=1.0)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("presets", nargs="*", default=DEFAULT_PRESETS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=1000,
                    help="KL coefficient seed (default: first training seed)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"writing to {out}  (seed {args.seed})")
    summary = []
    for preset in args.presets:
        cfg, grid, kl, K = field_for(preset, args.seed)
        np.savez(out / f"K_{preset}.npz", K=K,
                 nx=grid.nx, ny=grid.ny, nz=grid.nz,
                 lx=grid.lx, ly=grid.ly, lz=grid.lz,
                 n_kl=kl.n_kl, retained=kl.retained,
                 k_min=kl.k_min, k_max=kl.k_max)
        summary.append((preset, cfg, grid, kl, K))

        fig, (ax_m, ax_s) = plt.subplots(
            1, 2, figsize=(11, 4.6), constrained_layout=True)
        img_m = map_view(ax_m, grid, K, cfg)
        img_s = section_view(ax_s, grid, K, cfg)
        ax_m.set_title(f"map slice at z = {grid.lz / 2:.0f} m")
        ax_s.set_title(f"section at y = {grid.ly / 2:.0f} m")
        fig.colorbar(img_m, ax=[ax_m, ax_s], label=r"$\log_{10} K_h$ [m/d]")
        fig.suptitle(
            f"{preset}  ({grid.nx}\u00d7{grid.ny}\u00d7{grid.nz} cells, "
            f"{grid.lx:.0f}\u00d7{grid.ly:.0f}\u00d7{grid.lz:.0f} m)  \u00b7  "
            f"n_kl={kl.n_kl}  \u00b7  retained variance {kl.retained:.3f}  \u00b7  "
            f"seed {args.seed}")
        fig.savefig(out / f"conductivity_{preset}.png", dpi=130)
        plt.close(fig)
        print(f"  {preset:20s} {grid.nx}x{grid.ny}x{grid.nz} cells  "
              f"n_kl={kl.n_kl:5d}  retained={kl.retained:.3f}  "
              f"K in [{K.min():.2f}, {K.max():.2f}] m/d")

    # montage of all map views on the shared colour scale
    n = len(summary)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (preset, cfg, grid, kl, K) in zip(axes, summary):
        img = map_view(ax, grid, K, cfg)
        ax.set_title(f"{preset}\n{grid.nx}\u00d7{grid.ny}\u00d7{grid.nz}  "
                     f"(n_kl={kl.n_kl})", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.colorbar(img, ax=axes[:n].tolist(), label=r"$\log_{10} K_h$ [m/d]",
                 shrink=0.85)
    fig.suptitle(f"Conductivity fields across grids (seed {args.seed}, "
                 "same colour scale)")
    fig.savefig(out / "montage.png", dpi=130)
    plt.close(fig)
    print(f"  montage of {n} map views -> montage.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
