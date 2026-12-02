#!/usr/bin/env python3
"""probe_2001.py — local feasibility probe for the 2001 problem.

Builds the level-3 (or smaller) grid, spins up ``--history-years`` of
unpumped transport per scenario (the t=0 plume), places the candidate wells
around that plume, and evaluates a handful of pumping policies on the train
archive.  Answers, *before* any GPU launch:

  * does the unpumped plume violate the compliance window at all (q=0)?
  * can pumping inside the capacity rule (sum q <= 200, q_i <= 50) fix it?
  * how expensive is one evaluation at this grid on this device?

Usage::

    python SCRIPTS/probe_2001.py --nx 128 --ny 64 --nz 32 \
        --history-years 5 --n-scen 8 --qs zero,q6,q12,q22

The run script's own ``--history-years`` flag is the production path; this
probe just reuses the same machinery locally.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import full3D_colab_run as f3  # noqa: E402


def compliance_points(region, ly, z):
    """Lattice of compliance points, or the single downstream point."""
    if not region:
        return [[185.0, 0.5 * ly, z]]
    x0, x1, nx, y0, y1, ny = [float(v) for v in region]
    xs = np.linspace(x0, x1, max(int(nx), 1))
    ys = np.linspace(y0, y1, max(int(ny), 1))
    return [[float(x), float(y), z] for x in xs for y in ys]

def build_level3_like(nx, ny, nz, n_scen, history_years, dtype="float32",
                      device="cpu", ly=100.0, compliance_region=None):
    """Replicate the run_torch setup up to the train archive (few scenarios)."""
    cfg = {
        "nx": nx, "ny": ny, "nz": nz,
        "lx": 200.0, "ly": ly, "lz": 20.0,
        "k0": 10.0, "kv_ratio": 0.1, "phi": 0.30, "R": 1.0, "grad": 1e-3,
        "alpha_l": 5.0, "alpha_th": 0.5, "alpha_tv": 0.05, "decay": 0.0,
        "sigma": 0.5, "ell_x": 20.0, "ell_y": 20.0, "ell_z": 6.0,
        "n_kl": 0, "target_variance": 0.95, "n_kl_cap": 16384,
        "n_wells": 9, "q_max": 50.0, "Q_max": 200.0,
        "eps_well": 1.5, "z_screen_frac": 0.3,
        "source_xyz": [30.0, 0.5 * ly, 10.0], "source_q": 10.0, "source_c": 100.0,
        "source_days": 365.0, "history_years": history_years,
        "compliance_xyz": compliance_points(compliance_region, ly, 10.0),
        "obs_xyz": [[100.0, 0.5 * ly, 10.0]],
        "dt": 36.5, "nsteps": 100,
        "c_e": 1.0, "c_w": 1.0, "c_m": 1.0, "c_tau": 1.0, "c_fail": 10.0,
        "creg": 1.0, "window_start": 0.8, "h_min": -10.0, "eps_time": 0.05,
        "alpha": 0.05, "alpha_h": 0.01, "rho_g": 1e6, "rho_h": 1e6,
        "flow_chunk": 8, "batch_chunk": 2,
        "seed": 0, "seed_train": 1000,
    }
    grid = f3.Grid3D(nx, ny, nz, cfg["lx"], cfg["ly"], cfg["lz"])
    aquifer = f3.Aquifer3D(
        K=np.full((nz, ny, nx), cfg["k0"]), kv_ratio=cfg["kv_ratio"],
        phi=cfg["phi"], R=cfg["R"], alpha_l=cfg["alpha_l"],
        alpha_th=cfg["alpha_th"], alpha_tv=cfg["alpha_tv"], decay=cfg["decay"])
    kl = f3.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
                 n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
                 target_variance=cfg["target_variance"],
                 n_kl_cap=cfg["n_kl_cap"])
    print(f"KL: n_kl={kl.n_kl} retained_variance={kl.retained:.3f}", flush=True)
    fwd = f3.ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
        source_xyz=tuple(cfg["source_xyz"]), source_q=cfg["source_q"],
        source_c=cfg["source_c"], source_days=cfg["source_days"],
        history_years=cfg["history_years"],
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]], eps_well=cfg["eps_well"])
    cost = f3.CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"],
        window_start=cfg["window_start"], h_min=cfg["h_min"],
        eps_time=cfg["eps_time"], alpha=cfg["alpha"], alpha_h=cfg["alpha_h"])

    # ---- well placement from the 5-scenario historical plume ------------
    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    z_top, z_bot = z_mid + half, z_mid - half
    dummy_well = np.array([[grid.lx / 2, grid.ly / 2, z_top, z_bot]])
    design_scen = f3.sample_scenarios(grid, kl, [9000 + k for k in range(5)])
    t0 = time.time()
    design = f3.TorchArchive3D(grid, aquifer, dummy_well, design_scen, fwd,
                               device=device, dtype=dtype, label="design",
                               flow_chunk=cfg["flow_chunk"])
    C_design = (design.C0 if fwd.history_years > 0.0
                else design.transport(np.zeros((1, 1))).C_final[0])
    Cmean = C_design.detach().cpu().numpy().mean(axis=0).reshape(nz, ny, nx)
    C2d = Cmean.mean(axis=0)
    threshold = 0.05 * float(C2d.max())
    mask = C2d >= threshold
    plume_xy = np.column_stack([
        grid.x0 + (np.nonzero(mask)[1] + 0.5) * grid.dx,
        grid.y0 + (np.nonzero(mask)[0] + 0.5) * grid.dy,
    ])
    well_specs = f3.place_wells_3d(grid, plume_xy, cfg["n_wells"],
                                   z_top, z_bot, seed=cfg["seed"])
    print(f"design spin-up {time.time() - t0:.1f}s; wells at\n"
          f"  {np.round(well_specs[:, :2], 1).tolist()}", flush=True)

    scen = f3.sample_scenarios(grid, kl,
                               [cfg["seed_train"] + i for i in range(n_scen)])
    t0 = time.time()
    archive = f3.TorchArchive3D(grid, aquifer, well_specs, scen, fwd,
                                device=device, dtype=dtype, label="probe",
                                flow_chunk=cfg["flow_chunk"])
    print(f"probe archive ({n_scen} scen, spin-up included) "
          f"{time.time() - t0:.1f}s", flush=True)

    # IC statistics at the compliance cell
    ic = archive.C0.detach().cpu().numpy() if fwd.history_years > 0.0 else None
    if ic is not None:
        comp = archive.compliance_cells
        c_at_comp = ic.reshape(ic.shape[0], -1)[:, comp].max()
        print(f"IC: mean mass {ic.sum(axis=(1, 2, 3)).mean():.3g}, "
              f"peak C {ic.max():.3g}, max C@compliance {c_at_comp:.3g}",
              flush=True)
    return grid, archive, cost, cfg


def eval_q(archive, cost, name, q):
    t0 = time.time()
    ev = archive.evaluate(q, cost)
    dt = time.time() - t0
    J = ev.J
    G = ev.G
    tau = ev.tau
    reliab = float(np.mean(G <= 0.0))
    print(f"[{name}] q={np.round(q, 2).tolist()}  {dt:.1f}s")
    print(f"   J mean {J.mean():.2f}  (pump {np.mean([d['J_pump'] for d in ev.details]):.0f} "
          f"treat {np.mean([d['J_treat'] for d in ev.details]):.0f} "
          f"res {np.mean([d['J_res'] for d in ev.details]):.0f} "
          f"time {np.mean([d['J_time'] for d in ev.details]):.0f})")
    print(f"   G per scen: {np.round(G, 3).tolist()}")
    print(f"   reliability {reliab:.3f}  tau_c mean {tau.mean():.0f} d  "
          f"max mass-bal err {max(abs(d['mass_balance_error']) for d in ev.details):.2e}",
          flush=True)
    return reliab


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=64)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--n-scen", type=int, default=8)
    ap.add_argument("--history-years", type=float, default=5.0)
    ap.add_argument("--ly", type=float, default=100.0,
                    help="domain width in y (source/compliance re-centre on ly/2)")
    ap.add_argument("--qs", default="zero,q6,q12,q22",
                    help="comma list: zero|q6|q12|q22 or explicit q vectors")
    ap.add_argument("--compliance-region", default="",
                    help="x0,x1,nx,y0,y1,ny lattice over the plume footprint; "
                         "empty keeps the single downstream point at x=185")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    region = None
    if args.compliance_region.strip():
        region = tuple(float(v) for v in
                       args.compliance_region.replace(";", ",").split(","))
    grid, archive, cost, cfg = build_level3_like(
        args.nx, args.ny, args.nz, args.n_scen, args.history_years,
        dtype=args.dtype, device=args.device, ly=args.ly,
        compliance_region=region)
    n = archive.n_wells
    q22 = 200.0 / n
    presets = {
        "zero": np.zeros(n),
        "q6": np.full(n, 6.25),
        "q12": np.full(n, 12.5),
        "q22": np.full(n, q22),
    }
    for name in args.qs.split(","):
        name = name.strip()
        if not name:
            continue
        if name in presets:
            q = presets[name]
        else:
            q = np.array([float(x) for x in name.replace(";", ",").split(",")])
        if q.size != n:
            print(f"[{name}] wrong length {q.size} (need {n})", flush=True)
            continue
        eval_q(archive, cost, name, q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
