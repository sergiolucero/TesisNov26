"""Where does the level-3 plume actually go (single downstream point problem)?

Rebuilds the paperGPU_level3 problem, runs ONE unpumped transport with
store_fields, and prints the peak-in-window concentration at each x slice
(max over y,z), plus the value at the monitoring cell x=185 m.  Explains why the
no-pump policy already complies (G = -1) at 262 144 cells.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("f3", ROOT / "full3D_colab_run.py")
f3 = importlib.util.module_from_spec(spec)
sys.modules["f3"] = f3
spec.loader.exec_module(f3)

cfg = f3.build_config("paperGPU_level3", {})
grid = f3.Grid3D(cfg["nx"], cfg["ny"], cfg["nz"], cfg["lx"], cfg["ly"], cfg["lz"])
aq = f3.Aquifer3D(
    K=np.full((grid.nz, grid.ny, grid.nx), cfg["k0"]),
    kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
    alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"], alpha_tv=cfg["alpha_tv"],
    decay=cfg["decay"],
)
kl = f3.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
             n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
             target_variance=cfg["target_variance"], n_kl_cap=cfg["n_kl_cap"])
fwd = f3.ForwardConfig3D(
    dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
    source_xyz=tuple(cfg["source_xyz"]),
    source_q=cfg["source_q"], source_c=cfg["source_c"],
    source_days=cfg["source_days"], history_years=cfg["history_years"],
    compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
    obs_xyz=[tuple(p) for p in cfg["obs_xyz"]], eps_well=cfg["eps_well"],
)
print(f"grid {grid.nx}x{grid.ny}x{grid.nz} = {grid.n} cells, n_kl={kl.n_kl}, "
      f"nsteps={fwd.nsteps}, source={fwd.source_xyz}, "
      f"compliance={cfg['compliance_xyz']}", flush=True)

scen = f3.sample_scenarios(grid, kl, [777])
arch = f3.TorchArchive3D(grid, aq, np.zeros((1, 4)), scen, fwd,
                         device="cpu", dtype=torch.float32)
tb = arch.transport(torch.zeros(1, 1), store_fields=True)
Cf = tb.fields                       # (nsteps+1, S, M, n)
i0 = int(fwd.nsteps * 0.8)
win = Cf[i0:].reshape(-1, grid.nz, grid.ny, grid.nx)
peak = win.amax(dim=0)
xz = peak.amax(dim=(0, 1))
print(f"fields {tuple(Cf.shape)}, window starts step {i0}, "
      f"peak C anywhere = {float(xz.max()):.4g}", flush=True)
print("x (m)   peak C over y,z in window", flush=True)
for i in range(0, grid.nx, 8):
    print(f"{i * grid.dx:7.1f}   {float(xz[i]):12.6g}", flush=True)
icomp = int(round(cfg["compliance_xyz"][0][0] / grid.dx))
print(f"monitoring cell x={icomp * grid.dx:.1f} m: peak C = "
      f"{float(xz[icomp]):.6g}  -> G = {float(xz[icomp]) - cfg['creg']:+.6g}",
      flush=True)
