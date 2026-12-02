"""Does TorchArchive3D see the plume the raw field transport sees? (level 3)"""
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
cost = f3.CostConfig3D(
    c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
    c_fail=cfg["c_fail"], creg=cfg["creg"], window_start=cfg["window_start"],
    h_min=cfg["h_min"], eps_time=cfg["eps_time"],
    alpha=cfg["alpha"], alpha_h=cfg["alpha_h"],
)
seeds = [int(a) for a in sys.argv[1:]] or [777]
scen = f3.sample_scenarios(grid, kl, seeds)
arch = f3.TorchArchive3D(grid, aq, np.zeros((1, 4)), scen, fwd,
                         device="cpu", dtype=torch.float32)
print("compliance_cells", arch.compliance_cells, flush=True)
ev = arch.evaluate_many(torch.zeros(len(seeds), 1), cost)
print("seeds", seeds, "G per scenario", [round(float(x), 3) for x in ev.G[0]],
      "mean_J", [round(float(x), 1) for x in ev.mean_J], flush=True)
tb = arch.transport(torch.zeros(1, 1), store_fields=True)
c = int(arch.compliance_cells[0])
Cf = tb.fields[:, 0, 0, :]                 # (nsteps+1, n)
i0 = int(fwd.nsteps * 0.8)
print("peak C at the compliance cell over the window:",
      float(Cf[i0:, c].max()), flush=True)
print("peak C over the whole field, window:",
      float(Cf[i0:].max()), flush=True)
print("C_well shape", tuple(tb.C_well.shape) if hasattr(tb, "C_well") else None,
      flush=True)
