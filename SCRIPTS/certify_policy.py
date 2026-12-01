#!/usr/bin/env python3
"""certify_policy.py -- how reliable is a policy, really?

The runs in ``out3d_colab/`` were scored on ``m_test = 128`` fresh scenarios.
At that sample size the Wilson interval around a reliability of 0.96 is roughly
``[0.91, 0.98]``, which straddles the 0.94 gate: the runs show a policy is *not
shown* unreliable, not that it is certified.  This script re-scores held-out
policies on an ensemble an order of magnitude larger, so the interval can
resolve the question either way.

It rebuilds the exact problem from a finished run's own ``run_config.json`` and
``policy.json`` (grid, aquifer, KL basis, wells, cost model), then evaluates:

  * the policy itself,
  * the do-nothing policy (the baseline the search had to beat),

on fresh scenarios drawn from ``--seed0`` upward, which are disjoint from both
the training seeds (1000...) and the original test seeds (500000...).

Usage::

    # one process, 512 fresh scenarios
    python SCRIPTS/certify_policy.py --run out3d_colab/run_paperGPU \
        --m-test 512 --seed0 600000 --out out3d_colab/certify/pg_shard0.json

    # the parallel driver: 4 workers x 512 scenarios = 2048
    python SCRIPTS/certify_all.py

The scenario axis is embarrassingly parallel (each scenario is an independent
flow + transport solve), so ``certify_all.py`` shards it across processes and
merges the shards with a combined interval.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import full3D_colab_run as f3  # noqa: E402


# ----------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def jeffreys(k: int, n: int) -> tuple[float, float]:
    """Jeffreys interval -- the honest one when k is near 0 or near n."""
    from scipy.stats import beta

    return (float(beta.ppf(0.025, k + 0.5, n - k + 0.5)),
            float(beta.ppf(0.975, k + 0.5, n - k + 0.5)))


# --------------------------------------------------------------------- problem
def load_run(run_dir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Recover the exact problem and policy from a finished run's artifacts.

    metrics.json is authoritative for the KL basis: older run_config.json files
    predate n_kl_cap, and re-deriving the cap could silently change the
    random field the policy was trained against.
    """
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    pol = json.loads((run_dir / "policy.json").read_text(encoding="utf-8"))
    met_path = run_dir / "metrics.json"
    if met_path.exists():
        met = json.loads(met_path.read_text(encoding="utf-8"))
        kl = met.get("kl") or {}
        if kl.get("n_kl"):
            cfg["n_kl"] = int(kl["n_kl"])
            cfg["_n_kl_from_metrics"] = True
    q = np.asarray(pol["q"], dtype=float)
    wells = np.asarray(pol["wells"], dtype=float)
    return cfg, q, wells


def build(cfg: dict, wells: np.ndarray, dtype: str, device: str):
    grid = f3.Grid3D(cfg["nx"], cfg["ny"], cfg["nz"],
                     cfg["lx"], cfg["ly"], cfg["lz"])
    aquifer = f3.Aquifer3D(
        K=np.full((cfg["nz"], cfg["ny"], cfg["nx"]), cfg["k0"]),
        kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
        alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"],
        alpha_tv=cfg["alpha_tv"], decay=cfg["decay"])
    kl = f3.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
                 n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
                 target_variance=cfg["target_variance"],
                 n_kl_cap=int(cfg.get("n_kl_cap", 16384)))
    fwd = f3.ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
        source_xyz=tuple(cfg["source_xyz"]), source_q=cfg["source_q"],
        source_c=cfg["source_c"], source_days=cfg["source_days"],
        history_years=cfg.get("history_years", 0.0),
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]], eps_well=cfg["eps_well"])
    cost = f3.CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"], window_start=cfg["window_start"],
        h_min=cfg["h_min"], eps_time=cfg["eps_time"], alpha=cfg["alpha"],
        alpha_h=cfg["alpha_h"])
    return grid, aquifer, kl, fwd, cost


def score(grid, aquifer, kl, fwd, cost, wells, q, seeds, dtype, device,
          chunk=64, q_tag="q", flow_chunk=8):
    """Evaluate one policy on a scenario list, in memory-bounded chunks."""
    n = len(seeds)
    G = np.empty(n)
    J = np.empty(n)
    tau = np.empty(n)
    mbe = np.empty(n)
    cfg_flow = flow_chunk
    active = int(np.sum(np.asarray(q) > 0.0))
    t0 = time.time()
    for lo in range(0, n, chunk):
        sub = seeds[lo:lo + chunk]
        scen = f3.sample_scenarios(grid, kl, list(sub))
        arc = f3.TorchArchive3D(grid, aquifer, wells, scen, fwd,
                                device=device, dtype=dtype, label=q_tag,
                                flow_chunk=min(int(cfg_flow), len(sub)))
        ev = arc.evaluate(np.asarray(q, dtype=float), cost)
        sl = slice(lo, lo + len(sub))
        G[sl] = np.asarray(ev.G, dtype=float)
        J[sl] = np.asarray(ev.J, dtype=float)
        tau[sl] = np.asarray(ev.tau, dtype=float)
        mbe[sl] = np.asarray([d["mass_balance_error"] for d in ev.details])
        del arc, ev
    rel = float(np.mean(G <= 0.0))
    k = int(np.sum(G <= 0.0))
    lo_w, hi_w = wilson(k, n)
    lo_j, hi_j = jeffreys(k, n)
    return {
        "tag": q_tag,
        "n_scen": n,
        "hits": k,
        "reliability": rel,
        "wilson95": [lo_w, hi_w],
        "jeffreys95": [lo_j, hi_j],
        "excludes_gate": bool(lo_w >= 0.94),
        "gate_pass_point": bool(rel >= 0.94),
        "mean_G": float(G.mean()),
        "cvar_G": float(np.sort(G)[-max(1, int(round(0.05 * n))):].mean()),
        "mean_J": float(J.mean()),
        "se_J": float(J.std(ddof=1) / math.sqrt(n)),
        "mean_tau": float(tau.mean()),
        "max_mass_balance_error": float(np.max(np.abs(mbe))),
        "active_wells": active,
        "sum_q": float(np.sum(q)),
        "wall_s": time.time() - t0,
        "G": [float(x) for x in G],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path,
                    help="finished run dir holding run_config.json + policy.json")
    ap.add_argument("--m-test", type=int, default=512)
    ap.add_argument("--seed0", type=int, default=600000,
                    help="first held-out seed (must be disjoint from training)")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch intra-op threads (0 = leave torch alone)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip the do-nothing baseline")
    args = ap.parse_args()

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    cfg, q, wells = load_run(args.run)
    grid, aquifer, kl, fwd, cost = build(cfg, wells, args.dtype, args.device)
    print(f"[certify] {args.run.name}: {grid.nx}x{grid.ny}x{grid.nz} "
          f"n_kl={kl.n_kl} m_test={args.m_test} seeds {args.seed0}.."
          f"{args.seed0 + args.m_test - 1}", flush=True)

    seeds = np.arange(args.seed0, args.seed0 + args.m_test, dtype=int)
    res = {"run": str(args.run), "grid": [grid.nx, grid.ny, grid.nz],
           "n_kl": int(kl.n_kl), "retained_variance": float(kl.retained),
           "dtype": args.dtype, "device": args.device,
           "seed0": int(args.seed0), "policy": score(
               grid, aquifer, kl, fwd, cost, wells, q, seeds, args.dtype,
               args.device, chunk=args.chunk, q_tag="policy")}
    print(f"[certify] policy: rel {res['policy']['reliability']:.4f} "
          f"({res['policy']['hits']}/{args.m_test}) "
          f"Wilson [{res['policy']['wilson95'][0]:.4f}, "
          f"{res['policy']['wilson95'][1]:.4f}] "
          f"{res['policy']['wall_s']:.0f}s", flush=True)

    if not args.no_baseline:
        zero = np.zeros_like(q)
        res["no_pump"] = score(grid, aquifer, kl, fwd, cost, wells, zero, seeds,
                               args.dtype, args.device, chunk=args.chunk,
                               q_tag="no_pump")
        print(f"[certify] no pump: rel {res['no_pump']['reliability']:.4f} "
              f"mean J {res['no_pump']['mean_J']:.0f} "
              f"({res['no_pump']['wall_s']:.0f}s)", flush=True)

    out = args.out or (ROOT / "out3d_colab" / "certify" /
                       f"{args.run.name}_s{args.seed0}_m{args.m_test}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[certify] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
