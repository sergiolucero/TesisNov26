#!/usr/bin/env python3
"""four_well_why.py -- why does the paper-preset optimum split pumping equally?

The four-well policy of ``run_paper_local`` is ``q* = 12.5 m3/d`` on four wells and
zero on the other five.  ``12.5`` is not a physical constant: it is exactly
``0.25 * q_max``, i.e. the compass search's initial step, and that run stopped
after two sweeps (``nit=2``, ~23 evaluations per start) because the numpy path
needed 19.5 s per evaluation and the wall-clock budget clamped the search.  This
script checks what that means, on the same grid, wells and training seeds:

  1. per-well concentration and the marginal cost of one step, at the reference
     point -- which wells actually pay, and by how much;
  2. asymmetric splits with the *same* total pumping, and other totals;
  3. a fine compass search restarted from the four-well point -- does the
     solution survive refinement, or does it walk to the one-well basin?

Usage::

    python SCRIPTS/four_well_why.py --m-train 64 --sweeps 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import full3D_colab_run as f3  # noqa: E402

REF = "out3d_colab/run_paper_local"


def load(run_dir: Path):
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    policy = json.loads((run_dir / "policy.json").read_text(encoding="utf-8"))
    wells = np.asarray(policy["wells"], dtype=float)
    return cfg, wells, np.asarray(policy["q"], dtype=float)


def build(cfg, wells, m_train, dtype, device, label):
    grid = f3.Grid3D(cfg["nx"], cfg["ny"], cfg["nz"], cfg["lx"], cfg["ly"], cfg["lz"])
    aquifer = f3.Aquifer3D(
        K=np.full((cfg["nz"], cfg["ny"], cfg["nx"]), cfg["k0"]),
        kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
        alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"],
        alpha_tv=cfg["alpha_tv"], decay=cfg.get("decay", 0.0))
    kl = f3.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
                 n_kl=cfg.get("n_kl", 0), k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
                 target_variance=cfg.get("target_variance", 0.95),
                 n_kl_cap=cfg.get("n_kl_cap", 16384))
    fwd = f3.ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg.get("grad", 1e-3),
        source_xyz=tuple(cfg["source_xyz"]), source_q=cfg["source_q"],
        source_c=cfg["source_c"], source_days=cfg["source_days"],
        history_years=cfg.get("history_years", 0.0),
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]],
        eps_well=cfg.get("eps_well", 1.5))
    cost = f3.CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"],
        window_start=cfg["window_start"], h_min=cfg["h_min"],
        eps_time=cfg["eps_time"], alpha=cfg["alpha"], alpha_h=cfg["alpha_h"])
    scen = f3.sample_scenarios(grid, kl,
                               [cfg["seed_train"] + i for i in range(m_train)])
    t0 = time.time()
    archive = f3.TorchArchive3D(grid, aquifer, wells, scen, fwd, device=device,
                                dtype=dtype, label=label,
                                flow_chunk=cfg.get("flow_chunk"))
    print(f"[{label}] M={m_train} n_kl={kl.n_kl} archive {time.time() - t0:.1f}s",
          flush=True)
    problem = f3.SAAProblemTorch3D(
        archive, cost, q_max=cfg["q_max"], Q_max=cfg["Q_max"],
        alpha=cfg["alpha"], alpha_h=cfg["alpha_h"], rho_g=cfg["rho_g"],
        rho_h=cfg["rho_h"])
    return grid, archive, cost, problem


def cvar(v, alpha):
    """Empirical CVaR of the worst ``alpha`` fraction, same convention as
    ``cvar_batch3d`` but for a 1-D array."""
    v = np.sort(np.asarray(v, dtype=float))[::-1]
    aM = alpha * v.size
    k = int(np.floor(aM))
    if k <= 0:
        return float(v[0])
    if k >= v.size:
        return float(v.mean())
    return float((v[:k].sum() + (aM - k) * v[k]) / aM)


def show(name, problem, q):
    t0 = time.time()
    ev = problem.archive.evaluate(np.asarray(q, dtype=float), problem.cost)
    f = float(problem.objective(q))
    J = float(ev.J.mean())
    G = cvar(ev.G, problem.alpha)
    rel = float((np.asarray(ev.G) <= 0).mean())
    parts = {k: float(np.mean([d[k] for d in ev.details]))
             for k in ("J_pump", "J_treat", "J_res", "J_time")}
    print(f"{name:22s} q={np.round(q, 2).tolist()} sum={sum(q):6.2f} "
          f"| J {J:9.1f} (pump {parts['J_pump']:7.0f} treat {parts['J_treat']:8.0f} "
          f"res {parts['J_res']:6.0f}) rel {rel:.3f} CVaR_G {G:+.3f} | f {f:10.4g}"
          f"  {time.time() - t0:.1f}s", flush=True)
    return f, J, rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=REF)
    ap.add_argument("--m-train", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sweeps", type=int, default=6, help="fine-search sweeps")
    ap.add_argument("--step", type=float, default=6.25, help="fine-search step")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()

    run_dir = ROOT / args.run
    cfg, wells, q_ref = load(run_dir)
    n = len(q_ref)
    print(f"loaded {args.run}: q*={np.round(q_ref, 3).tolist()} "
          f"(sum {q_ref.sum():.2f})", flush=True)
    print("well layout (x, y):", np.round(wells[:, :2], 1).tolist(), flush=True)
    _, _, _, problem = build(cfg, wells, args.m_train, args.dtype, args.device, "why")
    cost = problem.cost

    print("\n== 1. where the money goes at the reference point ==", flush=True)
    ev = problem.archive.evaluate(q_ref, cost)
    # details carry the per-time-step well concentration for each scenario;
    # average over steps then scenarios to get one number per well
    Cw = np.mean([d["C_well"].mean(axis=0) for d in ev.details], axis=0)
    print("  mean well concentration at q*:",
          np.round(Cw, 4).tolist(), flush=True)
    print("  peak compliance concentration:",
          f"{max(d['C_comp'].max() for d in ev.details):.4g}", flush=True)
    show("reference", problem, q_ref)
    base_f = float(problem.objective(q_ref))
    marg = []
    for i in range(n):
        if q_ref[i] > 0:
            continue
        cand = q_ref.copy()
        cand[i] = args.step
        f_i = float(problem.objective(cand))
        marg.append((i, cand.sum(), f_i - base_f))
    print("  marginal f of one step from zero, well by well "
          f"(step {args.step}):", flush=True)
    for i, tot, d in sorted(marg, key=lambda t: t[2]):
        print(f"    well {i} (+{args.step:5.2f}): sum {tot:6.2f}  df {d:+.4g}", flush=True)

    print("\n== 2. symmetric vs asymmetric, same total ==", flush=True)
    tot = float(q_ref.sum())
    plan = [
        ("reference 12.5x4", q_ref.copy()),
        ("one well 50", np.array([50.0, 0, 0, 0, 0, 0, 0, 0, 0])),
        ("one well 25", np.array([25.0, 0, 0, 0, 0, 0, 0, 0, 0])),
        ("2 x 25", np.array([25.0, 25.0, 0, 0, 0, 0, 0, 0, 0])),
        ("25 + 12.5 + 12.5", np.array([25.0, 12.5, 12.5, 0, 0, 0, 0, 0, 0])),
        ("3 x 16.667", np.array([50 / 3, 50 / 3, 50 / 3, 0, 0, 0, 0, 0, 0])),
        ("2 x 12.5", np.array([12.5, 12.5, 0, 0, 0, 0, 0, 0, 0])),
        ("5 x 10", np.array([10.0] * 5 + [0.0] * 4)),
        ("9 x 5.556", np.full(9, tot / 9)),
        ("mirror set", np.array([12.5, 12.5, 0, 0, 12.5, 0, 0, 12.5, 0])),
        # the southern boundary well (y=3.1 m) is where the plume is; the
        # one-well basin puts everything there
        ("25 on y=3 well", np.array([0, 0, 0, 0, 0, 0, 0, 25.0, 0])),
        ("24.96 on y=3 well", np.array([0, 0, 0, 0, 0, 0, 0, 24.96, 0])),
        ("12.5 on y=3 well", np.array([0, 0, 0, 0, 0, 0, 0, 12.5, 0])),
        ("37.5 on y=3 well", np.array([0, 0, 0, 0, 0, 0, 0, 37.5, 0])),
        ("12.5 x4 + y=3", np.array([12.5, 12.5, 12.5, 12.5, 0, 0, 0, 12.5, 0])),
    ]
    for name, q in plan:
        show(name, problem, q)

    print("\n== 2b. fine search from the one-well basin (y=3 well) ==", flush=True)
    q1 = np.array([0, 0, 0, 0, 0, 0, 0, 24.96, 0], dtype=float)
    b1 = float(problem.objective(q1))
    s1 = args.step
    print(f"  start f={b1:.6g} at q={np.round(q1, 2).tolist()}", flush=True)
    for it in range(1, args.sweeps + 1):
        improved = False
        for i in range(n):
            for sgn in (1.0, -1.0):
                cand = f3.project_capacity(q1 + sgn * s1 * np.eye(n)[i],
                                           problem.q_max, problem.Q_max)
                fc = float(problem.objective(cand))
                if fc < b1 - 1e-9:
                    q1, b1, improved = cand, fc, True
        if not improved:
            s1 *= 0.5
            if s1 < args.tol:
                break
        print(f"  it={it} step={s1:6.3f} f={b1:10.6g} "
              f"q={np.round(q1, 3).tolist()} sum={q1.sum():5.2f}", flush=True)

    print(f"\n== 3. fine compass search from the four-well point "
          f"(step {args.step}, tol {args.tol}) ==", flush=True)
    q = q_ref.copy()
    best = float(problem.objective(q))
    step = args.step
    print(f"  start f={best:.6g} at q={np.round(q, 2).tolist()}", flush=True)
    for it in range(1, args.sweeps + 1):
        improved = False
        for i in range(n):
            for sgn in (1.0, -1.0):
                cand = f3.project_capacity(q + sgn * step * np.eye(n)[i],
                                           problem.q_max, problem.Q_max)
                fc = float(problem.objective(cand))
                if fc < best - 1e-9:
                    q, best, improved = cand, fc, True
        if not improved:
            step *= 0.5
            if step < args.tol:
                break
        print(f"  it={it} step={step:6.3f} f={best:10.6g} "
              f"q={np.round(q, 3).tolist()} sum={q.sum():5.2f} "
              f"active={int((q > 1e-9).sum())}", flush=True)
    print(f"\nrefined: f={best:.6g} ({best / base_f - 1:+.1%} vs reference) "
          f"q={np.round(q, 3).tolist()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
