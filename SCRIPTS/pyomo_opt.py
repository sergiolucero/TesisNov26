#!/usr/bin/env python3
"""pyomo_opt.py -- solve the well-rate design with Pyomo + HiGHS, and compare
the cost of that decision with the compass pattern search.

The pattern search in ``full3D_colab_run.py`` treats the simulator as a black box
and pays one full SAA evaluation per candidate: on the paper grid that is ~20 s
each and four hundred of them.  This script makes a different trade.  It spends
``n_wells + 1`` evaluations to measure a *linear response* of the compliance
trace (and the residual mass) to each well rate, then solves the resulting linear
program with Pyomo/HiGHS in milliseconds:

    min  mean_m [ c_e T sum_i q_i + c_w dt sum_{t,i} C_well[m,t,i] q_i + J_res_m ]
    s.t. z_m      >= C_0[m,t] + sum_i s[m,t,i] (q_i - q0_i) - c_reg     (window)
         eta + (1/(alpha M)) sum_m u_m <= slack
         u_m      >= z_m - eta,  u_m >= 0,  slack >= 0
         sum_i q_i <= Q_max,  0 <= q_i <= q_max
         |q_i - q0_i| <= trust radius

The CVaR constraint is the Rockafellar--Uryasev form, in its own slack variable so
an infeasible surrogate returns a least-violation point instead of an error.  The
surrogate is only trusted inside a trust region, so the solve is repeated: solve,
evaluate the *true* model at the LP point, re-linearise there, solve again.

Because HiGHS proves the LP optimal, the answer cannot be a lattice artifact of a
step size -- which is the specific pathology of the compass search on this
problem (a four-well policy of exactly ``0.25*q_max`` on every well).

A mixed-integer variant (``--mip``) adds opening decisions
``q_i <= q_max y_i, y_i in {0,1}`` so the number of wells is chosen by the
optimiser rather than by the step lattice.

Usage (heavy: runs on a Colab runtime; `local_guard` refuses them here)::

    python SCRIPTS/pyomo_opt.py --grid quick --m-train 40 --iters 3
    python SCRIPTS/pyomo_opt.py --grid quick --mip --compass-evals 120

Locally only a reduced problem fits (see AGENTS.md, rule 0)::

    python SCRIPTS/pyomo_opt.py --grid quick --m-train 12 --m-test 64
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

import local_guard  # noqa: E402  (rule 0: heavy jobs never run locally)

try:
    import pyomo.environ as pyo
    from pyomo.contrib.appsi.solvers import Highs
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "pyomo (and highspy) are required: python -m pip install pyomo highspy\n"
        f"({exc})"
    )


def _tame_pyomo_getattr() -> bool:
    """Make pyomo's optional-dependency stubs raise ``AttributeError`` on dunders.

    ``pyomo.common.dependencies`` registers a ``ModuleUnavailable`` object for
    every optional dependency that is not installed (``pyutilib`` here).  Its
    ``__getattr__`` raises :class:`DeferredImportError` for *any* attribute it
    does not recognise, including dunders.  Python's own introspection then
    explodes process-wide: ``unittest``'s ``assertWarns`` does
    ``getattr(mod, "__warningregistry__", None)`` over every entry in
    ``sys.modules``, and the whole test suite fails inside a pyomo stub.  Pyomo
    already special-cases Sphinx and dill for exactly this reason, so extend the
    same escape hatch and make the deferred proxies dunder-safe.
    """
    try:
        from pyomo.common import dependencies as deps
    except Exception:  # pragma: no cover - pyomo absent
        return False
    changed = False
    try:
        names = deps.ModuleUnavailable._getattr_raises_attributeerror
        for extra in ("__warningregistry__", "__path__", "__all__"):
            if extra not in names:
                names.add(extra)
                changed = True
    except Exception:  # pragma: no cover - pyomo internals moved
        pass
    try:
        cls = deps.DeferredImportModule
        original = cls.__getattr__
        if not getattr(original, "_tesis_tamed", False):
            def __getattr__(self, attr):
                if attr.startswith("__") and attr.endswith("__"):
                    raise AttributeError(attr)
                return original(self, attr)

            __getattr__._tesis_tamed = True
            cls.__getattr__ = __getattr__
            changed = True
    except Exception:  # pragma: no cover - pyomo internals moved
        pass
    return changed


_tame_pyomo_getattr()


# ---------------------------------------------------------------------------
# problem setup (same construction as run_torch, at reduced M)
# ---------------------------------------------------------------------------
def build(preset: str, m_train: int, m_test: int, dtype: str, device: str,
          n_wells: int | None = None, seed: int = 0,
          flow_chunk: int | None = None):
    """Build the problem.

    ``flow_chunk`` caps how many scenarios the steady flow solve handles at
    once.  It is exact (batching only) and it is the memory knob: at 128
    scenarios the ten unit-rate flow systems are solved for all of them at
    once, which is ~130 MB of Krylov workspace for nothing.
    """
    cfg = f3.build_config(preset, {})
    local_guard.guard(
        f"pyomo_opt/nlp3d build --grid {preset}",
        n_cells=int(cfg["nx"]) * int(cfg["ny"]) * int(cfg["nz"]),
        m_train=m_train, n_scen=m_test,
    )
    if n_wells is not None:
        cfg["n_wells"] = n_wells
    cfg = {**cfg, "m_train": m_train, "m_test": m_test,
           "seed_train": 1000, "seed_test": 500000}
    grid = f3.Grid3D(cfg["nx"], cfg["ny"], cfg["nz"], cfg["lx"], cfg["ly"], cfg["lz"])
    aquifer = f3.Aquifer3D(
        K=np.full((grid.nz, grid.ny, grid.nx), cfg["k0"]),
        kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
        alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"],
        alpha_tv=cfg["alpha_tv"], decay=cfg["decay"])
    kl = f3.KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
                 n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
                 target_variance=cfg["target_variance"],
                 n_kl_cap=cfg["n_kl_cap"])
    fwd = f3.ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
        source_xyz=tuple(cfg["source_xyz"]), source_q=cfg["source_q"],
        source_c=cfg["source_c"], source_days=cfg["source_days"],
        history_years=cfg["history_years"],
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]], eps_well=cfg["eps_well"])
    cost = f3.CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"], window_start=cfg["window_start"],
        h_min=cfg["h_min"], eps_time=cfg["eps_time"], alpha=cfg["alpha"],
        alpha_h=cfg["alpha_h"])

    # wells from the mean no-pumping plume, exactly as run_torch does
    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    z_top, z_bot = z_mid + half, z_mid - half
    dummy = np.array([[grid.lx / 2, grid.ly / 2, z_top, z_bot]])
    design = f3.TorchArchive3D(grid, aquifer, dummy,
                               f3.sample_scenarios(grid, kl, [9000 + k for k
                                                              in range(5)]),
                               fwd, device=device, dtype=dtype, label="design",
                               flow_chunk=flow_chunk or cfg.get("flow_chunk"))
    C = (design.C0.detach().cpu().numpy() if fwd.history_years > 0
         else design.transport(np.zeros((1, 1))).C_final[0].detach().cpu().numpy())
    C2d = C.mean(axis=0).reshape(grid.nz, grid.ny, grid.nx).mean(axis=0)
    mask = C2d >= 0.05 * float(C2d.max())
    plume_xy = np.column_stack([
        grid.x0 + (np.nonzero(mask)[1] + 0.5) * grid.dx,
        grid.y0 + (np.nonzero(mask)[0] + 0.5) * grid.dy])
    wells = f3.place_wells_3d(grid, plume_xy, cfg["n_wells"], z_top, z_bot,
                              seed=seed)
    train = f3.TorchArchive3D(
        grid, aquifer, wells,
        f3.sample_scenarios(grid, kl, [cfg["seed_train"] + i for i in range(m_train)]),
        fwd, device=device, dtype=dtype, label="train",
        flow_chunk=flow_chunk or cfg.get("flow_chunk"))
    test = f3.TorchArchive3D(
        grid, aquifer, wells,
        f3.sample_scenarios(grid, kl, [cfg["seed_test"] + i for i in range(m_test)]),
        fwd, device=device, dtype=dtype, label="test",
        flow_chunk=flow_chunk or cfg.get("flow_chunk"))
    problem = f3.SAAProblemTorch3D(
        train, cost, q_max=cfg["q_max"], Q_max=cfg["Q_max"], alpha=cfg["alpha"],
        alpha_h=cfg["alpha_h"], rho_g=cfg["rho_g"], rho_h=cfg["rho_h"])
    print(f"grid {grid.nx}x{grid.ny}x{grid.nz}={grid.n}  n_kl={kl.n_kl}  "
          f"wells={wells.shape[0]}  M_train={m_train} M_test={m_test}  "
          f"alpha={cfg['alpha']} (alpha*M={cfg['alpha'] * m_train:g})", flush=True)
    print("wells (x,y):", np.round(wells[:, :2], 1).tolist(), flush=True)
    return cfg, grid, wells, train, test, cost, problem


# ---------------------------------------------------------------------------
# measurement: one simulator call -> the arrays the surrogate needs
# ---------------------------------------------------------------------------
class Probe:
    """Counts simulator evaluations and snapshots the response arrays."""

    def __init__(self, archive, cost, alpha):
        self.archive = archive
        self.cost = cost
        self.alpha = alpha
        self.evals = 0
        self.t_eval = 0.0

    def snapshot(self, q) -> dict:
        t0 = time.time()
        ev = self.archive.evaluate(np.asarray(q, dtype=float), self.cost)
        self.evals += 1
        self.t_eval += time.time() - t0
        nt = len(ev.details[0]["C_comp"])
        i0 = int(nt * self.cost.window_start)
        return {
            "q": np.asarray(q, dtype=float),
            "C": np.stack([d["C_comp"] for d in ev.details])[:, i0:, :],  # (M,nt,nc)
            "W": np.stack([d["C_well"] for d in ev.details]),             # (M,nt,nw)
            "res": np.array([d["J_res"] for d in ev.details]),
            "treat": np.array([d["J_treat"] for d in ev.details]),
            "J": ev.J,
            "G": ev.G,
            "mean_J": float(ev.J.mean()),
            "cvar": cvar(ev.G, self.alpha),
            "rel": float((np.asarray(ev.G) <= 0).mean()),
        }

    def linearise(self, base: dict, h: float) -> dict:
        """Response of the compliance trace and residual to each well rate."""
        n = base["q"].size
        sC = np.zeros(base["C"].shape + (n,))
        sR = np.zeros((base["res"].size, n))
        for i in range(n):
            q = base["q"].copy()
            q[i] += h
            snap = self.snapshot(q)
            sC[..., i] = (snap["C"] - base["C"]) / h
            sR[:, i] = (snap["res"] - base["res"]) / h
        return {"sC": sC, "sR": sR}


def wilson(k: float, n: int, z: float = 1.959963984540054):
    """Wilson score interval, same constant as certify_policy/certify_gpu."""
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def cvar(v, alpha):
    """Empirical CVaR of the worst ``alpha`` fraction (1-D, same rule as the model)."""
    v = np.sort(np.asarray(v, dtype=float))[::-1]
    aM = alpha * v.size
    k = int(np.floor(aM))
    if k <= 0:
        return float(v[0])
    if k >= v.size:
        return float(v.mean())
    return float((v[:k].sum() + (aM - k) * v[k]) / aM)


# ---------------------------------------------------------------------------
# the Pyomo model
# ---------------------------------------------------------------------------
def solve_surrogate(base, lin, cost, dt, T, q_max, Q_max, alpha, tr, mip=False,
                    penalty=1e6, margin=0.25, c_w_eff=None, fixed_cost=0.0):
    """Build and solve the LP (or MILP) over the surrogate; return q and info."""
    M, nt, nc = base["C"].shape
    n = base["q"].size
    q0 = base["q"]
    m = pyo.ConcreteModel()
    lo = np.maximum(0.0, q0 - tr)
    hi = np.minimum(q_max, q0 + tr)
    m.q = pyo.Var(range(n), bounds=lambda _m, i: (float(lo[i]), float(hi[i])))
    m.z = pyo.Var(range(M))
    m.u = pyo.Var(range(M), bounds=(0, None))
    m.eta = pyo.Var()
    m.slack = pyo.Var(bounds=(0, None))
    if mip:
        m.y = pyo.Var(range(n), within=pyo.Binary)
        m.open = pyo.Constraint(range(n),
                                rule=lambda mm, i: mm.q[i] <= q_max * mm.y[i])

    m.cap = pyo.Constraint(expr=sum(m.q[i] for i in range(n)) <= Q_max)

    def _viol(mm, s, t, c):
        # z_s >= C_s(t,c) - creg, linearised about q0
        return mm.z[s] >= (float(base["C"][s, t, c] - cost.creg)
                           + sum(float(lin["sC"][s, t, c, i]) * (mm.q[i] - q0[i])
                                 for i in range(n)))

    m.viol = pyo.Constraint(range(M), range(nt), range(nc), rule=_viol)
    m.tail = pyo.Constraint(range(M),
                            rule=lambda mm, s: mm.u[s] >= mm.z[s] - mm.eta)
    # the margin is the price of a linear surrogate: the LP must predict
    # compliance with room to spare, because its slopes are measured at q0
    m.cvar = pyo.Constraint(
        expr=m.eta + sum(m.u[s] for s in range(M)) / (alpha * M)
        <= m.slack - margin)

    def _treat(mm):
        # c_w dt sum_{t,i} C_well[m,t,i] q_i, with C_well frozen at q0
        tot = 0
        cw = cost.c_w if c_w_eff is None else c_w_eff
        for s in range(M):
            tot += (cw * dt
                    * sum(float(base["W"][s, t, i]) * mm.q[i]
                          for t in range(base["W"].shape[1]) for i in range(n)))
        return tot / M

    def _resid(mm):
        return sum(float(base["res"][s])
                   + sum(float(lin["sR"][s, i]) * (mm.q[i] - q0[i])
                         for i in range(n))
                   for s in range(M)) / M

    m.pump = pyo.Expression(expr=cost.c_e * sum(m.q[i] for i in range(n)) * T)
    # A fixed charge per open well is the decision the compass search cannot
    # express at all: it only ever sees the continuous rates.
    open_cost = (fixed_cost * sum(m.y[i] for i in range(n))
                 if (mip and fixed_cost) else 0)
    m.obj = pyo.Objective(expr=m.pump + _treat(m) + _resid(m) + penalty * m.slack
                          + open_cost, sense=pyo.minimize)
    opt = Highs()
    res = opt.solve(m)
    info = {
        "status": str(res.termination_condition),
        "pred_slack": float(pyo.value(m.slack)),
        "pred_cvar_surrogate": None,
        "pred_obj": float(pyo.value(m.obj)),
        "pred_model_cost": float(pyo.value(m.pump + _treat(m) + _resid(m))),
        "active": int(sum(1 for i in range(n) if pyo.value(m.q[i]) > 1e-6)),
    }
    q = np.array([pyo.value(m.q[i]) for i in range(n)])
    return q, info


def polish(probe, problem, q, alpha, evals_cap=10, log=print):
    """Scale an over-pumped LP answer down to the compliance boundary.

    The linear surrogate over-estimates how much pumping compliance needs (its
    slopes are measured at rest), so the LP's answer is usually *more* pumping
    than necessary and therefore more expensive.  Total rate is one dimensional
    and the true CVaR is monotone in it, so a short scan-and-bisect on the scale
    factor finds the cheapest compliant point on that ray for a few evaluations.
    """
    if q.sum() <= 0:
        return None, None, 0
    used = 0

    def at(lam):
        nonlocal used
        used += 1
        return probe.snapshot(lam * q)

    top = at(1.0)
    if top["cvar"] > 0:
        return None, None, used       # already violating: nothing to scale down
    best_snap, best_lam, upper, lower = top, 1.0, 1.0, None
    for lam in (0.8, 0.6, 0.4, 0.2):
        if used >= evals_cap:
            break
        snap = at(lam)
        if snap["cvar"] <= 0:
            best_snap, best_lam, upper = snap, lam, lam
        else:
            lower = lam
            break
    if lower is not None:             # tighten the bracket
        while used < evals_cap:
            mid = 0.5 * (lower + upper)
            snap = at(mid)
            if snap["cvar"] <= 0:
                best_snap, best_lam, upper = snap, mid, mid
            else:
                lower = mid
            if upper - lower < 0.02:
                break
    return best_snap["q"], best_snap, used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", default="quick", help="preset name (quick, full, paper)")
    ap.add_argument("--m-train", type=int, default=40)
    ap.add_argument("--m-test", type=int, default=128)
    ap.add_argument("--n-wells", type=int, default=None)
    ap.add_argument("--flow-chunk", type=int, default=None,
                    help="scenarios per steady-flow solve (batching only, exact)")
    ap.add_argument("--iters", type=int, default=3, help="trust-region iterations")
    ap.add_argument("--tr", type=float, default=5.0,
                    help="initial trust radius, m3/d (the compliance response is "
                         "not monotone, so start small)")
    ap.add_argument("--tr-max", type=float, default=25.0,
                    help="largest trust radius a validated step may buy")
    ap.add_argument("--h", type=float, default=12.5, help="sensitivity step, m3/d")
    ap.add_argument("--mip", action="store_true", help="add open/shut binaries")
    ap.add_argument("--fixed-cost", type=float, default=0.0,
                    help="cost of installing one well (MIP only)")
    ap.add_argument("--center0", type=float, default=0.0,
                    help="uniform rate to linearise about (0 = at rest)")
    ap.add_argument("--margin", type=float, default=0.25,
                    help="surrogate compliance safety margin, mg/L")
    ap.add_argument("--penalty", type=float, default=1e6,
                    help="cost of one unit of CVaR violation in the surrogate")
    ap.add_argument("--polish", action="store_true",
                    help="bisect a scale factor on the LP answer to remove "
                         "surrogate over-pumping")
    ap.add_argument("--compass-evals", type=int, default=0,
                    help="also run the compass search with this evaluation budget")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="out3d_colab/pyomo_opt.json")
    args = ap.parse_args()

    cfg, grid, wells, train, test, cost, problem = build(
        args.grid, args.m_train, args.m_test, args.dtype, args.device,
        args.n_wells, flow_chunk=args.flow_chunk)
    n = wells.shape[0]
    T = float(cfg["dt"]) * int(cfg["nsteps"])
    probe = Probe(train, cost, cfg["alpha"])

    print("\n== 1. compass search (baseline) ==", flush=True)
    t0 = time.time()
    if args.compass_evals > 0:
        q_c, f_c, nit_c, _ = f3.pattern_search(
            problem, np.zeros(n), max_evals=args.compass_evals)
        evals_c = problem.n_eval
        wall_c = time.time() - t0
        snap_c = probe.snapshot(q_c)
        print(f"  compass: f={f_c:.6g} q={np.round(q_c, 3).tolist()}\n"
              f"    {evals_c} evals, {wall_c:.0f}s, nit={nit_c}, "
              f"mean_J={snap_c['mean_J']:.1f}, CVaR_G={snap_c['cvar']:+.3f}, "
              f"rel={snap_c['rel']:.3f}", flush=True)
    else:
        q_c = evals_c = wall_c = None
        print("  (skipped: --compass-evals 0)", flush=True)

    print(f"\n== 2. Pyomo/HiGHS on a linear response "
          f"({'MILP' if args.mip else 'LP'}) ==", flush=True)
    q0 = (np.zeros(n) if args.center0 <= 0
          else np.full(n, float(args.center0)))
    tr = args.tr
    margin = args.margin
    best = None
    center = probe.snapshot(q0)
    f_center = float(problem.objective(q0))
    c_w_eff = None
    lin = probe.linearise(center, args.h)
    print(f"  linearised at q0={np.round(q0, 2).tolist()} "
          f"({probe.evals} evaluations so far)", flush=True)
    for k in range(1, args.iters + 1):
        q_lp, info = solve_surrogate(
            center, lin, cost, float(cfg["dt"]), T, cfg["q_max"], cfg["Q_max"],
            cfg["alpha"], tr, mip=args.mip, penalty=args.penalty, margin=margin,
            c_w_eff=c_w_eff, fixed_cost=args.fixed_cost)
        f_true = float(problem.objective(q_lp))
        snap = probe.snapshot(q_lp)   # one evaluation: refines the intercept
        print(f"  it {k}: tr={tr:5.2f} margin={margin:.2f} "
              f"q={np.round(q_lp, 2).tolist()} ({info['active']} open)", flush=True)
        print(f"         surrogate: cost {info['pred_model_cost']:.1f} "
              f"slack {info['pred_slack']:.3f} | true: CVaR_G "
              f"{snap['cvar']:+.3f} rel {snap['rel']:.3f} f {f_true:.6g}",
              flush=True)
        if best is None or f_true < best[0]:
            best = (f_true, q_lp.copy(), snap, info)
        # Slopes are local: moving the centre invalidates them, so pay for fresh
        # ones whenever the point is accepted (n+1 evaluations, standard SQP with
        # finite-difference gradients).
        bias = (-margin) - snap["cvar"]
        pred_ok = (bias > -0.5)  # the LP's compliance prediction held up
        # treatment-cost bias: the LP prices mass removal with the well
        # concentrations measured at the centre, but pumping pulls more mass into
        # the wells, so it under-prices high rates.  Measure the ratio and feed it
        # back as a scaled coefficient (a secant correction, no extra evaluations).
        pred_treat = float(np.mean(
            [cost.c_w * float(cfg["dt"])
             * sum(float(center["W"][s, t, i]) * q_lp[i]
                   for t in range(center["W"].shape[1]) for i in range(n))
             for s in range(center["C"].shape[0])]))
        if pred_treat > 1e-9:
            ratio = float(np.mean(snap["treat"])) / pred_treat
            c_w_eff = float(np.clip(cost.c_w * ratio, 0.5 * cost.c_w,
                                    3.0 * cost.c_w))
            print(f"         treatment priced {ratio:.3f}x (c_w_eff "
                  f"{c_w_eff:.2f})", flush=True)
        if f_true < f_center - 1e-9:
            center, f_center = snap, f_true
            lin = probe.linearise(center, args.h)
            # a validated step buys a larger reach next time; a bad one shrinks it
            tr = min(tr * (1.5 if pred_ok else 0.5), args.tr_max)
        else:
            tr = max(tr * 0.5, 2.0)
        margin = float(np.clip(margin + 0.5 * bias + 0.10, 0.10, 1.5))
        if tr <= 2.0:
            print("         trust region exhausted: stopping", flush=True)
            break
    if args.polish and best is not None:
        q_pol, snap_pol, used = polish(probe, problem, best[0] and best[1],
                                       cfg["alpha"])
        if q_pol is not None:
            f_pol = float(problem.objective(q_pol))
            print(f"  polish: scaled by {q_pol.sum() / max(best[1].sum(), 1e-9):.2f}"
                  f" -> q={np.round(q_pol, 2).tolist()} CVaR_G "
                  f"{snap_pol['cvar']:+.3f} f {f_pol:.6g} ({used} evals)",
                  flush=True)
            if f_pol < best[0]:
                best = (f_pol, q_pol.copy(), snap_pol, info_p)
    wall_p = time.time() - t0
    f_p, q_p, snap_p, info_p = best
    print(f"  pyomo: f={f_p:.6g} q={np.round(q_p, 3).tolist()}\n"
          f"    {probe.evals} evals ({wall_p:.0f}s incl. LP solves; "
          f"{probe.t_eval:.0f}s in the simulator), "
          f"mean_J={snap_p['mean_J']:.1f}, CVaR_G={snap_p['cvar']:+.3f}, "
          f"rel={snap_p['rel']:.3f}", flush=True)

    print("\n== 3. the two policies on the held-out ensemble ==", flush=True)

    def score(q, name):
        ev = test.evaluate(q, cost)
        G = np.asarray(ev.G)
        rel = float((G <= 0).mean())
        lo, hi = wilson(float((G <= 0).sum()), int(G.size))
        print(f"  {name:9s} q={np.round(q, 2).tolist()} sum={q.sum():6.2f} "
              f"| test mean_J {ev.J.mean():9.1f} test rel {rel:.4f} "
              f"[{lo:.3f}, {hi:.3f}] min_G {G.min():+.3f}", flush=True)
        return {"q": q.tolist(), "sum_q": float(q.sum()),
                "mean_J": float(ev.J.mean()), "rel": rel,
                "wilson": [float(lo), float(hi)]}

    table = {"pyomo": score(q_p, "pyomo")}
    if q_c is not None:
        table["compass"] = score(q_c, "compass")
    table["no_pump"] = score(np.zeros(n), "no-pump")

    print("\n== 4. efficiency ==", flush=True)
    print(f"  simulator evaluations: pyomo {probe.evals}, "
          f"compass {evals_c}", flush=True)
    if q_c is not None:
        print(f"  wall clock: pyomo {wall_p:.0f}s, compass {wall_c:.0f}s "
              f"({wall_c / max(wall_p, 1e-9):.1f}x)", flush=True)
        gap = (f_p - f_c) / abs(f_c)
        print(f"  penalized f: pyomo {f_p:.6g} vs compass {f_c:.6g} "
              f"({gap:+.2%})", flush=True)

    out = {"grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n": grid.n},
           "m_train": args.m_train, "m_test": args.m_test,
           "mip": bool(args.mip), "alpha": cfg["alpha"],
           "wells": wells.tolist(), "policies": table,
           "pyomo": {"f_true": f_p, "evals": probe.evals,
                     "sim_seconds": probe.t_eval, "wall_s": wall_p,
                     "iters": args.iters, "info": info_p},
           "compass": (None if q_c is None else
                       {"f": float(f_c), "evals": int(evals_c),
                        "wall_s": wall_c, "nit": int(nit_c)})}
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
