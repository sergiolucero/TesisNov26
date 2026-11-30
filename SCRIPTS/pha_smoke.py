#!/usr/bin/env python3
"""pha_smoke.py --- two-stage recourse, progressive hedging and VSS/EVPI on a
small 2D geometry.

This is the experiment behind the claim in the 3D chapter's
"why progressive hedging degenerates here" subsection: on a one-stage model the
decomposition has nothing to decompose, and it becomes substantive only with
second-stage recourse.  The script measures, in one run:

* **parity of the spliced two-stage transport** --- running ``q1 = q2`` in two
  segments must reproduce the single-segment objective and mass ledger;
* **one-stage PH parity** --- the direct-search optimum is a fixed point of the
  PH map, and PH started from the same zero start reaches the same design when
  it stays in the same basin (reported either way);
* **the recourse value** --- ``EEV`` (here-and-now, no adaptation), ``RP``
  (adaptive), ``WS`` (perfect information), hence ``VSS = EEV - RP`` and
  ``EVPI = RP - WS``.

Usage::

    python SCRIPTS/pha_smoke.py                 # 12x6, 5 scenarios, 20 steps
    python SCRIPTS/pha_smoke.py --n-scen 8 --nsteps 40 --obs-frac 0.4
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

from physics.fv2d import Aquifer, Grid                      # noqa: E402
from stoch.objective import CostConfig                       # noqa: E402
from stoch.optimize import SAAProblem, pattern_search        # noqa: E402
from stoch.pha import pha_one_stage, vss_evpi                # noqa: E402
from stoch.random_fields import KLExpansion, ScenarioGenerator  # noqa: E402
from stoch.recourse import TwoStageProblem                    # noqa: E402
from stoch.saa import Archive, ForwardConfig, evaluate_scenario  # noqa: E402
from stoch.wells import place_wells                           # noqa: E402


def build(nx=12, ny=6, lx=60.0, ly=30.0, n_scen=5, nsteps=20, n_wells=4,
          seed0=10):
    grid = Grid(nx, ny, lx, ly)
    kl = KLExpansion(grid, sigma=0.4, ell_x=15.0, ell_y=12.0, n_kl=0,
                     target_variance=0.95)
    gen = ScenarioGenerator(grid, kl)
    scen = [gen.sample(seed0 + i) for i in range(n_scen)]
    aq = Aquifer(K=scen[0].K, phi=0.3, R=1.0, b=10.0, alpha_l=5.0, alpha_t=0.5)
    fwd = ForwardConfig(
        dt=36.5, nsteps=nsteps, grad=1e-3,
        source_xy=(0.25 * lx, 0.5 * ly), source_q=20.0, source_c=100.0,
        source_days=50.0,
        compliance_xy=((0.8 * lx, 0.5 * ly),),
        obs_xy=((0.55 * lx, 0.5 * ly),),
        eps_well=1.0,
    )
    # wells over the plume footprint: a band covering the middle of the domain
    mask = np.zeros((ny, nx), dtype=bool)
    j0, j1 = max(ny // 4, 0), min(3 * ny // 4 + 1, ny)
    i0, i1 = max(nx // 6, 0), min(5 * nx // 6 + 1, nx)
    mask[j0:j1, i0:i1] = True
    layout = place_wells(grid, mask, n_wells=n_wells, method="hex", seed=0)
    archive = Archive(grid, aq, layout.wells, scen, fwd)
    return archive


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scen", type=int, default=5)
    ap.add_argument("--nsteps", type=int, default=20)
    ap.add_argument("--n-wells", type=int, default=4)
    ap.add_argument("--obs-frac", type=float, default=0.4)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--rho-g", type=float, default=1e6)
    ap.add_argument("--rho", type=float, default=1e3)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--json", default=None, help="write the numbers here")
    args = ap.parse_args()

    t0 = time.time()
    archive = build(n_scen=args.n_scen, nsteps=args.nsteps,
                    n_wells=args.n_wells, seed0=args.seed)
    cost = CostConfig(rho_g=args.rho_g, alpha=args.alpha)
    nw = archive.well_xy.shape[0]
    print(f"[pha] grid {archive.grid.nx}x{archive.grid.ny} = {archive.grid.n} cells, "
          f"{nw} wells, {args.n_scen} scenarios, nsteps {args.nsteps}, "
          f"dt {archive.fwd.dt}, T {archive.fwd.T:.0f} d, alpha {args.alpha}")

    out: dict = {"grid": [archive.grid.nx, archive.grid.ny],
                 "n_scen": args.n_scen, "nsteps": args.nsteps,
                 "n_wells": int(nw), "alpha": args.alpha, "rho_g": args.rho_g,
                 "obs_frac": args.obs_frac}

    # ---- 1. spliced two-stage transport parity --------------------------
    q = np.full(nw, 12.5)
    d_single = evaluate_scenario(archive, 0, q, cost)
    ts = TwoStageProblem(archive, cost, t_obs_frac=args.obs_frac)
    d_two = ts.evaluate_scenario(0, q, q)
    parity = {
        "J_single": float(d_single["J"]), "J_spliced": float(d_two["J"]),
        "rel_diff": float(abs(d_two["J"] - d_single["J"]) / abs(d_single["J"])),
        "dG": float(d_two["G"] - d_single["G"]),
        "ledger_single": float(d_single["mass_balance_error"]),
        "ledger_spliced": float(d_two["mass_balance_error"]),
    }
    out["parity"] = parity
    print(f"[pha] spliced-transport parity (q1 = q2): rel diff "
          f"{parity['rel_diff']:.1e}, dG {parity['dG']:.1e}, "
          f"ledger {parity['ledger_single']:.1e} / {parity['ledger_spliced']:.1e}")

    # ---- 2. one-stage PH vs the direct search ---------------------------
    prob = SAAProblem(archive, cost, q_max=50.0, Q_max=200.0,
                      alpha=args.alpha, rho_g=args.rho_g)
    direct = None
    for x0 in (np.zeros(nw), np.full(nw, 12.5), np.full(nw, 25.0)):
        r = pattern_search(prob, x0, tol=1e-2, max_evals=800)
        if direct is None or r.fun < direct.fun:
            direct = r
    pha1 = pha_one_stage(archive, cost, direct.q, q_max=50.0, Q_max=200.0,
                         alpha=args.alpha, rho=args.rho, n_iter=25)
    out["one_stage"] = {
        "direct_f": float(direct.fun), "direct_q": direct.q.tolist(),
        "pha_f": float(pha1.fun) if hasattr(pha1, "fun") else None,
        "pha_q": pha1.x.tolist(), "pha_iters": int(pha1.nit),
        "pha_spread": float(pha1.nonanticipated),
        "pha_cvar": float(pha1.extras["cvar"]),
        "pha_reliability": float(pha1.extras["reliability"]),
        "drift": float(np.max(np.abs(pha1.x - direct.q))),
    }
    o = out["one_stage"]
    print(f"[pha] direct search: meanJ {direct.fun:.1f} q={np.round(direct.q, 3)}")
    print(f"[pha] PH from the direct optimum: meanJ {o['pha_f']:.1f} "
          f"drift {o['drift']:.2f} m3/d, spread {o['pha_spread']:.1e}, "
          f"cvar {o['pha_cvar']:+.3f}, rel {o['pha_reliability']:.2f} "
          f"({o['pha_iters']} iters)")

    # ---- 3. two-stage: VSS and EVPI ------------------------------------
    res = vss_evpi(ts, direct.q, alpha=args.alpha, rho_g=args.rho_g,
                   sweeps=args.sweeps, perfect_eval=150)
    out["two_stage"] = {k: v for k, v in res.items() if k != "rp_result"}
    print(f"\n[pha] two-stage, observation at {args.obs_frac:.0%} of the horizon")
    print(f"       EEV here-and-now  f={res['EEV']:.1f}  mean J {res['EEV_mean_J']:.1f}"
          f"  rel {res['EEV_reliability']:.2f}")
    print(f"       RP  adaptive      f={res['RP']:.1f}  mean J {res['RP_mean_J']:.1f}"
          f"  rel {res['RP_reliability']:.2f}  cvar {res['RP_cvar']:+.4f}")
    print(f"       WS  perfect info  f={res['WS']:.1f}")
    print(f"       VSS = {res['VSS']:.1f}  ({100 * res['VSS_frac']:.1f}% of EEV)")
    print(f"       EVPI = {res['EVPI']:.1f} ({100 * res['EVPI_frac']:.1f}% of RP; "
          f"|EVPI| < 1% means wait-and-see is not resolvable here)")
    print(f"       q1 {np.round(res['RP_q1'], 2)}  -> mean q2 "
          f"{np.round(res['RP_q2_mean'], 2)}")

    out["wall_s"] = time.time() - t0
    print(f"\n[pha] {out['wall_s']:.0f}s")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"[pha] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
