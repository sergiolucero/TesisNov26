"""PHA / two-stage sweep: does the recourse value depend on how late you look?

``SCRIPTS/pha_smoke.py`` answers "what is VSS at one setting".  This answers the
follow-up question -- the one an operator asks -- namely *when* the observation
has to happen for adaptation to be worth anything, and whether the answer
survives the sample size and the confidence level.

For every configuration we solve the same two problems from the same archive:

* the here-and-now (EEV) design: direct compass search on the penalised SAA
  objective, evaluated with ``q2 = q1``;
* the adaptive (RP) design: :func:`stoch.pha.solve_two_stage_coupled`, the
  coupled block-coordinate reference, which contains ``q2 = q1`` in its search
  space and therefore cannot be worse;
* the wait-and-see (WS) value: per-scenario perfect information.

``VSS = EEV - RP`` and ``EVPI = RP - WS`` are differences of the same penalised
objective, so they are comparable, and the reliability of both designs is
reported next to them because a penalised objective hides how much of the gain
is cost and how much is violation.

Results go to ``out3d_colab/pha_sweep/<tag>.json`` plus a summary table printed
at the end (and written to ``summary.txt``).

    python SCRIPTS/pha_sweep.py                  # the default five configurations
    python SCRIPTS/pha_sweep.py --configs 0.2,0.5 --n-scen 5 --alpha 0.05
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
sys.path.insert(0, str(ROOT / "SCRIPTS"))

import pha_smoke  # noqa: E402
from stoch.objective import CostConfig  # noqa: E402
from stoch.optimize import SAAProblem, pattern_search  # noqa: E402
from stoch.pha import vss_evpi  # noqa: E402
from stoch.recourse import TwoStageProblem  # noqa: E402
from stoch.saa import evaluate_archive  # noqa: E402
from stoch.objective import cvar_and_weights  # noqa: E402

Q_MAX, Q_MAX_TOTAL = 50.0, 200.0

# (M, alpha, t_obs_frac) -- the default sweep: when you look, how much you
# believe, and how many scenarios you can afford.
DEFAULT = [
    (5, 0.05, 0.2),
    (5, 0.05, 0.4),
    (5, 0.05, 0.6),
    (5, 0.20, 0.4),
    (8, 0.05, 0.4),
]


def saa_f(archive, q, cost, alpha, rho_g):
    ev = evaluate_archive(archive, q, cost)
    cvar = cvar_and_weights(ev.G, alpha)[0]
    return float(ev.mean_J + rho_g * max(cvar, 0.0) ** 2), ev


def solve_config(n_scen, alpha, obs_frac, n_wells, nsteps, seed, rho_g,
                 sweeps, sub_eval):
    t0 = time.time()
    archive = pha_smoke.build(n_scen=n_scen, nsteps=nsteps, n_wells=n_wells,
                              seed0=seed)
    cost = CostConfig(rho_g=rho_g, alpha=alpha)
    nw = archive.well_xy.shape[0]
    prob = SAAProblem(archive, cost, q_max=Q_MAX, Q_max=Q_MAX_TOTAL,
                      alpha=alpha, rho_g=rho_g)
    direct = None
    for x0 in (np.zeros(nw), np.full(nw, 12.5), np.full(nw, 25.0)):
        r = pattern_search(prob, x0, tol=1e-2, max_evals=800)
        if direct is None or r.fun < direct.fun:
            direct = r
    f_here, ev_here = saa_f(archive, direct.q, cost, alpha, rho_g)

    ts = TwoStageProblem(archive, cost, t_obs_frac=obs_frac)
    res = vss_evpi(ts, direct.q, alpha=alpha, rho_g=rho_g, sweeps=sweeps,
                   sub_eval=sub_eval, perfect_eval=150)

    tag = f"M{n_scen}_a{alpha:g}_obs{obs_frac:g}"
    return tag, {
        "tag": tag,
        "n_scen": n_scen, "alpha": alpha, "obs_frac": obs_frac,
        "n_wells": int(nw), "nsteps": nsteps,
        "here_and_now_f": f_here,
        "here_and_now_q": direct.q.tolist(),
        "here_and_now_reliability": float(np.mean(ev_here.G <= 0.0)),
        "EEV": res["EEV"], "RP": res["RP"], "WS": res["WS"],
        "VSS": res["VSS"], "VSS_frac": res["VSS_frac"],
        "EVPI": res["EVPI"], "EVPI_frac": res["EVPI_frac"],
        "RP_reliability": res["RP_reliability"],
        "RP_cvar": res["RP_cvar"],
        "RP_q1": res["RP_q1"], "RP_q2_mean": res["RP_q2_mean"],
        "sum_q1": float(np.sum(res["RP_q1"])),
        "sum_q2_mean": float(np.sum(res["RP_q2_mean"])),
        "wall_s": time.time() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scen", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--obs", type=float, default=None,
                    help="comma list of observation fractions")
    ap.add_argument("--configs", default=None,
                    help="explicit 'n_scen:alpha:obs,...' list instead of the sweep")
    ap.add_argument("--n-wells", type=int, default=4)
    ap.add_argument("--nsteps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--rho-g", type=float, default=1e6)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--sub-eval", type=int, default=70)
    ap.add_argument("--outdir", default="out3d_colab/pha_sweep")
    args = ap.parse_args()

    if args.configs:
        configs = []
        for part in args.configs.split(","):
            if ":" in part:
                m, a, o = part.split(":")
                configs.append((int(m), float(a), float(o)))
            else:
                configs.append((args.n_scen, args.alpha, float(part)))
    elif args.obs:
        configs = [(args.n_scen, args.alpha, float(v))
                   for v in args.obs.split(",")]
    else:
        configs = list(DEFAULT)

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[sweep] {len(configs)} configurations -> {outdir}", flush=True)
    rows = []
    for m, a, obs in configs:
        print(f"\n[sweep] M={m} alpha={a:g} t_obs={obs:.0%}", flush=True)
        tag, row = solve_config(m, a, obs, args.n_wells, args.nsteps, args.seed,
                                args.rho_g, args.sweeps, args.sub_eval)
        (outdir / f"{tag}.json").write_text(json.dumps(row, indent=1),
                                            encoding="utf-8")
        rows.append(row)
        print(f"        EEV {row['EEV']:.1f} (rel {row['here_and_now_reliability']:.2f})"
              f"  RP {row['RP']:.1f} (rel {row['RP_reliability']:.2f})"
              f"  WS {row['WS']:.1f}", flush=True)
        print(f"        VSS {row['VSS']:+.1f} ({100*row['VSS_frac']:+.2f}%)"
              f"  EVPI {row['EVPI']:+.1f} ({100*row['EVPI_frac']:+.2f}%)"
              f"  {row['wall_s']:.0f}s", flush=True)

    head = (f"{'M':>3} {'alpha':>6} {'obs':>5} {'EEV':>10} {'RP':>10} {'WS':>10}"
            f" {'VSS':>9} {'VSS%':>7} {'EVPI':>9} {'rel_HN':>7} {'rel_RP':>7}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['n_scen']:>3} {r['alpha']:>6g} {r['obs_frac']:>5.0%}"
            f" {r['EEV']:>10.1f} {r['RP']:>10.1f} {r['WS']:>10.1f}"
            f" {r['VSS']:>+9.1f} {100*r['VSS_frac']:>6.2f}%"
            f" {r['EVPI']:>+9.1f} {r['here_and_now_reliability']:>7.2f}"
            f" {r['RP_reliability']:>7.2f}")
    table = "\n".join(lines)
    (outdir / "summary.txt").write_text(table + "\n", encoding="utf-8")
    print("\n" + table, flush=True)
    print(f"\n[sweep] wrote {outdir}/summary.txt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
