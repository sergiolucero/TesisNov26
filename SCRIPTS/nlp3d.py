#!/usr/bin/env python3
"""nlp3d.py -- optimise the well rates with derivatives instead of a search.

``full3D_colab_run.py`` optimises the 3D SAA problem by compass pattern search:
no gradient, one full SAA evaluation per candidate, 200-800 evaluations on the
paper grids.  ``adjoint3d.py`` supplies an exact discrete-adjoint gradient for the
same objective at the price of about one extra forward simulation, independent of
the number of wells.  This script spends it.

With a gradient available the design problem becomes a small nonlinear program

    min_q  mean_m J_m(q) + rho_g max(CVaR_alpha(G_m(q)), 0)^2
    s.t.   0 <= q_i <= q_max,   sum_i q_i <= Q_max

and is solved by SLSQP (scipy), whose name is literally "sequential least squares
programming" and which is the gradient solver the 2D stack already uses
(``stoch/optimize.py: slsqp_adjoint``).  The comparison that matters is not
"which solver is nicer" but "how many forward simulations does the design cost",
so the script reports simulator counts, wall clock, the penalized objective, and
the held-out reliability of both answers.

Usage (heavy: runs on a Colab runtime; `local_guard` refuses them here)::

    python SCRIPTS/nlp3d.py --grid quick --m-train 40 --m-test 128
    python SCRIPTS/nlp3d.py --grid paper --m-train 40 --starts 3

Locally only a reduced problem fits (see AGENTS.md, rule 0)::

    python SCRIPTS/nlp3d.py --grid quick --m-train 12 --m-test 64 --starts 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

import adjoint3d as ad
import pyomo_opt as po

f3 = ad.f3
ROOT = Path(__file__).resolve().parent.parent


def score_on(archive, cost, q) -> dict:
    ev = archive.evaluate_many(torch.as_tensor(np.asarray(q), dtype=archive.dtype,
                                               device=archive.device), cost)
    J = ev.J.detach().cpu().numpy().ravel()
    G = ev.G.detach().cpu().numpy().ravel()
    hits = int((G <= 0).sum())
    lo, hi = ad.wilson(hits, len(G))
    return {"mean_J": float(J.mean()), "reliability": hits / len(G),
            "hits": hits, "n": int(len(G)), "wilson": [lo, hi],
            "cvar_G": float(ad.f3.cvar(G, cost.alpha))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default="quick")
    ap.add_argument("--m-train", type=int, default=40)
    ap.add_argument("--m-test", type=int, default=128)
    ap.add_argument("--n-wells", type=int, default=None)
    ap.add_argument("--starts", type=int, default=2,
                    help="multi-start count (zero, half capacity, then random)")
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--formulation", default="constrained",
                    choices=["constrained", "penalty"],
                    help="constrained: min mean cost s.t. CVaR_G <= 0; "
                         "penalty: min mean cost + rho_g max(CVaR_G,0)^2")
    ap.add_argument("--compass-evals", type=int, default=200,
                    help="compass baseline budget (0 to skip)")
    ap.add_argument("--q0", default=None,
                    help="explicit start, comma-separated m3/d per well; "
                         "replaces the built-in start set (useful when the "
                         "constraint is far from satisfied at q=0 and SLSQP "
                         "cannot find the feasible manifold)")
    ap.add_argument("--chunk", type=int, default=None,
                    help="scenario chunk for the adjoint (2-pass); the memory "
                         "knob that makes the paper grid fit in ~1 GB")
    ap.add_argument("--batch-chunk", type=int, default=None,
                    help="candidates per batched compass sweep (memory bound)")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="out3d_colab/nlp3d.json")
    args = ap.parse_args()

    t_build = time.time()
    cfg, grid, wells, train, test, cost, problem = po.build(
        args.grid, args.m_train, args.m_test, args.dtype, args.device,
        n_wells=args.n_wells)
    n_wells = wells.shape[0]
    nsteps = int(train.fwd.nsteps)
    rho_g = float(cfg["rho_g"])
    q_max, Q_max = float(cfg["q_max"]), float(cfg["Q_max"])
    print(f"problem ready in {time.time() - t_build:.1f}s "
          f"(rho_g={rho_g:g}, q_max={q_max:g}, Q_max={Q_max:g})", flush=True)

    counter = {"grad": 0, "t": 0.0}
    last = {"x": None, "cvar": 0.0, "grad_cvar": np.zeros(n_wells)}

    def evaluate(x):
        t0 = time.time()
        res = ad.mean_cost_grad(train, torch.as_tensor(x, dtype=train.dtype),
                                cost, nsteps, cvar_alpha=cost.alpha, rho_g=rho_g,
                                chunk=args.chunk)
        counter["grad"] += 1
        counter["t"] += time.time() - t0
        if args.formulation == "penalty":
            shown = float(res["f"][0])
        else:
            shown = float(res["J"][0])
        print(f"  [3d] grad {counter['grad']:3d}  {time.time() - t0:6.1f}s  "
              f"J {float(res['J'][0]):12.2f}  cvar_G {float(res['cvar'][0]):+8.4f}"
              f"  rel {float(res['reliability'][0]):.3f}  sum_q "
              f"{float(np.sum(x)):6.2f}  (target f/J {shown:12.2f})", flush=True)
        last["x"] = np.array(x, dtype=float)
        last["cvar"] = float(res["cvar"][0])
        last["grad_cvar"] = res["grad_cvar"][0].double().cpu().numpy()
        if args.formulation == "penalty":
            return float(res["f"][0]), res["grad_pen"][0].double().cpu().numpy()
        return float(res["J"][0]), res["grad"][0].double().cpu().numpy()

    def constraint_values(x):
        if last["x"] is None or not np.allclose(last["x"], np.asarray(x, dtype=float)):
            evaluate(x)
        return -last["cvar"]                     # >= 0  <=>  CVaR_G <= 0

    def constraint_jac(x):
        if last["x"] is None or not np.allclose(last["x"], np.asarray(x, dtype=float)):
            evaluate(x)
        return -last["grad_cvar"]

    cons = [{"type": "ineq", "fun": lambda x: Q_max - float(np.sum(x)),
             "jac": lambda x: -np.ones_like(x)}]
    if args.formulation == "constrained":
        cons.append({"type": "ineq", "fun": constraint_values,
                     "jac": constraint_jac})
    bounds = [(0.0, q_max)] * n_wells
    if args.q0 is not None:
        q0 = np.array([float(v) for v in str(args.q0).replace(";", ",").split(",")],
                      dtype=float)
        if q0.size != n_wells:
            raise SystemExit(f"--q0 has {q0.size} entries, expected {n_wells}")
        starts = [np.clip(q0, 0.0, q_max)]
    else:
        starts = [np.zeros(n_wells)]
        starts.append(np.full(n_wells, 0.5 * q_max))
        rng = np.random.default_rng(0)
        for _ in range(max(0, args.starts - 2)):
            starts.append(rng.uniform(0.0, 0.7 * q_max, n_wells))

    results = []
    t0 = time.time()
    for k, x0 in enumerate(starts[:args.starts], start=1):
        t_start = time.time()
        before = counter["grad"]
        r = minimize(evaluate, x0, jac=True, method="SLSQP", bounds=bounds,
                     constraints=cons, options={"maxiter": args.maxiter,
                                                "ftol": 1e-6})
        x = np.clip(np.asarray(r.x, dtype=float), 0.0, q_max)
        if x.sum() > Q_max:
            x *= Q_max / x.sum()
        f_true = problem.objective(x)
        print(f"  start {k}: it={r.nit:3d} grad-evals={counter['grad'] - before:3d} "
              f"f={f_true:12.4f} sum_q={x.sum():7.3f} active={int((x > 1e-9).sum())} "
              f"({time.time() - t_start:.1f}s) {r.message}", flush=True)
        results.append({"start": k, "x0_sum": float(np.sum(x0)), "q": x.tolist(),
                        "f_true": float(f_true), "nit": int(r.nit),
                        "grad_evals": counter["grad"] - before,
                        "message": str(r.message)})
    wall = time.time() - t0
    best = min(results, key=lambda r: r["f_true"])
    print(f"nlp: f={best['f_true']:.4f} q={np.round(best['q'], 3).tolist()} "
          f"({counter['grad']} gradient evaluations = "
          f"{counter['grad']} forward simulations + adjoints, {wall:.1f}s)",
          flush=True)

    # ---- compass baseline on the same archive -----------------------------
    compass = None
    if args.compass_evals > 0:
        t1 = time.time()
        n_before = problem.n_eval
        q_c, f_c, _, _ = f3.pattern_search_batched3d(
            problem, np.zeros(n_wells), max_evals=args.compass_evals,
            chunk=args.batch_chunk or cfg.get("batch_chunk"))
        q_c = np.asarray(q_c, dtype=float)
        compass = {"f_true": float(problem.objective(q_c)), "q": q_c.tolist(),
                   "evals": int(problem.n_eval - n_before),
                   "wall_s": time.time() - t1}
        print(f"compass: f={compass['f_true']:.4f} q={np.round(q_c, 3).tolist()} "
              f"({compass['evals']} evaluations, {compass['wall_s']:.1f}s)",
              flush=True)

    # ---- held-out scoring -------------------------------------------------
    table = {}
    for name, q in (("nlp", best["q"]), ("compass", compass["q"] if compass else None),
                    ("no_pump", np.zeros(n_wells))):
        if q is None:
            continue
        table[name] = score_on(test, cost, q)
        t = table[name]
        print(f"test {name:8s} mean_J {t['mean_J']:10.2f}  rel {t['reliability']:.4f} "
              f"[{t['wilson'][0]:.3f},{t['wilson'][1]:.3f}]  cvar_G {t['cvar_G']:+.3f}",
              flush=True)

    out = {"grid": args.grid, "n_cells": grid.n, "n_wells": n_wells,
           "m_train": args.m_train, "m_test": args.m_test,
           "wells": np.asarray(wells)[:, :2].tolist(),
           "nlp": {"results": results, "best": best, "grad_evals": counter["grad"],
                   "wall_s": wall, "sim_seconds": counter["t"]},
           "compass": compass, "test": table}
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
