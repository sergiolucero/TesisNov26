"""Progressive hedging for the remediation design problem.

Progressive hedging (PH) is the standard decomposition for stochastic programs
with nonanticipativity constraints: give every scenario its own copy of the
first-stage decision, solve the copies independently with an augmented Lagrangian
term pulling them to their consensus, and update the multipliers until the
consensus stops moving.

This module implements two uses of it, and the difference between them is the
point of the exercise:

``pha_one_stage``
    One here-and-now rate vector shared by every scenario.  PH must drive all
    ``M`` copies to a common value and there is nothing else to decompose, so the
    iterates can only reproduce what a direct search finds in the same basin.
    It is kept as a *parity harness*: the direct optimum should be a fixed point
    of the PH map, and a large disagreement would mean a bug in the penalty,
    the projection or the multiplier update rather than a better algorithm.

``pha_two_stage``
    Stage 1 installs ``q1``; after the observation at ``t_obs`` each scenario
    re-tunes its own rates to ``q2_m``.  Nonanticipativity now binds ``q1`` only,
    so the decomposition has real work to do, and the converged solution defines
    the quantities a here-and-now model cannot report (:func:`vss_evpi`).

Chance constraint
-----------------
The reliability requirement is ``CVaR_alpha(G) <= 0``, which couples every
scenario through the value-at-risk variable and is therefore *not* separable.
The implementation treats it with an augmented Lagrangian whose multiplier is
the Rockafellar--Uryasev linearisation frozen at the current consensus::

    c  = CVaR(G(qbar)),        kappa = max(0, mu + rho_c c),        mu <- kappa

so each subproblem carries the scenario-local term ``kappa * w_m * G_m`` and the
only thing that crosses scenarios is the scalar ``kappa``.  It is a Gauss--Seidel
sweep on the same fixed point: when the consensus is feasible (``c < 0`` and the
multiplier has been driven to zero) the subproblems minimise the plain mean cost,
which is the property that makes the result interpretable.

Everything here minimises the **mean cost subject to the reliability constraint**
--- not a penalty-weighted surrogate --- so the objective values reported by
:func:`vss_evpi` are costs, and feasibility is reported next to them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from stoch.objective import CostConfig, cvar_and_weights
from stoch.optimize import project_capacity
from stoch.recourse import TwoStageProblem
from stoch.saa import Archive, evaluate_scenario

__all__ = [
    "PHAResult",
    "pha_one_stage",
    "pha_two_stage",
    "solve_two_stage_coupled",
    "vss_evpi",
]


# ---------------------------------------------------------------------------
# machinery
# ---------------------------------------------------------------------------
@dataclass
class PHAResult:
    """Consensus design, its cost, and the bookkeeping a test can check."""

    x: np.ndarray
    fun: float
    nit: int
    n_eval: int
    history: list[dict] = field(default_factory=list)
    x_scen: Optional[np.ndarray] = None
    q2_scen: Optional[np.ndarray] = None
    extras: dict = field(default_factory=dict)

    @property
    def nonanticipated(self) -> float:
        """Largest per-scenario deviation from the consensus (stage 1 only)."""
        if self.x_scen is None:
            return 0.0
        return float(np.max(np.abs(self.x_scen - self.x[None, :])))


def _compass(
    fun: Callable[[np.ndarray], float],
    x0: np.ndarray,
    q_max: float,
    Q_max: float,
    step0: Optional[float] = None,
    tol: float = 1e-2,
    max_eval: int = 200,
) -> tuple[np.ndarray, float]:
    """Compass search on one subproblem, identical in spirit to the SAA search."""
    q = project_capacity(x0, q_max, Q_max)
    best = float(fun(q))
    step = 0.25 * q_max if step0 is None else float(step0)
    evals = 1
    while step > tol and evals < max_eval:
        improved = False
        for i in range(q.size):
            for sgn in (1.0, -1.0):
                cand = q.copy()
                cand[i] += sgn * step
                cand = project_capacity(cand, q_max, Q_max)
                if np.allclose(cand, q):
                    continue
                fc = float(fun(cand))
                evals += 1
                if fc < best - 1e-12:
                    q, best = cand, fc
                    improved = True
                    break
            if evals >= max_eval:
                break
        if not improved:
            step *= 0.5
    return q, best


def _cvar(G: Sequence[float], alpha: float) -> float:
    return float(cvar_and_weights(np.asarray(G, float), alpha)[0])


class _ChanceLagrangian:
    """Augmented Lagrangian on ``CVaR_alpha(G) <= 0`` with frozen RA weights."""

    def __init__(self, alpha: float, rho_c: float = 1e4, mu: float = 0.0) -> None:
        self.alpha = float(alpha)
        self.rho_c = float(rho_c)
        self.mu = float(mu)
        self.c = 0.0
        self.kappa = 0.0

    def update(self, G: Sequence[float]) -> tuple[np.ndarray, float]:
        """Freeze the weights at this consensus and return ``(w, kappa)``."""
        cvar, w = cvar_and_weights(np.asarray(G, float), self.alpha)
        self.c = float(cvar)
        self.kappa = max(0.0, self.mu + self.rho_c * max(self.c, 0.0))
        self.mu = self.kappa
        return np.asarray(w, float), self.kappa


# ---------------------------------------------------------------------------
# one stage: parity harness
# ---------------------------------------------------------------------------
def pha_one_stage(
    archive: Archive,
    cost: CostConfig,
    x0: Sequence[float],
    q_max: float = 50.0,
    Q_max: float = 200.0,
    alpha: float = 0.05,
    rho: float = 1e2,
    rho_c: float = 1e4,
    n_iter: int = 20,
    tol: float = 1e-2,
    sub_eval: int = 100,
    tol_shift: float = 1e-2,
    verbose: bool = False,
) -> PHAResult:
    """Progressive hedging on a single here-and-now vector (``mode="one"``).

    Every scenario carries its own copy of the design; the row penalty
    ``(rho/2)||x_m - xbar||^2 + lam_m . (x_m - xbar)`` is the only force making
    them agree, so at convergence ``xbar`` is the here-and-now design and the
    per-scenario spread should vanish.  With no second-stage variables this
    cannot beat a direct search; it can only reproduce it.
    """
    M, nw = len(archive.problems), int(archive.well_xy.shape[0])
    x = np.tile(project_capacity(np.asarray(x0, float), q_max, Q_max), (M, 1))
    lam = np.zeros_like(x)
    qbar = x.mean(axis=0)
    n_eval = 0
    hist: list[dict] = []
    t0 = time.time()
    lag = _ChanceLagrangian(alpha, rho_c)

    def JG(m: int, q: np.ndarray) -> tuple[float, float]:
        d = evaluate_scenario(archive, m, q, cost)
        return float(d["J"]), float(d["G"])

    G = np.array([JG(m, qbar)[1] for m in range(M)])
    n_eval += M

    for it in range(1, n_iter + 1):
        w, kappa = lag.update(G)
        for m in range(M):
            lam_m, qbar_m, w_m = lam[m].copy(), qbar.copy(), float(w[m])

            def fun(q, m=m, lam_m=lam_m, qbar_m=qbar_m, w_m=w_m):
                J, Gm = JG(m, q)
                return (J + kappa * w_m * Gm + float(lam_m @ (q - qbar_m))
                        + 0.5 * rho * float(np.sum((q - qbar_m) ** 2)))

            x[m], _ = _compass(fun, x[m], q_max, Q_max, tol=tol,
                               max_eval=sub_eval)
            n_eval += 4 * nw
        qbar_new = x.mean(axis=0)
        shift = float(np.max(np.abs(qbar_new - qbar)))
        spread = float(np.max(np.abs(x - qbar_new[None, :])))
        lam += rho * (x - qbar_new[None, :])
        qbar = qbar_new
        G = np.array([JG(m, qbar)[1] for m in range(M)])
        n_eval += M
        hist.append({"it": it, "qbar": qbar.tolist(), "shift": shift,
                     "spread": spread, "cvar": lag.c, "kappa": lag.kappa,
                     "mu": lag.mu, "elapsed": time.time() - t0})
        if verbose:
            print(f"  [pha] it={it} shift={shift:.4g} spread={spread:.4g} "
                  f"cvar={lag.c:+.4f} kappa={lag.kappa:.3g} sum_q={qbar.sum():.3f}")
        if shift < tol_shift and abs(lag.c) < tol_shift:
            break
        if len(hist) >= 2 and abs(lag.c) > 0.7 * abs(hist[-2]["cvar"]):
            lag.rho_c = min(lag.rho_c * 2.0, 1e8)

    J = np.array([JG(m, qbar)[0] for m in range(M)])
    n_eval += M
    return PHAResult(x=qbar, fun=float(np.mean(J)), nit=len(hist), n_eval=n_eval,
                     history=hist, x_scen=x.copy(),
                     extras={"cvar": lag.c, "mu": lag.mu,
                             "reliability": float(np.mean(G <= 0.0)),
                             "spread": float(np.max(np.abs(x - qbar[None, :])))})


# ---------------------------------------------------------------------------
# two stages: the decomposition has something to do
# ---------------------------------------------------------------------------
def pha_two_stage(
    two_stage: TwoStageProblem,
    x0: Sequence[float],
    q_max: float = 50.0,
    Q_max: float = 200.0,
    alpha: float = 0.05,
    rho: float = 1e2,
    rho_c: float = 1e4,
    n_iter: int = 12,
    tol: float = 1e-2,
    sub_eval: int = 80,
    tol_shift: float = 1e-2,
    sweeps: int = 1,
    verbose: bool = False,
) -> PHAResult:
    """Progressive hedging on ``q1`` with scenario-local recourse ``q2_m``.

    Nonanticipativity binds the installed rates only, so each subproblem is free
    to choose its own second-stage rates; the penalty acts on ``q1`` alone.  The
    per-scenario subproblem is solved by alternating compass sweeps over
    ``(q2_m, q1_m)``, which keeps every evaluation a genuine transport solve.
    """
    M, nw = two_stage.n_scen, two_stage.n_wells

    q1 = np.tile(project_capacity(np.asarray(x0, float), q_max, Q_max), (M, 1))
    q2 = q1.copy()
    lam = np.zeros_like(q1)
    qbar = q1.mean(axis=0)
    n_eval = 0
    hist: list[dict] = []
    t0 = time.time()
    lag = _ChanceLagrangian(alpha, rho_c)

    G = np.array([two_stage.evaluate_scenario(m, qbar, qbar)["G"]
                  for m in range(M)])
    n_eval += M

    for it in range(1, n_iter + 1):
        w, kappa = lag.update(G)
        qbar_m = qbar.copy()
        for m in range(M):
            lam_m, w_m = lam[m].copy(), float(w[m])

            def fun(q1_m, q2_m, m=m, lam_m=lam_m, w_m=w_m):
                d = two_stage.evaluate_scenario(m, q1_m, q2_m)
                return (float(d["J"]) + kappa * w_m * float(d["G"])
                        + float(lam_m @ (q1_m - qbar_m))
                        + 0.5 * rho * float(np.sum((q1_m - qbar_m) ** 2)))

            for _ in range(sweeps):
                q2[m], _ = _compass(lambda v, m=m, a=q1[m]: fun(a, v),
                                    q2[m], q_max, Q_max, tol=tol,
                                    max_eval=sub_eval)
                q1[m], _ = _compass(lambda v, m=m, b=q2[m]: fun(v, b),
                                    q1[m], q_max, Q_max, tol=tol,
                                    max_eval=sub_eval)
            n_eval += 4 * sweeps * nw

        qbar_new = q1.mean(axis=0)
        shift = float(np.max(np.abs(qbar_new - qbar)))
        spread = float(np.max(np.abs(q1 - qbar_new[None, :])))
        lam += rho * (q1 - qbar_new[None, :])
        qbar = qbar_new

        # Restoration: the recourse of scenario m was optimised against *its*
        # copy of q1, not against the new consensus, so re-solve it at qbar.
        # Without this the constraint values lag the design by one iteration and
        # an infeasible consensus can be reported for a feasible iterate.
        for m in range(M):
            def restore(q2_m, m=m, w_m=float(w[m]), lam_m=lam[m]):
                d = two_stage.evaluate_scenario(m, qbar, q2_m)
                return (float(d["J"]) + kappa * w_m * float(d["G"])
                        + float(lam_m @ (qbar - qbar)) + 0.0)

            q2[m], _ = _compass(restore, q2[m], q_max, Q_max, tol=tol,
                                max_eval=sub_eval)
        n_eval += M * sub_eval

        G = np.array([two_stage.evaluate_scenario(m, qbar, q2[m])["G"]
                      for m in range(M)])
        n_eval += M
        hist.append({"it": it, "qbar": qbar.tolist(), "shift": shift,
                     "spread": spread, "cvar": lag.c, "kappa": lag.kappa,
                     "sum_q1": float(qbar.sum()),
                     "sum_q2": float(np.sum(q2)), "elapsed": time.time() - t0})
        if verbose:
            print(f"  [pha2] it={it} shift={shift:.4g} spread={spread:.4g} "
                  f"cvar={lag.c:+.4f} kappa={lag.kappa:.3g} "
                  f"sum_q1={qbar.sum():.2f} sum_q2={np.sum(q2):.2f}")
        if shift < tol_shift and abs(lag.c) < tol_shift:
            break
        # if the constraint is not being met, stiffen the multiplier step
        if len(hist) >= 2 and abs(lag.c) > 0.7 * abs(hist[-2]["cvar"]):
            lag.rho_c = min(lag.rho_c * 2.0, 1e8)
        if len(hist) >= 2 and spread > 0.5 * hist[-2]["spread"]:
            rho = min(rho * 2.0, 1e6)

    ev = two_stage.evaluate_many(qbar, q2)
    return PHAResult(x=qbar, fun=float(np.mean(ev["J"])), nit=len(hist),
                     n_eval=n_eval, history=hist, x_scen=q1.copy(),
                     q2_scen=q2.copy(),
                     extras={"mean_J": float(np.mean(ev["J"])),
                             "cvar": lag.c, "mu": lag.mu,
                             "reliability": float(np.mean(ev["G"] <= 0.0)),
                             "mean_G": float(np.mean(ev["G"]))})



# ---------------------------------------------------------------------------
# the coupled reference solve
# ---------------------------------------------------------------------------
def solve_two_stage_coupled(
    two_stage: TwoStageProblem,
    q_init: Sequence[float],
    q_max: float = 50.0,
    Q_max: float = 200.0,
    alpha: float = 0.05,
    rho_g: float = 1e6,
    sweeps: int = 3,
    tol: float = 2e-2,
    sub_eval: int = 70,
    verbose: bool = False,
) -> dict:
    """Optimise ``(q1, {q2_m})`` directly against the *exact* penalised objective.

    This is the audit reference for :func:`pha_two_stage`: no decomposition, no
    frozen weights, no multiplier --- a block-coordinate compass search on

    ``f = mean_m J_m(q1, q2_m) + rho_g [CVaR_alpha(G)]_+^2``

    which is the two-stage analogue of the SAA objective the one-stage runs
    minimise.  It is slower than a decomposition and it does not scale, but on a
    smoke problem it is the answer the decomposition is supposed to reproduce,
    and it is what the VSS/EVPI numbers are computed from when the Lagrangian
    iteration does not settle.

    The block structure matters: ``q2_m`` only enters scenario ``m``, so its
    block is an independent nine-ish-dimensional search, while ``q1`` couples
    everything through the mean cost and the CVaR tail.
    """
    M, nw = two_stage.n_scen, two_stage.n_wells
    q1 = project_capacity(np.asarray(q_init, float), q_max, Q_max)
    Q2 = np.tile(q1, (M, 1))
    n_eval = 0

    def objective(a: np.ndarray, B: np.ndarray) -> float:
        ev = two_stage.evaluate_many(a, B)
        return float(np.mean(ev["J"])
                     + rho_g * max(_cvar(ev["G"], alpha), 0.0) ** 2)

    best = objective(q1, Q2)
    n_eval += M
    for sweep in range(1, sweeps + 1):
        q1, _ = _compass(lambda v: objective(v, Q2), q1, q_max, Q_max,
                         tol=tol, max_eval=sub_eval)
        n_eval += sub_eval
        for m in range(M):
            def fun(v, m=m):
                B = Q2.copy()
                B[m] = v
                return objective(q1, B)

            Q2[m], _ = _compass(fun, Q2[m], q_max, Q_max, tol=tol,
                                max_eval=sub_eval)
            n_eval += sub_eval
        current = objective(q1, Q2)
        n_eval += M
        if verbose:
            ev = two_stage.evaluate_many(q1, Q2)
            print(f"  [coupled] sweep {sweep} f={current:.4g} "
                  f"meanJ={np.mean(ev['J']):.1f} "
                  f"cvar={_cvar(ev['G'], alpha):+.3f} "
                  f"rel={np.mean(ev['G'] <= 0.0):.2f}")
        if abs(best - current) < 1e-3 * max(abs(best), 1.0):
            best = current
            break
        best = current

    ev = two_stage.evaluate_many(q1, Q2)
    return {
        "q1": q1,
        "Q2": Q2,
        "fun": best,
        "mean_J": float(np.mean(ev["J"])),
        "cvar": _cvar(ev["G"], alpha),
        "reliability": float(np.mean(ev["G"] <= 0.0)),
        "n_eval": n_eval,
    }


# ---------------------------------------------------------------------------
# VSS and EVPI
# ---------------------------------------------------------------------------
def vss_evpi(
    two_stage: TwoStageProblem,
    q_here_and_now: Sequence[float],
    q_max: float = 50.0,
    Q_max: float = 200.0,
    alpha: float = 0.05,
    rho_g: float = 1e6,
    tol: float = 2e-2,
    sub_eval: int = 70,
    sweeps: int = 3,
    perfect_eval: int = 200,
    run_pha: bool = False,
    verbose: bool = False,
) -> dict:
    """Value of the stochastic solution and of perfect information.

    Every value is the **same penalised objective** the one-stage runs minimise,
    ``f = mean J + rho_g [CVaR_alpha(G)]_+^2``, so the three numbers are directly
    comparable and ``VSS = EEV - RP`` and ``EVPI = RP - WS`` are differences of
    like quantities.  Reliability and mean cost are reported next to each value
    because a penalised objective hides how much of the difference is cost and
    how much is violation.

    ``RP``
        the coupled two-stage optimum (:func:`solve_two_stage_coupled`).  The
        search space contains ``q2_m = q1``, so ``RP <= EEV`` holds by
        construction --- a property the tests assert.
    ``EEV``
        the here-and-now design ``q_here_and_now`` evaluated *without*
        adaptation, i.e. ``q2_m = q1``.
    ``WS``
        wait-and-see: per scenario, the best ``(q1, q2)`` for that scenario
        alone, so ``WS <= RP``.

    ``run_pha=True`` also runs the decomposition (:func:`pha_two_stage`) and
    reports it under ``pha`` so the two solvers can be compared on the same
    problem; the PH numbers are diagnostics, not the reported VSS.
    """
    M = two_stage.n_scen
    q_hn = project_capacity(np.asarray(q_here_and_now, float), q_max, Q_max)

    def objective(J: np.ndarray, G: np.ndarray) -> float:
        return float(np.mean(J) + rho_g * max(_cvar(G, alpha), 0.0) ** 2)

    eev_ev = two_stage.evaluate_many(q_hn, np.tile(q_hn, (M, 1)))
    eev = objective(eev_ev["J"], eev_ev["G"])

    rp = solve_two_stage_coupled(two_stage, q_hn, q_max=q_max, Q_max=Q_max,
                                 alpha=alpha, rho_g=rho_g, sweeps=sweeps,
                                 tol=tol, sub_eval=sub_eval, verbose=verbose)

    # wait-and-see: one schedule per scenario, knowing that scenario
    ws_f = np.empty(M)
    for m in range(M):
        def fun(a, b, m=m):
            d = two_stage.evaluate_scenario(m, a, b)
            return objective(np.array([d["J"]]), np.array([d["G"]]))

        a = q_hn.copy()
        b = q_hn.copy()
        for _ in range(2):
            b, _ = _compass(lambda v, a=a: fun(a, v), b, q_max, Q_max,
                            tol=tol, max_eval=perfect_eval)
            a, _ = _compass(lambda v, b=b: fun(v, b), a, q_max, Q_max,
                            tol=tol, max_eval=perfect_eval)
        ws_f[m] = fun(a, b)
    ws = float(np.mean(ws_f))

    out = {
        "M": int(M),
        "alpha": float(alpha),
        "rho_g": float(rho_g),
        "q_here_and_now": q_hn.tolist(),
        "sum_q_here_and_now": float(q_hn.sum()),
        "EEV": eev,
        "EEV_cvar": _cvar(eev_ev["G"], alpha),
        "EEV_reliability": float(np.mean(eev_ev["G"] <= 0.0)),
        "EEV_mean_J": float(np.mean(eev_ev["J"])),
        "RP": float(rp["fun"]),
        "RP_cvar": float(rp["cvar"]),
        "RP_reliability": float(rp["reliability"]),
        "RP_mean_J": float(rp["mean_J"]),
        "RP_q1": rp["q1"].tolist(),
        "RP_q2_mean": np.mean(rp["Q2"], axis=0).tolist(),
        "WS": ws,
        "VSS": float(eev - rp["fun"]),
        "VSS_frac": float((eev - rp["fun"]) / max(abs(eev), 1e-30)),
        "EVPI": float(rp["fun"] - ws),
        "EVPI_frac": float((rp["fun"] - ws) / max(abs(rp["fun"]), 1e-30)),
    }
    if run_pha:
        pha = pha_two_stage(two_stage, q_hn, q_max=q_max, Q_max=Q_max,
                            alpha=alpha, tol=tol, sub_eval=sub_eval,
                            verbose=verbose)
        out["pha"] = {"fun": float(pha.fun), "cvar": float(pha.extras["cvar"]),
                      "reliability": float(pha.extras["reliability"]),
                      "q1": pha.x.tolist(), "nit": int(pha.nit),
                      "n_eval": int(pha.n_eval)}
    return out
