"""Two-stage (recourse) evaluation for the groundwater remediation problem.

The one-stage model of :mod:`stoch.saa` fixes a single rate vector ``q`` for the
whole horizon.  A remediation design is usually *adaptive*: rates are installed
now, the compliance point is monitored, and the rates are re-tuned once the
plume's response is known.  That is a two-stage stochastic program:

* stage 1 (here and now): install ``q1``.
* observation: the compliance-point history up to ``t_obs`` (and the extracted
  mass) becomes known.
* stage 2 (recourse, per scenario): re-set the rates to ``q2_m`` for the rest of
  the horizon, subject to the same per-well and plant bounds.

Everything else --- transport, cost model, chance constraint --- is shared with
the one-stage path, so the two models differ in exactly one place: the schedule.
This module supplies that schedule without touching the physics:

``transport_two_stage`` runs the linear transport in two segments and splices
the two results into a single :class:`~physics.fv2d.TransportResult`, which
``scenario_objective`` then prices with a per-step rate schedule.  With
``q2 == q1`` the spliced run must reproduce the single-segment run; that parity
is the first test in ``tests/test_recourse.py`` and it is what makes the
comparison between the models meaningful.

The module is deliberately solver-free: it evaluates a *given* pair of schedules.
Choosing them is :mod:`stoch.pha`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from physics.fv2d import TransportResult, transport_run
from stoch.objective import CostConfig, scenario_objective

__all__ = [
    "TwoStageProblem",
    "transport_two_stage",
    "splice_mass",
]


def splice_mass(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """Concatenate two segment ledgers, dropping the repeated start entry.

    ``b`` starts at the state ``a`` ended in, so its first entry duplicates the
    last entry of ``a``; dropping it makes the concatenation a single ledger and
    keeps the conservation check in :func:`scenario_objective` meaningful.

    ``total`` is a state and concatenates directly.  ``source``, ``well``,
    ``outflow`` and ``decay`` are *cumulative* counters that restart at zero in
    each segment, so segment ``b`` is offset by segment ``a``'s final value --
    without that offset the ledger reports a balance error of order the injected
    mass.
    """
    out: dict[str, np.ndarray] = {}
    va = np.asarray(a["total"], float)
    vb = np.asarray(b["total"], float)
    out["total"] = np.concatenate([va, vb[1:]])
    for key in ("source", "well", "outflow", "decay"):
        va = np.asarray(a[key], float)
        vb = np.asarray(b[key], float)
        out[key] = np.concatenate([va, va[-1] + vb[1:]])
    out["integrated_well_mass"] = np.atleast_1d(
        float(np.sum(a["integrated_well_mass"]))
        + float(np.sum(b["integrated_well_mass"]))
    )
    return out


def transport_two_stage(
    archive,
    m: int,
    q1: Sequence[float],
    q2: Sequence[float],
    t_obs_steps: int,
    keep: bool = False,
) -> TransportResult:
    """Run scenario ``m`` with ``q1`` up to ``t_obs_steps``, then ``q2``.

    The switch is instantaneous and the flow field is re-solved for each stage,
    i.e. the quasi-steady flow assumption already made by the one-stage model is
    applied piecewise.
    """
    prob = archive.problems[m]
    fwd = archive.fwd
    grid, aq = archive.grid, prob.flow.aquifer
    dt, nt = fwd.dt, fwd.nsteps
    n1 = int(np.clip(int(t_obs_steps), 1, nt - 1))
    n2 = nt - n1
    q1 = np.asarray(q1, float).ravel()
    q2 = np.asarray(q2, float).ravel()

    seg1 = transport_run(
        grid, aq, prob.flow, prob.resp, q1, dt, n1,
        source_idx=prob.source_idx,
        source_rate=prob.source_rate,
        source_steps=min(fwd.source_steps, n1),
        record_cells=archive.compliance_cells,
        store_fields=True,
    )
    # The source is active for the first ``source_steps`` steps of the horizon,
    # which can straddle the observation time; segment 2 must carry whatever is
    # left of it, otherwise an early ``t_obs`` silently removes injected mass
    # and the parity check against the single-segment run fails.
    leftover = max(int(fwd.source_steps) - n1, 0)
    seg2 = transport_run(
        grid, aq, prob.flow, prob.resp, q2, dt, n2,
        source_idx=prob.source_idx if leftover else None,
        source_rate=prob.source_rate if leftover else 0.0,
        source_steps=leftover,
        c_init=seg1.C_final,
        record_cells=archive.compliance_cells,
        store_fields=keep,
    )
    fields = None
    if keep and seg1.C_fields is not None and seg2.C_fields is not None:
        fields = np.vstack([seg1.C_fields, seg2.C_fields[1:]])
    return TransportResult(
        times=np.arange(nt + 1) * dt,
        C_well=np.vstack([seg1.C_well, seg2.C_well]),
        C_record=np.vstack([seg1.C_record, seg2.C_record]),
        record_cells=seg1.record_cells,
        C_fields=fields,
        mass=splice_mass(seg1.mass, seg2.mass),
        C_final_field=seg2.C_final,
        operators={},
    )


def schedule(q1: Sequence[float], q2: Sequence[float], t_obs_steps: int,
             nsteps: int) -> np.ndarray:
    """Per-step rate matrix ``(nsteps, n_wells)`` for the two-stage model."""
    q1 = np.asarray(q1, float).ravel()
    q2 = np.asarray(q2, float).ravel()
    n1 = int(np.clip(int(t_obs_steps), 1, nsteps - 1))
    return np.vstack([np.tile(q1, (n1, 1)), np.tile(q2, (nsteps - n1, 1))])


@dataclass
class TwoStageProblem:
    """A scenario archive priced as a two-stage (adaptive) design problem.

    ``t_obs_frac`` is the observation time as a fraction of the horizon: the
    operator installs ``q1``, watches until ``t_obs``, then re-sets to ``q2_m``.
    """

    archive: object
    cost: CostConfig
    t_obs_frac: float = 0.5
    keep: bool = False
    n_eval: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_wells(self) -> int:
        return int(self.archive.well_xy.shape[0])

    @property
    def n_scen(self) -> int:
        return len(self.archive.problems)

    @property
    def nsteps(self) -> int:
        return int(self.archive.fwd.nsteps)

    @property
    def t_obs_steps(self) -> int:
        """Observation time in steps, clipped so both stages are non-empty."""
        step = int(round(self.t_obs_frac * self.nsteps))
        return int(np.clip(step, 1, self.nsteps - 1))

    def evaluate_scenario(self, m: int, q1, q2) -> dict:
        """J, G, H, tau and diagnostics for scenario ``m`` under ``(q1, q2)``."""
        q1 = np.asarray(q1, float).ravel()
        q2 = np.asarray(q2, float).ravel()
        prob = self.archive.problems[m]
        res = transport_two_stage(self.archive, m, q1, q2, self.t_obs_steps,
                                  keep=self.keep)
        sch = schedule(q1, q2, self.t_obs_steps, self.nsteps)
        # Head constraints must hold in both stages; the quasi-steady drawdown is
        # evaluated at each stage's rates and the more severe one is kept.
        h1 = prob.resp.head(q1)[self.archive.obs_cells]
        h2 = prob.resp.head(q2)[self.archive.obs_cells]
        h = np.minimum(h1, h2)
        d = scenario_objective(
            self.archive.grid, prob.flow.aquifer, res, sch, h,
            self.archive.fwd.dt, self.archive.fwd.T, self.cost,
        )
        d["q1"] = q1
        d["q2"] = q2
        if self.keep:
            d["res"] = res
        self.n_eval += 1
        return d

    def evaluate_many(self, q1, Q2) -> dict:
        """Evaluate ``q1`` with one recourse vector per scenario."""
        Q2 = np.atleast_2d(np.asarray(Q2, float))
        if Q2.shape[0] != self.n_scen:
            raise ValueError("Q2 must have one row per scenario")
        ds = [self.evaluate_scenario(m, q1, Q2[m]) for m in range(self.n_scen)]
        return {
            "J": np.array([d["J"] for d in ds]),
            "G": np.array([d["G"] for d in ds]),
            "H": np.array([d["H"] for d in ds]),
            "tau": np.array([d["tau_c"] for d in ds]),
            "details": ds,
        }

    def mean_J(self, q1, Q2) -> float:
        return float(np.mean(self.evaluate_many(q1, Q2)["J"]))
