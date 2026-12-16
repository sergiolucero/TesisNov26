"""FNO surrogate for the 2D remediation forward model (stage O-5).

The expensive part of an SAA loop is the transport solve: every candidate rate
vector ``q`` costs one implicit-Euler solve per scenario, and a compass search
over ``M`` scenarios spends nearly all of its wall clock there.  This module
replaces that solve with a Fourier neural operator trained on forward solves and
then optimizes against the surrogate with autodiff.

What the surrogate predicts
---------------------------
Field snapshots, not decision numbers.  A forward pass returns the concentration
field at a fixed set of recording steps plus the steady-state head field;
``C_well``, ``C_record`` and ``C_final`` are then *read off the predicted fields*
at the well and compliance cells.  The cost model in :mod:`stoch.objective` is
therefore used unchanged -- the surrogate replaces the PDE, not the accounting.
A network trained to emit ``J`` directly would be a different and much weaker
object: it could not answer a question its training set did not ask, and it could
not be audited against the field.

Input channels
--------------
Channel 0 is ``log K`` standardised by the field's prior, channels
``1 .. n_wells`` are one impulse per well carrying ``q_i / q_max``, and the last
two are coordinate channels (the FNO's usual trick for non-periodic boundaries).
``WELL_CHANNEL_0`` names that layout so the forward pass and the differentiable
objective cannot drift apart.  Because
the rate enters as a channel scaled by ``q``, the whole pipeline is differentiable
in ``q``: that is what :func:`surrogate_saa_objective` exploits.

Honesty about scope
-------------------
This is a working implementation, not a claimed gated result.  :func:`gate_report`
computes the four errors of gate O3 and the speedup; whatever it prints for the
default sizes is what the doc records, including when it misses.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:  # torch is optional at import time; the data half of the module works without it
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only where torch is absent
    torch = None  # type: ignore[assignment]
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from .objective import CostConfig, cleanup_time, cvar, soft_last_violation, sigmoid
from .saa import Archive, evaluate_scenario

ROOT = Path(__file__).resolve().parent.parent

#: index of the first per-well rate channel in the input tensor
WELL_CHANNEL_0 = 1


# ---------------------------------------------------------------------------
# rate designs
# ---------------------------------------------------------------------------
def make_rate_design(
    n_wells: int,
    q_max: float,
    Q_max: float,
    n_random: int = 14,
    seed: int = 0,
) -> np.ndarray:
    """Rate vectors spanning the box the optimizer will search.

    The design has to contain the corners a compass search visits: the zero
    vector, uniform half capacity, single-well pulses up and down from it, and
    the capacity boundary.  Random interior draws stop the network from seeing
    only the surface of the box, which is where a purely corner design would put
    all of its training mass.
    """
    rng = np.random.default_rng(seed)
    rows = [np.zeros(n_wells), np.full(n_wells, 0.5 * q_max)]
    for i in range(n_wells):
        for val in (q_max, 0.0):
            r = np.full(n_wells, 0.5 * q_max)
            r[i] = val
            rows.append(r)
    rows.append(np.full(n_wells, Q_max / n_wells))
    for _ in range(n_random):
        rows.append(rng.uniform(0.0, q_max, size=n_wells))
    return project_total(np.stack(rows), q_max, Q_max)


def project_total(q: np.ndarray, q_max: float, Q_max: float) -> np.ndarray:
    """Clip to the per-well box and rescale a violation of the total cap."""
    q = np.clip(np.asarray(q, dtype=float), 0.0, q_max)
    tot = q.sum(axis=-1, keepdims=True)
    over = tot > Q_max
    if np.any(over):
        q = np.where(over, q * (Q_max / np.maximum(tot, 1e-12)), q)
    return q


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
@dataclass
class SurrogateData:
    """Inputs, targets and the exact answers for one set of (scenario, q) pairs."""

    x: np.ndarray                 # (N, C_in, ny, nx) float32: logK, q/well, x, y
    y: np.ndarray                 # (N, C_out, ny, nx) float32: log1p(C) snapshots + head
    well_idx: np.ndarray          # (n_wells,) flattened cell indices
    comp_idx: np.ndarray          # (n_comp,)
    obs_idx: np.ndarray           # (n_obs,)
    stride: int                   # recording stride in transport steps
    dt: float
    nsteps: int
    q: np.ndarray                 # (N, n_wells)
    scen: np.ndarray              # (N,) scenario id
    J: np.ndarray                 # (N,) exact objective
    G: np.ndarray                 # (N,) exact constraint trace maximum
    H: np.ndarray                 # (N,) exact head margin
    tau: np.ndarray               # (N,) exact cleanup time
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    q_max: float = 50.0           # input normalisation: q channels carry q/q_max
    logk_mean: float = 0.0        # log K is standardised with the field's prior
    logk_std: float = 1.0
    res_weight: Optional[np.ndarray] = None   # (ncell,) b*R*phi for the residual mass
    #: (n_wells, ncell) eps-Gaussian kernel: the treatment term charges the
    #: extraction-weighted concentration ``W @ C``, not the value at the well cell
    well_weight: Optional[np.ndarray] = None

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_snap(self) -> int:
        """Concentration channels; the head is the extra trailing channel."""
        return int(self.y.shape[1]) - 1


def _coords(ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    yy = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, None].repeat(nx, axis=1)
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :].repeat(ny, axis=0)
    return xx, yy


def _forward_config(cfg: dict):
    from .saa import ForwardConfig

    return ForwardConfig(
        dt=float(cfg["time"]["dt"]),
        nsteps=int(cfg["time"]["nsteps"]),
        source_xy=(float(cfg["source"]["x"]), float(cfg["source"]["y"])),
        source_q=float(cfg["source"]["q"]),
        source_c=float(cfg["source"]["c"]),
        source_days=float(cfg["source"]["days"]),
        obs_xy=tuple(zip([float(x) for x in cfg["observation"]["x"]],
                         [float(y) for y in cfg["observation"]["y"]])),
        compliance_xy=tuple(zip([float(x) for x in cfg["compliance"]["x"]],
                                [float(y) for y in cfg["compliance"]["y"]])),
        grad=float(cfg["flow"]["grad"]),
        eps_well=float(cfg["wells"]["eps"]),
    )


def cost_config(cfg: dict) -> CostConfig:
    return CostConfig(
        c_e=float(cfg["cost"]["c_e"]), c_w=float(cfg["cost"]["c_w"]),
        c_m=float(cfg["cost"]["c_m"]), c_tau=float(cfg["cost"]["c_tau"]),
        c_fail=float(cfg["cost"]["c_fail"]), eps_time=float(cfg["cost"]["eps_time"]),
        time_mode=str(cfg["cost"]["time_mode"]),
        creg=float(cfg["compliance"]["creg"]),
        window_start=float(cfg["compliance"]["window_start"]),
        h_min=float(cfg["observation"]["h_min"]),
    )


def build_dataset(
    cfg: dict,
    grid,
    aquifer,
    wells_xy: np.ndarray,
    scenarios: Sequence,
    rates: np.ndarray,
    stride: int = 5,
    log: Optional[callable] = None,
) -> SurrogateData:
    """Run the forward model on every (scenario, rate) pair and stack the result.

    ``stride`` sets the recording cadence: with ``nsteps = 100`` and
    ``stride = 5`` the surrogate predicts 20 snapshots, five times fewer output
    channels than the full history, at the cost of a coarser Riemann sum in the
    treatment term -- an error :func:`gate_report` counts rather than hides.
    """
    fwd = _forward_config(cfg)
    cost = cost_config(cfg)
    archive = Archive(grid, aquifer, wells_xy, list(scenarios), fwd)
    ny, nx = grid.ny, grid.nx
    n_wells = wells_xy.shape[0]
    steps = list(range(stride, fwd.nsteps + 1, stride))
    if steps[-1] != fwd.nsteps:
        steps.append(fwd.nsteps)

    q_max = float(cfg["wells"]["q_max"])
    k0 = float(cfg["aquifer"]["k0"])
    logk_mean = float(np.log(k0))
    logk_std = float(cfg["random_field"].get("sigma", 1.0)) or 1.0
    xx, yy = _coords(ny, nx)
    well_idx = grid.indices(wells_xy[:, 0], wells_xy[:, 1])
    well_ch = []
    for wi in well_idx:
        ch = np.zeros(ny * nx, dtype=np.float32)
        ch[int(wi)] = 1.0
        well_ch.append(ch.reshape(ny, nx))

    xs, ys, qs, sids, Js, Gs, Hs, taus = [], [], [], [], [], [], [], []
    t0 = time.time()
    for si, prob in enumerate(archive.problems):
        logk = (np.log(prob.K) - logk_mean).reshape(ny, nx).astype(np.float32) / logk_std
        for q in rates:
            d = evaluate_scenario(archive, si, q, cost, keep=True)
            fields = d["res"].C_fields
            if fields is None:  # pragma: no cover - keep=True always stores them
                raise RuntimeError("transport did not store fields")
            conc = np.log1p(np.maximum(fields[steps], 0.0)).astype(np.float32)
            conc = conc.reshape(len(steps), ny, nx)
            head = prob.resp.head(q).reshape(ny, nx).astype(np.float32)
            x = np.concatenate(
                [logk[None]]
                + [well_ch[k][None] * float(q[k]) / q_max for k in range(n_wells)]
                + [xx[None], yy[None]],
                axis=0,
            )
            y = np.concatenate([conc, head[None]], axis=0)
            xs.append(x)
            ys.append(y)
            qs.append(np.asarray(q, dtype=np.float64))
            sids.append(si)
            Js.append(d["J"])
            Gs.append(d["G"])
            Hs.append(d["H"])
            taus.append(float(d["tau_c"]))
        if log and (si + 1) % 4 == 0:
            log(f"  scenarios {si + 1}/{len(archive.problems)}  "
                f"{len(xs)} samples  {time.time() - t0:.0f}s")

    return SurrogateData(
        x=np.stack(xs), y=np.stack(ys),
        well_idx=np.asarray(well_idx), comp_idx=np.asarray(archive.compliance_cells),
        obs_idx=np.asarray(archive.obs_cells), stride=stride, dt=fwd.dt,
        nsteps=fwd.nsteps, q=np.stack(qs), scen=np.asarray(sids),
        J=np.asarray(Js), G=np.asarray(Gs), H=np.asarray(Hs), tau=np.asarray(taus),
        times=np.asarray(steps, dtype=float) * fwd.dt,
        q_max=q_max, logk_mean=logk_mean, logk_std=logk_std,
        res_weight=(float(aquifer.b) * float(aquifer.R)
                    * np.asarray(aquifer.phi_field((ny, nx))).ravel()).astype(np.float64),
        well_weight=np.asarray(archive.problems[0].resp.weights, dtype=np.float64).reshape(
            n_wells, -1),
    )


# ---------------------------------------------------------------------------
# the operator
# ---------------------------------------------------------------------------
if HAS_TORCH:

    class SpectralConv2d(nn.Module):
        """Truncated Fourier convolution, optionally conditioned on the rates.

        The rate vector enters as a small embedding ``e(q)``; a low-rank
        hypernetwork turns it into coefficients ``a(q)`` of an additive basis of
        spectral kernels ``W(q) = W + sum_r a_r(q) U_r``.  That makes the
        operator's Fourier weights themselves depend on the decision, instead of
        forcing a nonlinear response through a linear input channel.
        """

        def __init__(self, cin: int, cout: int, modes: tuple[int, int],
                     rank: int = 4):
            super().__init__()
            self.m1, self.m2 = int(modes[0]), int(modes[1])
            self.rank = int(rank)
            scale = 1.0 / max(1, cin * self.m1 * self.m2)
            self.w = nn.Parameter(
                torch.randn(cin, cout, self.m1, self.m2, dtype=torch.complex64) * scale
            )
            self.u = nn.Parameter(
                torch.randn(self.rank, cin, cout, self.m1, self.m2,
                            dtype=torch.complex64) * (0.1 * scale)
            )

        def forward(self, x: "torch.Tensor",
                    code: "torch.Tensor | None" = None) -> "torch.Tensor":
            B, _, H, W = x.shape
            xf = torch.fft.rfft2(x, norm="ortho")
            m1 = min(self.m1, H)
            m2 = min(self.m2, W // 2 + 1)
            xs = xf[:, :, :m1, :m2]
            out = torch.zeros(B, self.w.shape[1], H, W // 2 + 1,
                              dtype=torch.complex64)
            base = torch.einsum("bihw,iohw->bohw", xs, self.w[:, :, :m1, :m2])
            if code is not None:
                for r in range(self.rank):
                    ur = self.u[r, :, :, :m1, :m2]
                    out[:, :, :m1, :m2] = out[:, :, :m1, :m2] + (
                        code[:, r].view(B, 1, 1, 1)
                        * torch.einsum("bihw,iohw->bohw", xs, ur)
                    )
            out[:, :, :m1, :m2] = out[:, :, :m1, :m2] + base
            return torch.fft.irfft2(out, s=(H, W), norm="ortho")

    class FNO2d(nn.Module):
        """A small 2D Fourier neural operator with a pointwise residual path.

        If ``cond_dim > 0`` the model is conditioned on a rate vector of that
        dimension (a hypernetwork on the spectral kernels plus FiLM on the hidden
        features).  With ``cond_dim = 0`` it is the plain FNO from the first
        version.  ``pool > 1`` runs the operator on an average-pooled grid and
        bilinearly upsamples the output, trading fine resolution for speed.
        """

        def __init__(
            self,
            cin: int,
            cout: int,
            width: int = 32,
            modes: tuple[int, int] = (12, 8),
            layers: int = 4,
            cond_dim: int = 0,
            rank: int = 4,
            cond_width: int = 32,
            pool: int = 1,
        ):
            super().__init__()
            self.cond_dim = int(cond_dim)
            self.pool = int(pool)
            self.rank = int(rank)
            self.lift = nn.Conv2d(cin, width, 1)
            self.spec = nn.ModuleList(
                [SpectralConv2d(width, width, modes, rank=rank) for _ in range(layers)]
            )
            self.point = nn.ModuleList(
                [nn.Conv2d(width, width, 1) for _ in range(layers)]
            )
            self.proj = nn.Sequential(
                nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, cout, 1)
            )
            if self.cond_dim > 0:
                self.embed = nn.Sequential(
                    nn.Linear(self.cond_dim, cond_width), nn.GELU(),
                    nn.Linear(cond_width, cond_width), nn.GELU(),
                )
                self.hyper = nn.ModuleList(
                    [nn.Linear(cond_width, rank) for _ in range(layers)]
                )
                self.film = nn.ModuleList(
                    [nn.Linear(cond_width, 2 * width) for _ in range(layers)]
                )
                # start close to the plain FNO (small modulation, zero bias)
                for head in list(self.hyper) + list(self.film):
                    nn.init.normal_(head.weight, std=0.02)
                    nn.init.zeros_(head.bias)

        def forward(self, x: "torch.Tensor",
                    q: "torch.Tensor | None" = None) -> "torch.Tensor":
            H0, W0 = x.shape[-2:]
            emb = None
            if self.cond_dim > 0:
                if q is None:
                    # recover q from the impulse channels (max over the single
                    # cell is the channel value) so ``model(x)`` still works
                    q = x[:, WELL_CHANNEL_0:WELL_CHANNEL_0 + self.cond_dim].amax(
                        dim=(2, 3))
                emb = self.embed(q.float())
            h = x
            if self.pool > 1:
                hp = F.avg_pool2d(h, self.pool)
            else:
                hp = h
            h = self.lift(hp)
            for i, (s, p) in enumerate(zip(self.spec, self.point)):
                code = torch.tanh(self.hyper[i](emb)) if emb is not None else None
                h = s(h, code) + p(h)
                if emb is not None:
                    gb = self.film[i](emb).view(x.shape[0], 2, -1, 1, 1)
                    h = h * (1.0 + 0.1 * gb[:, 0]) + 0.1 * gb[:, 1]
                h = F.gelu(h)
            out = self.proj(h)
            if self.pool > 1:
                out = F.interpolate(out, size=(H0, W0), mode="bilinear",
                                    align_corners=False)
            return out

    def _records_torch(pred: "torch.Tensor", d: SurrogateData):
        """Read the three records the cost model needs, differentiably."""
        conc = torch.expm1(torch.clamp(pred[:, :-1], min=0.0))
        n, k, _, _ = conc.shape
        flat = conc.reshape(n, k, -1)
        wi = torch.as_tensor(d.well_idx, dtype=torch.long)
        ci = torch.as_tensor(d.comp_idx, dtype=torch.long)
        if d.well_weight is not None:
            wmat = torch.as_tensor(d.well_weight, dtype=flat.dtype)
            C_well = torch.einsum("wk,nck->ncw", wmat, flat)
        else:
            C_well = flat.index_select(2, wi)
        return (C_well,                          # (N, K, nw)
                flat.index_select(2, ci),        # (N, K, ncomp)
                flat[:, -1, :])                  # (N, ncell)

    def _cvar_torch(x: "torch.Tensor", alpha: float) -> "torch.Tensor":
        """The Rockafellar--Uryasev estimator, matching :func:`stoch.objective.cvar`."""
        m = x.numel()
        aM = alpha * m
        k = int(np.floor(aM))
        if k <= 0:
            return x.max()
        if k >= m:
            return x.mean()
        top = torch.topk(x, k + 1).values
        eta = top[-1]
        return (top[:k].sum() + (aM - k) * eta) / aM

    def train_surrogate(
        d: SurrogateData,
        epochs: int = 120,
        batch: int = 8,
        lr: float = 2e-3,
        width: int = 32,
        modes: tuple[int, int] = (12, 8),
        layers: int = 4,
        lam_cells: float = 8.0,
        lam_mass: float = 1.0,
        lam_rel: float = 0.5,
        lam_records: float = 0.2,
        lam_cost: float = 0.0,
        cost: Optional[CostConfig] = None,
        grid=None,
        cond_dim: Optional[int] = None,
        rank: int = 4,
        pool: int = 1,
        seed: int = 0,
        log: Optional[callable] = None,
    ):
        """Train on a :class:`SurrogateData` split; return ``(model, history)``.

        Three losses, as stage O-5 asks: a field loss on ``log(1+C)`` over every
        snapshot, a cell-weighted loss at the well and compliance cells (the cells
        the decision is actually made on), and a mass-balance term on the final
        field.
        """
        torch.manual_seed(seed)
        n, cin, ny, nx = d.x.shape
        cout = d.y.shape[1]
        if cond_dim is None:
            cond_dim = int(d.q.shape[1])
        model = FNO2d(cin, cout, width=width, modes=modes, layers=layers,
                      cond_dim=cond_dim, rank=rank, pool=pool)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        gen = torch.Generator().manual_seed(seed)

        w_cells = torch.ones(ny * nx)
        for i in np.concatenate([d.well_idx, d.comp_idx]):
            w_cells[int(i)] = lam_cells
        w_cells = w_cells.reshape(1, 1, ny, nx)

        x_all = torch.from_numpy(d.x)
        y_all = torch.from_numpy(d.y)
        q_all = torch.from_numpy((d.q / max(d.q_max, 1e-12)).astype(np.float32))
        # Global target energies: a fixed denominator keeps the concentration-
        # space losses comparable across batches when target energies span six
        # orders of magnitude (a flushed plume has almost no mass to normalise by).
        with torch.no_grad():
            tf_all = torch.expm1(torch.clamp(y_all[:, -2], 0.0, 12.0))
            sc_field = (tf_all ** 2).sum(dim=(1, 2)).mean().clamp(min=1e-6)
            tw_all, tr_all, tfin_all = _records_torch(y_all, d)
            sc_well = (tw_all ** 2).sum(dim=(1, 2)).mean().clamp(min=1e-6)
            sc_rec = (tr_all ** 2).sum(dim=(1, 2)).mean().clamp(min=1e-6)
            sc_fin = (tfin_all ** 2).sum(dim=1).mean().clamp(min=1e-6)
            J_all = torch.from_numpy(np.asarray(d.J, dtype=np.float32))
        y_cap = float(d.y.max()) + 0.25
        n_val = max(1, n // 6)
        perm = torch.randperm(n, generator=gen).numpy()
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        hist = {"epoch": [], "train": [], "val": []}
        for ep in range(epochs):
            model.train()
            order = tr_idx[torch.randperm(len(tr_idx), generator=gen).numpy()]
            tot, nb = 0.0, 0
            for s in range(0, len(order), batch):
                idx = torch.from_numpy(order[s:s + batch])
                xb, yb, qb = x_all[idx], y_all[idx], q_all[idx]
                pred = model(xb, qb)
                p_conc, t_conc = pred[:, :-1], yb[:, :-1]
                l_field = ((p_conc - t_conc) ** 2 * w_cells.expand_as(t_conc)).mean()
                l_head = ((pred[:, -1] - yb[:, -1]) ** 2).mean()
                # Decision-aligned terms: the gate's field metric is a relative
                # L2 on the final concentration field, and the cost depends on
                # the well/compliance/final records, so supervise both in
                # concentration space (not only in log1p space).
                l_rel = torch.zeros(())
                if lam_rel > 0:
                    # concentration-space relative L2 on the final field,
                    # normalised by the dataset's global target energy
                    pf = torch.expm1(torch.clamp(pred[:, -2], 0.0, y_cap))
                    tf = torch.expm1(torch.clamp(yb[:, -2], 0.0, 12.0))
                    l_rel = ((pf - tf) ** 2).sum(dim=(1, 2)).mean() / sc_field
                l_rec = torch.zeros(())
                l_cost = torch.zeros(())
                if lam_records > 0 or (lam_cost > 0 and cost is not None):
                    pl = torch.clamp(pred[:, :-1], 0.0, y_cap)
                    pfull = torch.cat([pl, pred[:, -1:]], dim=1)
                    pw, pr, pfin = _records_torch(pfull, d)
                    if lam_records > 0:
                        tw, tr, tfin = _records_torch(yb, d)
                        l_rec = (((pw - tw) ** 2).sum(dim=(1, 2)).mean() / sc_well
                                 + ((pr - tr) ** 2).sum(dim=(1, 2)).mean() / sc_rec
                                 + ((pfin - tfin) ** 2).sum(dim=1).mean() / sc_fin)
                    if lam_cost > 0 and cost is not None:
                        # match the quantity the gate scores: the per-sample
                        # relative error of the operating cost J
                        q_phys = qb * d.q_max
                        res_w = torch.as_tensor(
                            np.ones(pfin.shape[1]) if d.res_weight is None
                            else d.res_weight, dtype=pfin.dtype)
                        vol = grid.cell_volume if grid is not None else 1.0
                        J_pred = (cost.c_e * q_phys.sum(dim=1) * (d.nsteps * d.dt)
                                  + cost.c_w * (pw * q_phys[:, None, :]).sum(dim=(1, 2))
                                  * (d.stride * d.dt)
                                  + cost.c_m * (pfin * res_w).sum(dim=1) * vol)
                        Jb = J_all[idx].clamp(min=1e-6)
                        l_cost = (((J_pred - Jb) / Jb) ** 2).mean()
                # mass in log1p space: at initialisation expm1 of an arbitrary
                # prediction overflows the term and swamps the field loss, so the
                # residual is taken after the same log the targets are stored in
                m_pred = torch.log1p(torch.expm1(torch.clamp(pred[:, -2], min=0.0,
                                                             max=12.0)).flatten(1).sum(1))
                m_true = torch.log1p(torch.expm1(torch.clamp(yb[:, -2], min=0.0,
                                                             max=12.0)).flatten(1).sum(1))
                # normalise by the batch's typical mass, not each sample's own:
                # scenarios whose plume has already flushed have m_true ~ 0 and a
                # per-sample relative error would blow the loss up by 6 orders
                denom = m_true.detach().mean().clamp(min=1e-3)
                l_mass = (((m_pred - m_true) / denom) ** 2).mean()
                loss = (l_field + lam_rel * l_rel + lam_records * l_rec
                        + lam_cost * l_cost + 0.1 * l_head + lam_mass * l_mass)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
                nb += 1
            sched.step()
            model.eval()
            with torch.no_grad():
                idx = torch.from_numpy(val_idx)
                pv = model(x_all[idx], q_all[idx])
                lv = float((((pv[:, :-1] - y_all[idx][:, :-1]) ** 2)
                            * w_cells.expand_as(pv[:, :-1])).mean())
            hist["epoch"].append(ep)
            hist["train"].append(tot / max(nb, 1))
            hist["val"].append(lv)
            if log and (ep % 10 == 0 or ep == epochs - 1):
                log(f"  ep {ep:4d}  train {tot / max(nb, 1):.5f}  val {lv:.5f}")
        return model, hist

    def _predict(model, d: SurrogateData, idx: np.ndarray, batch: int = 16) -> np.ndarray:
        out = []
        q_norm = (d.q / max(d.q_max, 1e-12)).astype(np.float32)
        with torch.no_grad():
            for s in range(0, len(idx), batch):
                sl = idx[s:s + batch]
                xb = torch.from_numpy(d.x[sl])
                qb = torch.from_numpy(q_norm[sl])
                out.append(model(xb, qb if getattr(model, "cond_dim", 0) > 0
                                 else None).cpu().numpy())
        return np.concatenate(out, axis=0)

    def surrogate_saa_objective(
        model,
        d: SurrogateData,
        q: "torch.Tensor",
        cost: CostConfig,
        rho_g: float,
        rho_h: float,
        alpha: float,
        alpha_h: float,
        g_margin: float = 0.0,
        grid=None,
        idx: Optional[np.ndarray] = None,
    ) -> "torch.Tensor":
        """``mean(J) + rho_g max(CVaR_G + margin, 0)^2 + rho_h max(CVaR(-H), 0)^2``.

        Differentiable in ``q``: the rate vector multiplies the well channels, so
        the gradient runs from the objective through the operator to the decision
        it is supposed to be choosing.
        """
        x0 = torch.from_numpy(d.x)
        if idx is not None:
            x0 = x0[torch.as_tensor(np.asarray(idx), dtype=torch.long)]
        xb = x0.clone()
        for k in range(q.numel()):
            xb[:, WELL_CHANNEL_0 + k] = (q[k] / d.q_max) * x0[:, WELL_CHANNEL_0 + k]
        qb = None
        if getattr(model, "cond_dim", 0) > 0:
            qb = (q / d.q_max).view(1, -1).expand(xb.shape[0], -1)
        pred = model(xb, qb)
        C_well, C_rec, C_final = _records_torch(pred, d)
        res_w = torch.as_tensor(
            np.ones(C_final.shape[1]) if d.res_weight is None else d.res_weight,
            dtype=C_final.dtype,
        )

        dt_eff = d.stride * d.dt
        vol = grid.cell_volume if grid is not None else 1.0
        J = (cost.c_e * q.sum() * (d.nsteps * d.dt)
             + cost.c_w * (C_well * q.view(1, 1, -1)).sum(dim=(1, 2)) * dt_eff
             + cost.c_m * (C_final * res_w).sum(dim=1) * vol)
        i0 = int(np.floor(cost.window_start * C_rec.shape[1]))
        G = C_rec.max(dim=2).values[:, i0:].max(dim=1).values
        head = pred[:, -1].reshape(pred.shape[0], -1)
        h_obs = head.index_select(1, torch.as_tensor(d.obs_idx, dtype=torch.long))
        H = (h_obs - cost.h_min).min(dim=1).values
        pen_g = torch.clamp(_cvar_torch(G, alpha) + g_margin, min=0.0) ** 2
        pen_h = torch.clamp(_cvar_torch(-H, alpha_h), min=0.0) ** 2
        return J.mean() + rho_g * pen_g + rho_h * pen_h

    def surrogate_optimize(
        model,
        d: SurrogateData,
        cost: CostConfig,
        q_max: float,
        Q_max: float,
        iters: int = 200,
        lr: float = 0.5,
        rho_g: float = 1e6,
        rho_h: float = 1e6,
        alpha: float = 0.05,
        alpha_h: float = 0.01,
        n_starts: int = 3,
        seed: int = 0,
        grid=None,
        log: Optional[callable] = None,
        batch_m: int = 32,
    ) -> dict:
        """Adam on the surrogate. ``q = q_max sigmoid(z)`` keeps the box open, and a
        penalty holds the total cap."""
        rng = np.random.default_rng(seed)
        n_wells = d.q.shape[1]
        best = None
        for s in range(n_starts):
            if s == 0:
                q0 = np.zeros(n_wells)
            elif s == 1:
                q0 = np.full(n_wells, 0.5 * q_max)
            else:
                q0 = rng.uniform(0.0, 0.7 * q_max, size=n_wells)
            p0 = np.clip(q0 / q_max, 1e-3, 1 - 1e-3)
            z = torch.tensor(np.log(p0 / (1.0 - p0)), dtype=torch.float32,
                             requires_grad=True)
            opt = torch.optim.Adam([z], lr=lr)
            n_all = d.n_samples
            for it in range(iters):
                opt.zero_grad()
                q = q_max * torch.sigmoid(z)
                # a full-archive step on this grid costs ~20 s; an SAA estimate
                # from a fresh mini-batch is unbiased and keeps the loop interactive
                if batch_m and batch_m < n_all:
                    sub = rng.choice(n_all, size=batch_m, replace=False)
                else:
                    sub = None
                obj = surrogate_saa_objective(
                    model, d, q, cost, rho_g, rho_h, alpha, alpha_h,
                    grid=grid, idx=sub,
                )
                loss = obj + 1e3 * torch.clamp(q.sum() - Q_max, min=0.0) ** 2
                loss.backward()
                opt.step()
                if log and it % 50 == 0:
                    log(f"  start {s} it {it:4d}  obj {float(obj.detach()):.6g}  "
                        f"sum q {float(q.detach().sum()):.2f}")
            with torch.no_grad():
                q = (q_max * torch.sigmoid(z)).numpy()
            q = project_total(q, q_max, Q_max)
            obj = float(surrogate_saa_objective(
                model, d, torch.tensor(q, dtype=torch.float32), cost,
                rho_g, rho_h, alpha, alpha_h, grid=grid,
            ).detach())
            if best is None or obj < best[0]:
                best = (obj, q)
        return {"objective": float(best[0]), "q": best[1],
                "sum_q": float(np.sum(best[1]))}


# ---------------------------------------------------------------------------
# evaluation (NumPy, so it can be read against the FV without torch in the loop)
# ---------------------------------------------------------------------------
def _records_numpy(pred: np.ndarray, d: SurrogateData):
    conc = np.expm1(np.maximum(pred[:, :-1], 0.0))
    n, k, _, _ = conc.shape
    flat = conc.reshape(n, k, -1)
    if d.well_weight is not None:
        C_well = np.einsum("wk,nck->ncw", d.well_weight, flat)
    else:
        C_well = flat[:, :, d.well_idx.astype(int)]
    return (C_well, flat[:, :, d.comp_idx.astype(int)], flat[:, -1, :])


def decision_records(
    C_well: np.ndarray,
    C_rec: np.ndarray,
    C_final: np.ndarray,
    d: SurrogateData,
    cost: CostConfig,
    grid=None,
) -> dict:
    """Apply the chapter's cost model to a set of records.

    Shared by the surrogate evaluation and by its tests, so that the only thing
    under test there is the *records*, never a second copy of the accounting.
    The integration uses ``stride * dt`` because the records are subsampled: that
    discretisation is part of the surrogate's error, and
    :func:`gate_report` counts it.
    """
    n = C_well.shape[0]
    dt_eff = d.stride * d.dt
    vol = grid.cell_volume if grid is not None else 1.0
    q = d.q[:n] if d.q.shape[0] >= n else d.q
    w = np.ones(C_final.shape[1]) if d.res_weight is None else d.res_weight
    J = (cost.c_e * q.sum(1) * (d.nsteps * d.dt)
         + cost.c_w * (C_well * q[:, None, :]).sum(axis=(1, 2)) * dt_eff
         + cost.c_m * (C_final * w).sum(axis=1) * vol)
    i0 = int(np.floor(cost.window_start * C_rec.shape[1]))
    v = C_rec.max(axis=2) - cost.creg
    G = v[:, i0:].max(axis=1)
    T = d.nsteps * d.dt
    tau = np.zeros(n)
    J_time = np.zeros(n)
    eps = max(cost.eps_time * cost.creg, 1e-12)
    for k in range(n):
        tau_k, failed_k = cleanup_time(v[k], dt_eff, T)
        tau[k] = tau_k
        if cost.time_mode == "soft":
            tau_soft, _ = soft_last_violation(v[k], dt_eff, eps)
            J_time[k] = (cost.c_tau * tau_soft
                         + cost.c_fail * float(sigmoid(float(np.max(v[k]) / eps))))
        elif cost.time_mode == "hard":
            J_time[k] = cost.c_tau * min(tau_k, T) + (cost.c_fail if failed_k else 0.0)
        else:
            raise ValueError("time_mode must be 'soft' or 'hard'")
        J[k] = J[k] + J_time[k]
    return {"J": J, "J_time": J_time, "G": G, "tau": tau}


def evaluate_surrogate(
    model,
    d: SurrogateData,
    idx: Optional[np.ndarray] = None,
    cost: Optional[CostConfig] = None,
    grid=None,
) -> dict:
    """Decision-relevant errors on a split: the four gate O3 quantities."""
    idx = np.arange(d.n_samples) if idx is None else np.asarray(idx)
    pred = _predict(model, d, idx)
    C_well, C_rec, C_final = _records_numpy(pred, d)
    sub = SurrogateData(
        x=d.x[: len(idx)], y=d.y[: len(idx)], well_idx=d.well_idx,
        comp_idx=d.comp_idx, obs_idx=d.obs_idx, stride=d.stride, dt=d.dt,
        nsteps=d.nsteps, q=d.q[idx], scen=d.scen[idx], J=d.J[idx], G=d.G[idx],
        H=d.H[idx], tau=d.tau[idx], times=d.times, q_max=d.q_max,
        logk_mean=d.logk_mean, logk_std=d.logk_std, res_weight=d.res_weight,
        well_weight=d.well_weight,
    )
    dec = decision_records(C_well, C_rec, C_final, sub, cost, grid)
    J_sur, G_sur, tau_sur = dec["J"], dec["G"], dec["tau"]

    head = pred[:, -1].reshape(pred.shape[0], -1)[:, d.obs_idx]
    H_sur = (head - cost.h_min).min(axis=1)

    t_pred = np.expm1(np.maximum(pred[:, -2], 0.0))
    t_true = np.expm1(np.maximum(d.y[idx, -2], 0.0))
    rel_l2 = float(np.linalg.norm((t_pred - t_true).ravel())
                   / max(np.linalg.norm(t_true.ravel()), 1e-12))
    return {"n": int(len(idx)), "field_rel_l2_final": rel_l2, "J_sur": J_sur,
            "J_true": d.J[idx], "tau_sur": tau_sur, "tau_true": d.tau[idx],
            "G_sur": G_sur, "G_true": d.G[idx],
            "H_sur": H_sur, "H_true": d.H[idx]}


def gate_report(res: dict) -> dict:
    """Turn :func:`evaluate_surrogate` output into gate O3's four errors."""
    J_s, J_t = res["J_sur"], res["J_true"]
    cost_err = float(np.mean(np.abs(J_s - J_t) / np.maximum(np.abs(J_t), 1e-12)))
    tau_err = float(np.mean(np.abs(res["tau_sur"] - res["tau_true"])
                            / np.maximum(np.abs(res["tau_true"]), 1e-12)))
    p_sur = float(np.mean(res["G_sur"] <= 0.0))
    p_true = float(np.mean(res["G_true"] <= 0.0))
    return {
        "field_rel_l2": res["field_rel_l2_final"],
        "cost_rel_err": cost_err,
        "tau_rel_err": tau_err,
        "compl_prob_err": abs(p_sur - p_true),
        "p_sur": p_sur,
        "p_true": p_true,
        # not one of gate O3's four, but a policy that crosses the head limit is
        # inadmissible however good its concentration error looks
        "head_margin_err": float(np.mean(np.abs(res["H_sur"] - res["H_true"]))),
        "gate": {
            "field_rel_l2": res["field_rel_l2_final"] <= 0.05,
            "cost_rel_err": cost_err <= 0.02,
            "tau_rel_err": tau_err <= 0.05,
            "compl_prob_err": abs(p_sur - p_true) <= 0.01,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_inputs(cfg: dict, n_scen: int, seed: int):
    import sys

    sys.path.insert(0, str(ROOT / "SCRIPTS"))
    from bench_backend import build_inputs  # noqa: E402

    return build_inputs(cfg, n_scen, seed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--scenarios", type=int, default=20)
    ap.add_argument("--test-scenarios", type=int, default=6)
    ap.add_argument("--opt-iters", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "out" / "opt" / "O5"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=4,
                    help="rank of the rate-conditioned spectral kernel basis")
    ap.add_argument("--pool", type=int, default=1,
                    help="operate on an average-pooled grid of this factor")
    ap.add_argument("--no-cond", action="store_true",
                    help="disable rate conditioning (the stage O-5 baseline)")
    ap.add_argument("--lam-rel", type=float, default=0.5,
                    help="weight of the concentration-space final-field rel-L2 loss")
    ap.add_argument("--lam-records", type=float, default=0.2,
                    help="weight of the decision-record relative losses")
    ap.add_argument("--lam-mass", type=float, default=1.0)
    ap.add_argument("--lam-cost", type=float, default=0.5,
                    help="weight of the relative operating-cost loss")
    ap.add_argument("--load", default=None,
                    help="skip training and load a saved state_dict")
    args = ap.parse_args()

    from .config import load_config
    from .saa import evaluate_archive

    def log(msg: str) -> None:
        print(msg, flush=True)

    cfg = load_config(args.config)
    q_max = float(cfg["wells"]["q_max"])
    Q_max = float(cfg["wells"]["Q_max"])
    alpha = float(cfg["saa"]["alpha"])
    alpha_h = float(cfg["saa"]["alpha_h"])
    cost = cost_config(cfg)

    log(f"[o5] {args.scenarios} train + {args.test_scenarios} test scenarios")
    grid, aq, wells, scen_tr, fwd, _ = _build_inputs(cfg, args.scenarios, 1000)
    _, _, _, scen_te, _, _ = _build_inputs(cfg, args.test_scenarios, 500000)
    n_wells = wells.shape[0]

    rates_tr = make_rate_design(n_wells, q_max, Q_max, n_random=10, seed=args.seed)
    rates_te = make_rate_design(n_wells, q_max, Q_max, n_random=6, seed=args.seed + 77)
    log(f"[o5] {len(rates_tr)} train rate vectors, {len(rates_te)} held-out")

    t0 = time.time()
    d_tr = build_dataset(cfg, grid, aq, wells, scen_tr, rates_tr,
                         stride=args.stride, log=log)
    log(f"[o5] train set: {d_tr.n_samples} samples in {time.time() - t0:.0f}s")
    d_te = build_dataset(cfg, grid, aq, wells, scen_te, rates_te,
                         stride=args.stride, log=log)
    log(f"[o5] test set : {d_te.n_samples} samples (held-out scenarios AND rates)")

    cond_dim = 0 if args.no_cond else n_wells
    if args.load:
        sd = torch.load(args.load, map_location="cpu")
        has_cond = any(k.startswith("embed.") for k in sd)
        model = FNO2d(d_tr.x.shape[1], d_tr.y.shape[1], width=args.width,
                      layers=args.layers, cond_dim=n_wells if has_cond else 0,
                      rank=args.rank, pool=args.pool)
        model.load_state_dict(sd)
        model.eval()
        cond_dim = n_wells if has_cond else 0
        hist = {"epoch": [], "train": [], "val": []}
        train_s = 0.0
        log(f"[o5] loaded {args.load} (training skipped, cond={cond_dim})")
    else:
        t0 = time.time()
        model, hist = train_surrogate(
            d_tr, epochs=args.epochs, width=args.width, layers=args.layers,
            lam_mass=args.lam_mass, lam_rel=args.lam_rel,
            lam_records=args.lam_records, lam_cost=args.lam_cost,
            cost=cost, grid=grid,
            cond_dim=None if cond_dim > 0 else 0, rank=args.rank,
            pool=args.pool, log=log)
        train_s = time.time() - t0
        log(f"[o5] trained {args.epochs} epochs in {train_s:.0f}s")

    Path(args.out, "fno").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), Path(args.out) / "fno" / "model.pt")

    idx = np.arange(d_te.n_samples)
    rep = gate_report(evaluate_surrogate(model, d_te, idx, cost=cost, grid=grid))
    log(f"[o5] gate O3 | field rel L2 {rep['field_rel_l2']:.4f} (<=0.05) | cost "
        f"{rep['cost_rel_err']:.4f} (<=0.02) | tau {rep['tau_rel_err']:.4f} (<=0.05) | "
        f"compl {rep['compl_prob_err']:.4f} (<=0.01) | head {rep['head_margin_err']:.3f} m")
    log(f"[o5] pass: {rep['gate']}")

    t = time.time()
    _predict(model, d_te, idx)
    t_sur = (time.time() - t) / len(idx)
    sub = min(8, len(idx))
    # like for like: the archive is built once and reused, so this measures the
    # transport solve the surrogate replaces and not the flow factorisation
    arch_te = Archive(grid, aq, wells, scen_te, fwd)
    t = time.time()
    for k in range(sub):
        evaluate_scenario(arch_te, int(d_te.scen[idx[k]]), d_te.q[idx[k]], cost, keep=True)
    t_fv = (time.time() - t) / sub
    log(f"[o5] speed: {t_sur * 1e3:.1f} ms/sample vs FV {t_fv * 1e3:.1f} ms "
        f"= {t_fv / max(t_sur, 1e-9):.1f}x (gate 100x)")

    opt = None
    ev = None
    fv_s = None
    if args.opt_iters > 0:
        opt = surrogate_optimize(
            model, d_tr, cost, q_max, Q_max, iters=args.opt_iters,
            rho_g=float(cfg["optim"]["rho_g"]), rho_h=float(cfg["optim"]["rho_h"]),
            alpha=alpha, alpha_h=alpha_h, grid=grid, log=log,
        )
        log(f"[o5] surrogate optimum: sum q {opt['sum_q']:.2f} m3/d, obj {opt['objective']:.6g}")
        arch = Archive(grid, aq, wells, scen_tr, fwd)
        t = time.time()
        ev = evaluate_archive(arch, opt["q"], cost)
        fv_s = time.time() - t
        log(f"[o5] FV check: mean J {ev.mean_J:.6g}, reliability {ev.reliability:.4f}, "
            f"{fv_s:.1f}s")
        J_opt_sur = float(opt["objective"])
        log(f"[o5] surrogate said {J_opt_sur:.6g}; FV says {ev.mean_J:.6g} "
            f"(gap {abs(J_opt_sur - ev.mean_J) / ev.mean_J * 100:.2f}%)")

    out = Path(args.out)
    (out / "fno").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "fno" / "model.pt")
    report = {
        "config": str(args.config), "grid": [grid.nx, grid.ny], "stride": args.stride,
        "epochs": args.epochs, "width": args.width, "layers": args.layers,
        "cond_dim": cond_dim, "rank": args.rank, "pool": args.pool,
        "lam_rel": args.lam_rel, "lam_records": args.lam_records,
        "lam_cost": args.lam_cost, "modes": [12, 8],
        "train_samples": d_tr.n_samples, "test_samples": d_te.n_samples,
        "train_seconds": round(train_s, 1),
        "gate": rep,
        "speed": {"surrogate_ms": round(t_sur * 1e3, 2), "fv_ms": round(t_fv * 1e3, 2),
                  "speedup": round(t_fv / max(t_sur, 1e-9), 1)},
        "surrogate_opt": (None if opt is None else
                          {"sum_q": opt["sum_q"], "q": [float(x) for x in opt["q"]],
                           "objective": opt["objective"]}),
        "fv_check": (None if ev is None else
                     {"mean_J": ev.mean_J, "reliability": ev.reliability,
                      "seconds": round(fv_s, 2)}),
        "history": {k: (v[-1] if v else None) for k, v in hist.items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"[o5] wrote {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
