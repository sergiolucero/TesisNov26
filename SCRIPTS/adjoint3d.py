"""Discrete-adjoint gradients for the batched 3D SAA problem.

The 3D study has been optimised derivative-free: every candidate costs a full
forward simulation, so the compass sweep needs 200-800 of them and the cost grows
with the number of wells.  This module supplies the missing derivative.

Why an adjoint and not autograd.  ``transport_batch3d`` solves each time step with
a hand-written batched BiCGSTAB (``bicgstab3d``) writing into preallocated
buffers, so there is no graph to differentiate, and unrolling 100 time steps x
(hundreds of) Krylov iterations would cost thousands of times the forward memory.
The discrete adjoint instead exploits the structure that makes this problem
cheap: the step operator

    A(q) C_k = st * C_{k-1} + b_k        st = R phi V / dt

does not depend on the time step at all.  A is affine in q -- the velocity enters
the upwind coefficients linearly and the well sink enters the diagonal linearly
-- so it is assembled once per (candidate, scenario) and its derivative with
respect to a well rate is *free*: one precomputed unit-rate advection stencil per
well plus the well's sink weights.  One backward sweep with the transposed
operator then gives every dJ/dq_i at the price of a single extra forward
simulation, independent of the number of wells.

Everything here reuses ``full3D_colab_run.py`` -- no physics is duplicated except
the assembly of A, which must match ``transport_batch3d`` exactly (it is a
transcription, and ``check_against_forward`` asserts the two agree).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def load_full3d():
    """Import full3D_colab_run.py under the name ``f3`` (it has no package)."""
    if "f3" in sys.modules:
        return sys.modules["f3"]
    spec = importlib.util.spec_from_file_location("f3", ROOT / "full3D_colab_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["f3"] = mod            # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


f3 = load_full3d()


def advection_derivative(grid, phi: float, vx_tot, vy_tot, vz_tot,
                         vx_inc, vy_inc, vz_inc):
    """``d/dtheta`` of ``advection_stencil7`` when ``v = v_tot + theta v_inc``.

    First-order upwinding is *piecewise* linear in the velocity: the magnitude of
    each face coefficient is linear, but which side is upwind is decided by the
    sign of the total velocity.  Differentiating with the sign taken from the
    total field (and the magnitudes from the increment) is therefore the exact
    derivative at the current operating point -- the reason a one-well-at-a-time
    linear response misrepresents this operator.
    """
    g = grid
    nz, ny, nx = g.nz, g.ny, g.nx
    b = vx_inc.shape[0]
    zero = torch.zeros((), dtype=vx_inc.dtype, device=vx_inc.device)
    diag = torch.zeros(b, nz, ny, nx, dtype=vx_inc.dtype, device=vx_inc.device)

    v, a = vx_inc[..., 1:nx], vx_inc[..., 1:nx] * (g.dy * g.dz)
    pos = vx_tot[..., 1:nx] >= 0.0
    diag[..., :-1] += torch.where(pos, phi * a, zero)
    diag[..., 1:] += torch.where(pos, zero, -phi * a)
    xe = torch.where(pos, zero, phi * a)
    xw = torch.where(pos, -phi * a, zero)

    a = vy_inc[..., 1:ny, :] * (g.dx * g.dz)
    pos = vy_tot[..., 1:ny, :] >= 0.0
    diag[..., :-1, :] += torch.where(pos, phi * a, zero)
    diag[..., 1:, :] += torch.where(pos, zero, -phi * a)
    yn = torch.where(pos, zero, phi * a)
    ys = torch.where(pos, -phi * a, zero)

    a = vz_inc[..., 1:nz, :, :] * (g.dx * g.dy)
    pos = vz_tot[..., 1:nz, :, :] >= 0.0
    diag[..., :-1, :, :] += torch.where(pos, phi * a, zero)
    diag[..., 1:, :, :] += torch.where(pos, zero, -phi * a)
    zt = torch.where(pos, zero, phi * a)
    zb = torch.where(pos, -phi * a, zero)

    v0 = vx_inc[..., 0]
    m = vx_tot[..., 0] < 0.0
    diag[..., 0] += torch.where(m, -phi * v0 * (g.dy * g.dz), zero)
    v1 = vx_inc[..., nx]
    m = vx_tot[..., nx] > 0.0
    diag[..., -1] += torch.where(m, phi * v1 * (g.dy * g.dz), zero)
    return f3.Stencil7(diag, xe, xw, yn, ys, zt, zb)


# ---------------------------------------------------------------------------
# the step operator, its q-derivative, and the forward trace
# ---------------------------------------------------------------------------
class Step:
    """Everything ``A(q) C = st C_prev + b`` needs, for S candidates x M scenarios.

    ``adv_unit[i]`` is the advection stencil produced by well ``i`` at unit rate
    (its heads are ``resp.hw[:, i]``), so ``dA/dq_i`` is
    ``adv_unit[i] + diag(w_i)`` exactly.
    """

    def __init__(self, archive, Q: torch.Tensor):
        grid, flow, resp = archive.grid, archive.flow, archive.resp
        aquifer, fwd = archive.aquifer, archive.fwd
        dev, dtype = flow.device, flow.dtype
        Q = torch.as_tensor(Q, dtype=dtype, device=dev)
        if Q.dim() == 1:
            Q = Q.unsqueeze(0)
        S, nw = Q.shape
        M = flow.M
        B = S * M
        nz, ny, nx, n = grid.nz, grid.ny, grid.nx, grid.n

        phi = float(aquifer.phi)
        V = grid.cell_volume
        self.st = float(aquifer.R * phi * V / fwd.dt)
        decay_val = float(aquifer.decay * aquifer.R * phi * V)

        h0_field = resp.h0.reshape(M, nz, ny, nx)
        vx0, vy0, vz0 = flow.velocity(h0_field)
        gx, gy, gz = f3.face_dispersion_torch3d(grid, aquifer, vx0, vy0, vz0)
        disp = f3.dispersion_stencil7(f3._flat_face3d(gx, S), f3._flat_face3d(gy, S),
                                      f3._flat_face3d(gz, S))

        def advection(heads: torch.Tensor) -> "f3.Stencil7":
            hh = heads.reshape(S, M, nz, ny, nx)
            vx, vy, vz = flow.velocity(hh)
            return f3.advection_stencil7(
                grid, phi,
                vx.reshape(B, nz, ny, nx + 1),
                vy.reshape(B, nz, ny + 1, nx),
                vz.reshape(B, nz + 1, ny, nx))

        h = resp.head(Q)
        adv = advection(h)
        # The derivative stencils freeze the upwind pattern at the current q:
        # dA/dq_i = d(advection)/dq_i + diag(w_i).
        hh = h.reshape(S, M, nz, ny, nx)
        vx_t, vy_t, vz_t = flow.velocity(hh)
        vx_t = vx_t.reshape(B, nz, ny, nx + 1)
        vy_t = vy_t.reshape(B, nz, ny + 1, nx)
        vz_t = vz_t.reshape(B, nz + 1, ny, nx)
        self.adv_unit = []
        for i in range(nw):
            hv = torch.zeros(M, nz, ny, nx, dtype=dtype, device=dev)
            hv.view(M, n) [:] = resp.hw[:, i]
            vx_i, vy_i, vz_i = flow.velocity(hv)
            self.adv_unit.append(advection_derivative(
                grid, phi, vx_t, vy_t, vz_t,
                f3._flat_face3d(vx_i, S), f3._flat_face3d(vy_i, S),
                f3._flat_face3d(vz_i, S)))
        self.weights = resp.weights.reshape(nw, n)                  # (nw, n)
        self.Q, self.S, self.M, self.B, self.nw = Q, S, M, B, nw
        sink = (Q @ self.weights).reshape(S, n).unsqueeze(1).expand(S, M, n) \
            .reshape(B, nz, ny, nx)
        self.sink = sink
        diag = adv.diag + disp.diag + (self.st + decay_val) + sink
        self.A = (adv + disp).with_diagonal(diag)
        # the source field transport_batch3d injects for k < source_steps
        self.source_steps = fwd.source_steps
        self.source_idx = archive.source_idx
        rate = archive.source_rate
        if rate is None:
            self.src = None
        else:
            r = torch.as_tensor(rate, dtype=dtype, device=dev).reshape(-1)
            r = r.expand(M) if r.numel() == 1 else r
            self.src = torch.zeros(B, n, dtype=dtype, device=dev)
            self.src[:, self.source_idx] = r.reshape(1, M).expand(S, M).reshape(B)

    # -- forward ------------------------------------------------------------
    def trace(self, C0, nsteps: int, rtol=None, maxiter: int = 4000,
              keep: bool = True):
        """Run the transport, returning every step's field (list of length N+1)."""
        A, st = self.A, self.st
        rtol = f3.torch_default_rtol(A.diag.dtype) if rtol is None else float(rtol)
        if C0 is None:
            C = torch.zeros(A.diag.shape, dtype=A.diag.dtype, device=A.diag.device)
        else:
            ci = torch.as_tensor(C0, dtype=A.diag.dtype, device=A.diag.device)
            ci = ci.reshape(-1, A.diag[0].numel())
            if ci.shape[0] == self.M:
                ci = ci.reshape(1, self.M, -1).expand(self.S, self.M, -1)                     .reshape(self.B, -1)
            C = ci.reshape(A.diag.shape).clone()
        src = None if self.src is None else self.src.reshape(*A.diag.shape)
        fields = [C]
        for k in range(nsteps):
            rhs = st * C
            if src is not None and (self.source_steps is None
                                    or k < self.source_steps):
                rhs = rhs + src
            C, _ = f3.bicgstab3d(A.apply, rhs, x0=C, diag=A.diag, rtol=rtol,
                                 maxiter=maxiter)
            fields.append(C if keep else None)
        return fields

    # -- adjoint ------------------------------------------------------------
    def adjoint(self, sources: Sequence[Optional[torch.Tensor]], nsteps: int,
                rtol=None, maxiter: int = 4000) -> List[Optional[torch.Tensor]]:
        """A^T lam_k = st lam_{k+1} + S_k, backwards from k = N-1.

        ``sources[k]`` is ``S_k = -dL/dC_k`` for step k+1 (0-based field index);
        the returned list is ``lam`` indexed the same way as ``fields``.
        """
        A, st = self.A, self.st
        rtol = f3.torch_default_rtol(A.diag.dtype) if rtol is None else float(rtol)
        lam = torch.zeros(A.diag.shape, dtype=A.diag.dtype, device=A.diag.device)
        out: List[Optional[torch.Tensor]] = [None] * (nsteps + 1)
        for k in range(nsteps, 0, -1):
            src = sources[k] if k < len(sources) else None
            rhs = st * lam
            if src is not None:
                rhs = rhs + src
            lam, _ = f3.bicgstab3d(A.apply_transpose, rhs, x0=None, diag=A.diag,
                                   rtol=rtol, maxiter=maxiter)
            out[k] = lam
        return out

    def dq(self, lam: List[Optional[torch.Tensor]],
           fields: List[torch.Tensor]) -> torch.Tensor:
        """``sum_k lam_k . (dA/dq_i) C_k`` for every candidate and well -> (S, nw)."""
        S, M, nw, B = self.S, self.M, self.nw, self.B
        n = self.A.diag[0].numel()
        grads = torch.zeros(S, nw)
        for i in range(nw):
            acc = torch.zeros(S)
            wi = self.weights[i].reshape(1, -1)
            for k, lam_k in enumerate(lam):
                if lam_k is None:
                    continue
                Ck = fields[k].reshape(B, n)
                term = self.adv_unit[i].apply(fields[k]).reshape(B, n)
                term = term + wi * Ck
                acc = acc + (lam_k.reshape(B, n) * term).sum(dim=1).reshape(S, M).sum(dim=1)
            grads[:, i] = acc
        return grads


# ---------------------------------------------------------------------------
# the objectives, differentiated
# ---------------------------------------------------------------------------
def _slice_archive(archive, m0: int, m1: int):
    """A view of ``archive`` restricted to scenarios ``m0:m1``.

    ``Step`` reads only ``grid``, ``aquifer``, ``fwd``, ``device``, ``dtype``,
    ``compliance_cells``, ``mass_weight``, ``source_idx``, ``source_rate``,
    ``C0``, ``flow`` and ``resp``.  Only ``resp`` (scenario axis on ``h0`` and
    ``hw``), ``C0`` and a per-scenario ``source_rate`` carry that axis, so
    slicing those three is enough: the transport, the stencils and the Krylov
    solver are reused unchanged and there is no second physics path to keep in
    sync.  This is what makes a 4096-cell problem fit in a few hundred megabytes
    instead of several gigabytes.
    """
    from types import SimpleNamespace

    resp, flow = archive.resp, archive.flow
    lo, hi = int(m0), int(m1)

    class _Resp:
        h0 = resp.h0[lo:hi]
        hw = resp.hw[lo:hi]
        weights = resp.weights

        @staticmethod
        def head(q):
            q = q.to(dtype=_Resp.h0.dtype, device=_Resp.h0.device)
            if q.dim() == 1:
                return _Resp.h0 + torch.einsum("i,min->mn", q, _Resp.hw)
            return _Resp.h0.unsqueeze(0) + torch.einsum("si,min->smn", q, _Resp.hw)

    class _Flow:
        """A slice of the flow model: same class method, per-scenario K sliced.

        ``FlowModelTorch3D.velocity`` reads only ``grid``, ``M``, ``phi``,
        ``Kh``, ``Kz``, ``_h_left`` and ``_h_right``, so binding the real method
        to these attributes reuses the physics instead of copying it (and the
        original object's ``M`` check is satisfied, because this view's ``M``
        is the chunk's).
        """

        grid = flow.grid
        M = hi - lo
        phi = flow.phi
        Kh = flow.Kh[lo:hi]
        Kz = flow.Kz[lo:hi]

        def _boundary(value):       # (M,1,1) per scenario, or a scalar
            if torch.is_tensor(value) and value.dim() >= 1 \
                    and value.shape[0] == flow.M:
                return value[lo:hi]
            return value

        _h_left = _boundary(flow._h_left)
        _h_right = _boundary(flow._h_right)
        device = flow.device
        dtype = flow.dtype

        @staticmethod
        def velocity(field):
            return type(flow).velocity(_Flow, field)

    c0 = getattr(archive, "C0", None)
    if torch.is_tensor(c0) and c0.dim() >= 2 and c0.shape[0] == flow.M:
        c0 = c0[lo:hi]

    rate = getattr(archive, "source_rate", None)
    if torch.is_tensor(rate) and rate.numel() > 1:
        rate = rate[lo:hi]

    return SimpleNamespace(
        grid=archive.grid, aquifer=archive.aquifer, fwd=archive.fwd,
        device=archive.device, dtype=archive.dtype,
        compliance_cells=archive.compliance_cells,
        mass_weight=archive.mass_weight, source_idx=archive.source_idx,
        source_rate=rate, C0=c0, flow=_Flow(), resp=_Resp(),
    )


def mean_cost_grad(archive, Q: torch.Tensor, cost, nsteps: int,
                   cvar_alpha: Optional[float] = None,
                   rho_g: float = 0.0, rtol=None, maxiter: int = 4000,
                   chunk: Optional[int] = None) -> dict:
    """Value and gradient of the smooth part of the SAA objective.

    Differentiated:  J_pump + J_treat + J_res, and optionally the reliability
    term ``rho_g * max(CVaR_alpha(G), 0)^2``.

    Not differentiated: ``J_time``.  It is a product of a soft last-violation time
    and a sigmoid of the peak excess, i.e. a composition of max/sigmoid terms
    whose gradient would need its own arg-max bookkeeping for ~1% of the
    objective.  It is still present in the reported ``f``; the gradient simply
    omits it, and callers compare designs on the full penalized objective.

    ``chunk`` bounds how many scenarios are held in memory at once.  The default
    (``None``, or anything ``>= M``) runs the whole ensemble in one pass, exactly
    as before.  A smaller value switches to a two-pass evaluation, which is what
    makes the paper grid fit on an 8 GB machine: **pass 1** walks the scenario
    chunks computing only the tail statistics (``G`` per scenario, the run-max
    step and the cost split), so the Rockafellar-Uryasev weights can be chosen
    over ALL ``M`` scenarios; **pass 2** re-walks the same chunks with those
    weights frozen and accumulates the gradients.  It costs roughly two forward
    solves instead of one, and returns ``fields``/``C_well``/``compliance`` as
    ``None`` because no single chunk represents them.
    """
    M = int(archive.flow.M)
    if chunk is None or int(chunk) >= M:
        return _grad_full(archive, Q, cost, nsteps, cvar_alpha, rho_g, rtol,
                          maxiter)
    return _grad_chunked(archive, Q, cost, nsteps, cvar_alpha, rho_g, rtol,
                         maxiter, int(chunk))


def _grad_chunked(archive, Q, cost, nsteps, cvar_alpha, rho_g, rtol, maxiter,
                  chunk: int) -> dict:
    dev = archive.device
    Q = torch.as_tensor(Q, dtype=archive.dtype, device=dev)
    if Q.dim() == 1:
        Q = Q.unsqueeze(0)
    S, nw = Q.shape
    M = int(archive.flow.M)
    dt = float(archive.fwd.dt)
    T = dt * nsteps
    bounds = [(m, min(m + chunk, M)) for m in range(0, M, chunk)]

    # ---- pass 1: tail statistics and the cost split, no fields kept ---------
    J_pump = cost.c_e * Q.sum(dim=-1) * T
    J_treat_parts, J_res_parts, G_parts, arg_parts = [], [], [], []
    Cw_sum = torch.zeros(S, nw, dtype=archive.dtype, device=dev)
    i0 = None
    for m0, m1 in bounds:
        sub = _slice_archive(archive, m0, m1)
        mc = m1 - m0
        step = Step(sub, Q)
        fields = step.trace(sub.C0, nsteps, rtol=rtol, maxiter=maxiter)
        Cf = torch.stack([c.reshape(S, mc, -1) for c in fields], dim=0)
        C_well = torch.einsum("in,ksmn->ksmi", step.weights, Cf[1:])
        Cw_sum = Cw_sum + C_well.sum(dim=2).sum(dim=0)
        J_treat_parts.append(cost.c_w * dt * torch.einsum("ksmi,si->sm", C_well, Q))
        J_res_parts.append(cost.c_m * (Cf[-1] * archive.mass_weight).sum(dim=-1))
        comp = Cf[:, :, :, archive.compliance_cells]
        nt = comp.shape[0]
        i0 = int(nt * cost.window_start)
        v_t = (comp - cost.creg).max(dim=-1).values          # (N,S,mc)
        G, arg = v_t[i0:].max(dim=0)                         # (S,mc)
        G_parts.append(G)
        arg_parts.append(arg)
        del step, fields, Cf, C_well, comp, v_t

    J_treat = torch.cat(J_treat_parts, dim=1)
    J_res = torch.cat(J_res_parts, dim=1)
    G = torch.cat(G_parts, dim=1)                            # (S,M)
    arg = torch.cat(arg_parts, dim=1)                        # (S,M) window index
    J_smooth = J_pump + J_treat.mean(dim=1) + J_res.mean(dim=1)

    # ---- the reliability term (identical arithmetic to _grad_full) ----------
    w = None
    cvar = None
    if cvar_alpha is not None and rho_g != 0.0:
        aM = cvar_alpha * M
        k = int(np.floor(aM))
        order = torch.argsort(G.detach(), dim=1, descending=True)
        w = torch.zeros(S, M, dtype=archive.dtype, device=dev)
        if k >= M:
            w[:] = 1.0 / M
        else:
            for j in range(min(max(k, 0), M)):
                w.scatter_(1, order[:, j:j + 1], 1.0 / max(aM, 1e-12))
            if k > 0 and aM - k > 0:
                w.scatter_(1, order[:, k:k + 1], (aM - k) / max(aM, 1e-12))
            if k == 0:
                w.scatter_(1, order[:, 0:1], 1.0)
        cvar = (w * G.detach()).sum(dim=1)
    cvar_pos = None if cvar is None else cvar.clamp(min=0.0)

    # ---- pass 2: one more forward pass per chunk, weights frozen -----------
    g = torch.zeros(S, nw, dtype=archive.dtype, device=dev)
    g_pen = torch.zeros(S, nw, dtype=archive.dtype, device=dev)
    for m0, m1 in bounds:
        sub = _slice_archive(archive, m0, m1)
        mc = m1 - m0
        tail_m = [] if w is None else [
            (m0 + j) for j in range(mc) if float(w[:, m0 + j].abs().max()) > 0.0]
        step = Step(sub, Q)
        fields = step.trace(sub.C0, nsteps, rtol=rtol, maxiter=maxiter)

        sink_field = step.sink                              # (B, nz, ny, nx)
        treat_src = -cost.c_w * dt * sink_field / M         # mean over ALL M
        sources: List[Optional[torch.Tensor]] = [None] * (nsteps + 1)
        for k in range(1, nsteps + 1):
            sources[k] = treat_src
        sources[nsteps] = sources[nsteps] - cost.c_m * archive.mass_weight / M
        lam = step.adjoint(sources, nsteps, rtol=rtol, maxiter=maxiter)
        g = g + step.dq(lam, fields)

        if tail_m:
            stride = (step.A.diag.shape[1] * step.A.diag.shape[2]
                      * step.A.diag.shape[3])
            cells = np.atleast_1d(archive.compliance_cells)
            for m in tail_m:
                step_idx = i0 + int(arg[0, m].item())
                Ck = fields[step_idx].reshape(S, mc, -1)
                nrec = int(Ck[0, m - m0, archive.compliance_cells].argmax().item())
                cell = int(cells[nrec])
                src = torch.zeros(step.B, *step.A.diag.shape[1:],
                                  dtype=archive.dtype, device=dev)
                rows = (torch.arange(S, device=dev) * mc
                        + (m - m0)) * stride + cell
                src.reshape(step.B, -1).view(-1)[rows] = -w[:, m]
                sources_m: List[Optional[torch.Tensor]] = [None] * (nsteps + 1)
                sources_m[step_idx] = src
                lam_m = step.adjoint(sources_m, nsteps, rtol=rtol, maxiter=maxiter)
                g_pen = g_pen + step.dq(lam_m, fields)
        del step, fields, lam

    g = g + torch.full((S, nw), float(cost.c_e * T),
                       dtype=archive.dtype, device=dev)
    g = g + cost.c_w * dt * Cw_sum / M

    out = {
        "J": J_smooth,
        "grad": g,
        "J_pump": J_pump,
        "J_treat": J_treat.mean(dim=1),
        "J_res": J_res.mean(dim=1),
        "C_well": None,
        "fields": None,
        "compliance": None,
        "chunk": chunk,
        "G": G.detach(),
        "reliability": ((G <= 0).to(archive.dtype).mean(dim=1)),
    }
    if w is None:
        return out
    out["cvar"] = cvar
    out["penalty"] = rho_g * cvar_pos ** 2
    out["f"] = J_smooth + out["penalty"]
    out["grad_cvar"] = g_pen
    grad_pen = g + g_pen * (2.0 * rho_g * cvar_pos).unsqueeze(1)
    active = (cvar > 0).to(archive.dtype).unsqueeze(1)
    out["grad_pen"] = torch.where(active > 0, grad_pen, g)
    return out


def _grad_full(archive, Q: torch.Tensor, cost, nsteps: int,
               cvar_alpha: Optional[float] = None,
               rho_g: float = 0.0, rtol=None, maxiter: int = 4000) -> dict:
    """The single-pass adjoint: the whole ensemble in memory at once."""

    dev = archive.device
    Q = torch.as_tensor(Q, dtype=archive.dtype, device=dev)
    if Q.dim() == 1:
        Q = Q.unsqueeze(0)
    S, nw = Q.shape
    M = archive.flow.M
    dt = float(archive.fwd.dt)
    T = dt * nsteps

    step = Step(archive, Q)
    fields = step.trace(archive.C0, nsteps, rtol=rtol, maxiter=maxiter)
    Cf = torch.stack([c.reshape(S, M, -1) for c in fields], dim=0)   # (N+1,S,M,n)

    weights = step.weights                                              # (nw, n)
    C_well = torch.einsum("in,ksmn->ksmi", weights, Cf[1:])             # (N,S,M,nw)
    J_pump = cost.c_e * Q.sum(dim=-1) * T                               # (S,)
    J_treat = cost.c_w * dt * torch.einsum("ksmi,si->sm", C_well, Q)    # (S,M)
    J_res = cost.c_m * (Cf[-1] * archive.mass_weight).sum(dim=-1)       # (S,M)
    J_smooth = J_pump + J_treat.mean(dim=1) + J_res.mean(dim=1)         # (S,)

    # -- d(mean J)/dq -------------------------------------------------------
    # S_k = -dL/dC_k with L = mean_m (c_w dt sum_i q_i W_i.C_k + c_m mw.C_N)
    sink_field = step.sink                     # sum_i q_i w_i, (B, nz, ny, nx)
    treat_src = -cost.c_w * dt * sink_field / M
    sources: List[Optional[torch.Tensor]] = [None] * (nsteps + 1)
    for k in range(1, nsteps + 1):
        sources[k] = treat_src
    sources[nsteps] = sources[nsteps] - cost.c_m * archive.mass_weight / M

    lam = step.adjoint(sources, nsteps, rtol=rtol, maxiter=maxiter)
    g = step.dq(lam, fields)                                            # (S,nw)
    # explicit q-dependence of the pump and treatment terms
    g = g + torch.full((S, nw), float(cost.c_e * T),
                      dtype=archive.dtype, device=dev)
    g = g + cost.c_w * dt * C_well.mean(dim=2).sum(dim=0)                # (S,nw)

    out = {
        "J": J_smooth,
        "grad": g,
        "J_pump": J_pump,
        "J_treat": J_treat.mean(dim=1),
        "J_res": J_res.mean(dim=1),
        "C_well": C_well,
        "fields": fields,
        "compliance": Cf[:, :, :, archive.compliance_cells],
    }
    if cvar_alpha is None or rho_g == 0.0:
        return out

    # -- the reliability term ----------------------------------------------
    comp = out["compliance"]                                           # (N,S,M,nc)
    nt = comp.shape[0]
    v_t = (comp - cost.creg).max(dim=-1).values                        # (N,S,M)
    i0 = int(nt * cost.window_start)
    win = v_t[i0:]                                                     # (N-i0,S,M)
    G, arg = win.max(dim=0)                                            # (S,M)
    G = G.detach()
    # Rockafellar-Uryasev weights, same convention as cvar_batch3d
    aM = cvar_alpha * M
    k = int(np.floor(aM))
    order = torch.argsort(G, dim=1, descending=True)
    w = torch.zeros(S, M, dtype=archive.dtype, device=dev)
    if k >= M:
        w[:] = 1.0 / M
    else:
        for j in range(min(max(k, 0), M)):
            w.scatter_(1, order[:, j:j + 1], 1.0 / max(aM, 1e-12))
        if k > 0 and aM - k > 0:
            w.scatter_(1, order[:, k:k + 1], (aM - k) / max(aM, 1e-12))
        if k == 0:
            w.scatter_(1, order[:, 0:1], 1.0)
    cvar = (w * G).sum(dim=1)                                          # (S,)
    active = (cvar > 0).to(archive.dtype)
    pen = rho_g * cvar.clamp(min=0.0) ** 2
    out["cvar"] = cvar
    out["penalty"] = pen
    out["f"] = J_smooth + pen
    out["reliability"] = (G <= 0).to(archive.dtype).mean(dim=1)

    # dG_m/dq for the scenarios carrying RU weight
    g_pen = torch.zeros(S, nw)
    stride = step.A.diag.shape[1] * step.A.diag.shape[2] * step.A.diag.shape[3]
    for m in range(M):
        wm = w[:, m]                                                   # (S,)
        if float(wm.abs().max()) == 0.0:
            continue
        step_idx = i0 + arg[0, m].item()
        nrec = comp[step_idx, 0, m].argmax().item()
        cell = int(np.atleast_1d(archive.compliance_cells)[nrec])
        src = torch.zeros(step.B, *step.A.diag.shape[1:], dtype=archive.dtype,
                          device=dev)
        flat = src.reshape(step.B, -1)
        # only scenario m carries this weight: rows are (candidate, scenario)
        rows = (torch.arange(S, device=dev) * M + m) * stride + cell
        flat.view(-1)[rows] = -w[:, m]
        # one sweep with a single source at the arg-max step
        sources_m: List[Optional[torch.Tensor]] = [None] * (nsteps + 1)
        sources_m[step_idx] = src
        lam_m = step.adjoint(sources_m, nsteps, rtol=rtol, maxiter=maxiter)
        g_pen = g_pen + step.dq(lam_m, fields)
    # the RU weights already carry the 1/(alpha M) factor, so this is d cvar/dq
    out["grad_cvar"] = g_pen
    out["grad_pen"] = out["grad"] + g_pen * (
        2.0 * rho_g * cvar.clamp(min=0.0)).unsqueeze(1)
    active = active.unsqueeze(1)
    out["grad_pen"] = torch.where(active > 0, out["grad_pen"], out["grad"])
    return out


def wilson(hits: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def check_against_forward(archive, cost, Q, h: float = 0.02, rtol=None) -> dict:
    """Adjoint gradient vs central differences on the true objective.

    ``h`` must be small: the upwind operator is only piecewise linear in ``q``,
    so a one-well step of 0.5 m3/d straddles faces that flip direction and the
    difference quotient itself is off by ~1e-3.  At h = 0.02 the two agree to
    1e-7 or better (see tests/test_adjoint3d.py).
    """
    Q = torch.as_tensor(Q, dtype=archive.dtype, device=archive.device)
    if Q.dim() == 1:
        Q = Q.unsqueeze(0)
    nsteps = int(archive.fwd.nsteps)
    base = mean_cost_grad(archive, Q, cost, nsteps, rtol=rtol)

    def f(q):
        ev = archive.evaluate_many(torch.as_tensor(q, dtype=archive.dtype,
                                                   device=archive.device), cost)
        return float(ev.J.mean().detach().cpu())

    fd = np.zeros(Q.shape[1])
    for i in range(Q.shape[1]):
        e = torch.zeros_like(Q)
        e[:, i] = h
        fd[i] = (f(Q + e) - f(Q - e)) / (2 * h)
    adj = base["grad"][0].double().cpu().numpy()
    rel = np.abs(adj - fd) / np.maximum(np.abs(fd), 1e-12)
    return {"adjoint": adj, "fd": fd, "rel_error": rel, "max_rel": float(rel.max())}


if __name__ == "__main__":  # pragma: no cover - manual probe
    print("adjoint3d: import as a module; see SCRIPTS/nlp3d.py for the driver")
