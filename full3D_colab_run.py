#!/usr/bin/env python3
"""full3D_colab_run.py — 3D full stochastic pump-and-treat optimization, sized for Colab.

Self-contained on purpose: the reference path needs **numpy + scipy only**
(both ship in Google Colab), so it can be uploaded as a single file and run
without the rest of this repository.  An optional **batched PyTorch backend**
(``--backend torch``) is inlined in the same file for the GPU-sized
``paperGPU`` preset.  It implements the whole stochastic pipeline of
``SCRIPTS/run_optimization.py`` in three dimensions:

    O-0  deterministic forward check + well layout (partially penetrating)
    O-1  random-field archive (separable 3D Karhunen-Loève, log-normal K)
    O-2  objective / cleanup time / SAA convergence
    opt  chance-constrained SAA optimization (pattern search, multi-start)
    out-of-sample certificate on the held-out test archive

"Full" means the complete stochastic run — random conductivity fields, the
sample-average objective with CVaR chance constraints, the outer optimization
and the test certificate — not a single deterministic forward solve.

Physics (finite volume, first order)
------------------------------------
    -div(K grad h) = W                       steady Darcy flow (TPFA)
    d(phi R C)/dt + div(v C) - div(D grad C) + lam R phi C = S
with the diagonal part of the Bear dispersion tensor,
    D_xx = a_L vx^2/|v| + a_TH vy^2/|v| + a_TV vz^2/|v|,
    D_yy = a_TH vx^2/|v| + a_L vy^2/|v| + a_TV vz^2/|v|,
    D_zz = a_TV vx^2/|v| + a_TV vy^2/|v| + a_L vz^2/|v|,
and horizontal conductivity ``K_h`` with vertical anisotropy ``kv_ratio``
(``K_v = kv_ratio * K_h``).  Wells are partially penetrating: a Gaussian
footprint in (x, y) times a uniform screened interval in z.  This is the 3D
extension of ``physics/fv2d.py``; cross terms of the dispersion tensor and
density coupling are deliberately left out (see ``DOCS/3D_plan.md`` §1).

Smart dimensions
----------------
The script never assumes a fixed grid.  ``--preset smoke|quick|full|paper|paperGPU``
picks a starting size, then a one-evaluation calibration measures *this*
runtime's cost and clamps the optimization budget so the run finishes inside
``--budget`` minutes.  The presets:

    smoke     nx=12 ny=6  nz=3   nsteps=20  M=6/12    ~seconds
    quick     nx=20 ny=10 nz=5   nsteps=40  M=12/24   ~a minute
    full      nx=24 ny=12 nz=6   nsteps=80  M=24/48   ~minutes   (default)
    paper     nx=32 ny=16 nz=8   nsteps=100 M=64/128  ~tens of minutes
    paperGPU  nx=64 ny=32 nz=16  nsteps=100 M=64/128  batched-torch GPU
    paperGPU_big
              paperGPU with the second dimension quadrupled: ly=400 m,
              ny=128, 64x128x16 = 131,072 cells (200 x 400 x 20 m)
    paperGPU_2001[_level3]
              like paperGPU[_level3] but the 2001 problem: ``history_years``
              of unpumped transport (source active year 1, then removed)
              form the t=0 plume the wells must clean up

``--nx/--ny/--nz`` override the grid; ``--budget`` (minutes) is the hard wall
clock the optimizer is allowed to spend.  The vertical dimension is kept
coarse (``nz << nx``) because vertical transport is diffusive at the chosen
``alpha_tv`` and a handful of layers already captures the screen contrast.

``paperGPU`` is the GPU analogue of ``paper``: identical SAA size (M=64/128),
well count (9, i.e. an 18-candidate compass sweep) and time span
(nsteps=100), but with a 2x refinement per axis -- 64x32x16 = 32 768 cells,
8x the cells of ``paper``.  That is the geometry where a batched PyTorch
backend earns its keep: ``splu`` fill-in grows superlinearly with ``nx*ny``
(in 3D the half-bandwidth is ``nx*ny``), while a batched 7-point stencil
grows linearly in ``nnz`` and solves the whole ``S*M`` block (18 candidates
x 64 scenarios = 1152 systems) in one launch.  ``DOCS/GPU.md`` records the
2D crossover at ~3.2e3 cells and "clearly ahead" at ~1.3e4 cells; ``paperGPU``
places 3D well past that crossover at 3.3e4 cells while keeping a single
float32 ensemble comfortably inside a T4.  On the NumPy path this preset is
intentionally slow -- it exists for the batched torch backend.

Usage
-----
    # Colab cell (CPU is enough for smoke/quick/full/paper — sparse LU, not GEMM):
    #   !pip install -q numpy scipy
    #   !python -u full3D_colab_run.py --preset full --budget 20 --zip

    python full3D_colab_run.py --preset smoke            # smoke test
    python full3D_colab_run.py                           # full default
    python full3D_colab_run.py --preset paper --budget 60
    python full3D_colab_run.py --preset full --nx 28 --ny 14 --nz 7

    # paperGPU is sized for the batched torch backend (see DOCS/GPU.md):
    python full3D_colab_run.py --preset paperGPU --budget 60 --backend torch
    # 2001 problem: 5 years of unpumped transport define the t=0 plume;
    # the source is removed and the optimizer minimizes expected cleanup cost
    python full3D_colab_run.py --preset paperGPU_2001_level3 --backend torch \
        --dtype float32 --budget 90 --n-starts 3
    # on a Colab GPU runtime (auto selects CUDA, float32 for throughput):
    python full3D_colab_run.py --preset paperGPU --backend torch --dtype float32
    # CPU parity check of the torch path (slow, for verification):
    python full3D_colab_run.py --preset quick --backend torch --device cpu
    # 1D slices through q* after a torch run (how the 9D optimum is understood):
    python full3D_colab_run.py --preset paperGPU --backend torch --slices1d

Backends
--------
``--backend numpy`` (default) is the exact SciPy ``splu`` reference.
``--backend torch`` keeps the same seven-point discretisation but evaluates it
matrix-free, batched over ``S`` candidates x ``M`` scenarios on the device
(``--device auto|cuda|cpu``, ``--dtype float32|float64``, ``--krylov-rtol`` /
``--krylov-maxiter``).  Darcy flow uses batched CG; the implicit-Euler
transport uses batched BiCGSTAB with warm starts.  The pattern search runs one
compass sweep per batched call, which is where the GPU wins at ``paperGPU``
scale.

Outputs (under ``out3d_colab/<run_id>/``): ``metrics.json`` (gates + policy),
``policy.json``, ``run_config.json``, figures (if matplotlib is present), an
optional ``colab3d_results.zip`` with ``--zip``, and ``slices1d/`` with
``--slices1d`` (coordinate / scale / equal-split / active-split slices).

Exit status: 0 on success, 2 on a usage/preflight error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

try:  # optional batched GPU backend; the NumPy/splu path never needs it
    import torch
    _HAS_TORCH = True
except Exception:  # pragma: no cover - torch is optional
    torch = None
    _HAS_TORCH = False

try:  # rule 0: heavy simulations never run on this laptop (see AGENTS.md)
    import local_guard as _local_guard
except ImportError:  # single-file shipment to a runtime: nothing to guard
    _local_guard = None

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
EPS = 1e-30


def log(msg: str) -> None:
    print(f"[3d] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def cvar(x, alpha: float) -> float:
    """Empirical CVaR at level ``1-alpha`` (Rockafellar–Uryasev)."""
    x = np.asarray(x, dtype=float).ravel()
    M = x.size
    if M == 0:
        return 0.0
    xs = np.sort(x)[::-1]
    aM = alpha * M
    k = int(np.floor(aM))
    if k <= 0:
        return float(xs[0])
    if k >= M:
        return float(xs.mean())
    return float((xs[:k].sum() + (aM - k) * xs[k]) / aM)


# ---------------------------------------------------------------------------
# 3D geometry and aquifer
# ---------------------------------------------------------------------------
@dataclass
class Grid3D:
    """Rectangular cell-centred 3D grid.  Fields use shape ``(nz, ny, nx)``."""

    nx: int
    ny: int
    nz: int
    lx: float
    ly: float
    lz: float
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2 or self.nz < 1:
            raise ValueError("grid needs at least 2x2x1 cells")
        if self.lx <= 0 or self.ly <= 0 or self.lz <= 0:
            raise ValueError("domain lengths must be positive")

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return self.ly / self.ny

    @property
    def dz(self) -> float:
        return self.lz / self.nz

    @property
    def n(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def cell_volume(self) -> float:
        return self.dx * self.dy * self.dz

    def index(self, x, y, z) -> int:
        i = int(np.floor((float(x) - self.x0) / self.dx))
        j = int(np.floor((float(y) - self.y0) / self.dy))
        k = int(np.floor((float(z) - self.z0) / self.dz))
        i = min(max(i, 0), self.nx - 1)
        j = min(max(j, 0), self.ny - 1)
        k = min(max(k, 0), self.nz - 1)
        return k * self.nx * self.ny + j * self.nx + i

    def indices(self, xs, ys, zs) -> np.ndarray:
        xs = np.atleast_1d(np.asarray(xs, dtype=float))
        ys = np.atleast_1d(np.asarray(ys, dtype=float))
        zs = np.atleast_1d(np.asarray(zs, dtype=float))
        i = np.clip(np.floor((xs - self.x0) / self.dx).astype(int), 0, self.nx - 1)
        j = np.clip(np.floor((ys - self.y0) / self.dy).astype(int), 0, self.ny - 1)
        k = np.clip(np.floor((zs - self.z0) / self.dz).astype(int), 0, self.nz - 1)
        return k * self.nx * self.ny + j * self.nx + i

    def cell_centre(self, idx: int) -> tuple[float, float, float]:
        k, j, i = np.unravel_index(int(idx), (self.nz, self.ny, self.nx))
        return (
            self.x0 + (i + 0.5) * self.dx,
            self.y0 + (j + 0.5) * self.dy,
            self.z0 + (k + 0.5) * self.dz,
        )

    def centres(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        y = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        z = self.z0 + (np.arange(self.nz) + 0.5) * self.dz
        return np.meshgrid(x, y, z, indexing="ij")


@dataclass
class Aquifer3D:
    """3D aquifer.  ``K`` is the *horizontal* conductivity, shape ``(nz,ny,nx)``."""

    K: np.ndarray
    kv_ratio: float = 1.0
    phi: float = 0.30
    R: float = 1.0
    alpha_l: float = 5.0
    alpha_th: float = 0.5
    alpha_tv: float = 0.05
    decay: float = 0.0

    def __post_init__(self) -> None:
        if self.K.ndim != 3:
            raise ValueError("K must have shape (nz, ny, nx)")
        self.phi = float(self.phi)


# ---------------------------------------------------------------------------
# Separable 3D Karhunen–Loève log-conductivity
# ---------------------------------------------------------------------------
def _eig_1d(L: float, ell: float, n: int):
    """Discrete 1D Neumann eigenpairs of the exponential covariance.

    The integral operator ``(T f)_i = sum_j exp(-|x_i-x_j|/ell) f_j dx`` is
    diagonalised directly (midpoint quadrature), so retained variance is
    measured against the actual discretised field.
    """
    x = (np.arange(n) + 0.5) * L / n
    dx = L / n
    C = np.exp(-np.abs(x[:, None] - x[None, :]) / ell)
    nu, V = np.linalg.eigh(C * dx)
    order = np.argsort(nu)[::-1]
    nu = np.clip(nu[order], 0.0, None)
    phi = V[:, order].T / np.sqrt(dx)
    # LAPACK leaves the sign of an eigenvector arbitrary and different
    # BLAS/LAPACK builds (and even numpy versions) pick different signs, which
    # made the SAME scenario seed sample a DIFFERENT K field on a laptop and on
    # a Colab VM.  Fix the sign with a deterministic asymmetric functional: a
    # fixed pseudo-random weight vector (a symmetric functional such as the
    # first entry or the max-abs entry ties on Neumann cosine modes).
    w = np.random.default_rng(12345).standard_normal(n)
    sg = np.sign(phi @ w)
    sg[sg == 0] = 1.0
    phi = phi * sg[:, None]
    return nu, phi


class KL3D:
    """Log-normal K via a separable 3D KL expansion (Kronecker eigenmodes)."""

    def __init__(self, grid, sigma, ell_x, ell_y, ell_z, n_kl=0, k0=10.0,
                 kv_ratio=1.0, target_variance=0.95, n_kl_cap: int = 4096):
        self.grid = grid
        self.sigma = sigma
        self.k0 = k0
        self.kv_ratio = kv_ratio
        nu_x, phi_x = _eig_1d(grid.lx, ell_x, grid.nx)
        nu_y, phi_y = _eig_1d(grid.ly, ell_y, grid.ny)
        nu_z, phi_z = _eig_1d(grid.lz, ell_z, grid.nz)
        # 3D eigenvalues are products of the 1D eigenvalues (separable covariance)
        lam = (nu_x[:, None, None] * nu_y[None, :, None] * nu_z[None, None, :])
        total = float(lam.sum())
        flat = np.sort(lam.ravel())[::-1]
        cum = np.cumsum(flat) / total
        if n_kl is None or n_kl <= 0:
            n_kl = int(np.searchsorted(cum, target_variance) + 1)
        n_kl = int(min(n_kl, flat.size, n_kl_cap))
        order = np.argsort(lam.ravel())[::-1][:n_kl]
        ix, iy, iz = np.unravel_index(order, lam.shape)
        self.nu_x, self.phi_x = nu_x, phi_x
        self.nu_y, self.phi_y = nu_y, phi_y
        self.nu_z, self.phi_z = nu_z, phi_z
        self.ix, self.iy, self.iz = ix, iy, iz
        self.weights = lam[ix, iy, iz]
        self.retained = float(self.weights.sum() / total)
        self.n_kl = n_kl
        self.scale = self.sigma * np.sqrt(self.weights)
        self._px = phi_x[ix, :]  # (n_kl, nx)
        self._py = phi_y[iy, :]  # (n_kl, ny)
        self._pz = phi_z[iz, :]  # (n_kl, nz)
        self.k_min = self.k0 * np.exp(-3.5 * self.sigma)
        self.k_max = self.k0 * np.exp(3.5 * self.sigma)

    def log_field(self, coeffs: np.ndarray) -> np.ndarray:
        c = self.scale * np.asarray(coeffs, dtype=float).ravel()
        if c.size != self.n_kl:
            raise ValueError("wrong number of KL coefficients")
        # G[z, y, x] = sum_l c_l * pz[l,z] * py[l,y] * px[l,x]
        # Contract over the modes with BLAS instead of letting einsum loop:
        # per mode block, T[l] = py[l] (x) px[l] and U[l] = c_l pz[l], then
        # G += U^T T.  Same sum, reassociated, so the result differs only at
        # round-off; ~10x faster when n_kl is large (big domains need many
        # modes to hold 95% of the log-K variance).
        nz, ny, nx = self.grid.nz, self.grid.ny, self.grid.nx
        G = np.zeros((nz, ny * nx))
        block = max(1, int(64e6 / (8.0 * ny * nx)))  # ~64 MB of factors
        for lo in range(0, self.n_kl, block):
            hi = min(lo + block, self.n_kl)
            T = (self._py[lo:hi, :, None]
                 * self._px[lo:hi, None, :]).reshape(hi - lo, ny * nx)
            U = c[lo:hi, None] * self._pz[lo:hi, :]
            G += U.T @ T
        return G.reshape(nz, ny, nx)

    def conductivity(self, coeffs: np.ndarray):
        G = self.log_field(coeffs)
        K = self.k0 * np.exp(G)
        clamped = np.clip(K, self.k_min, self.k_max)
        frac = float(np.mean(clamped != K))
        return clamped, frac


@dataclass
class Scenario3D:
    seed: int
    coeffs: np.ndarray
    K: np.ndarray
    clamp_fraction: float = 0.0
    source_scale: float = 1.0
    gradient_scale: float = 1.0


def sample_scenarios(grid, kl, seeds, random_source=False, random_gradient=False):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        coeffs = rng.standard_normal(kl.n_kl)
        K, frac = kl.conductivity(coeffs)
        ss = float(np.exp(rng.normal(0.0, 0.2))) if random_source else 1.0
        gs = float(np.exp(rng.normal(0.0, 0.1))) if random_gradient else 1.0
        out.append(Scenario3D(seed, coeffs, K, frac, ss, gs))
    return out


# ---------------------------------------------------------------------------
# Wells (partially penetrating)
# ---------------------------------------------------------------------------
def gaussian_well_weights_3d(grid, x, y, z_top, z_bot, eps_cells=1.5,
                             truncate=4.0) -> np.ndarray:
    """Normalised well kernel: Gaussian in (x,y), uniform over the z-screen."""
    X, Y, Z = grid.centres()
    sx = max(eps_cells, 0.25) * grid.dx
    sy = max(eps_cells, 0.25) * grid.dy
    w = np.exp(-(((X - x) ** 2) / (2 * sx ** 2) + ((Y - y) ** 2) / (2 * sy ** 2)))
    w[w < np.exp(-0.5 * truncate ** 2)] = 0.0
    in_screen = (Z >= z_bot) & (Z <= z_top)
    w = w * in_screen
    s = w.sum()
    if s <= 0:
        w = np.zeros(grid.n)
        w[grid.index(x, y, 0.5 * (z_top + z_bot))] = 1.0
        return w
    return (w / s).ravel()


def _hex_points(centroid, spacing, n):
    """Hexagonal lattice points around ``centroid``, closest ``n`` returned."""
    lo, hi = -3.0, 3.0
    ii = np.arange(lo, hi + 1)
    jj = np.arange(lo, hi + 1)
    I, J = np.meshgrid(ii, jj)
    pts = np.column_stack([
        centroid[0] + spacing * (I.ravel() + 0.5 * J.ravel()),
        centroid[1] + spacing * (np.sqrt(3.0) / 2.0) * J.ravel(),
    ])
    d = np.linalg.norm(pts - np.asarray(centroid)[None, :], axis=1)
    return pts[np.argsort(d)[:n]]


def place_wells_3d(grid, plume_xy, n_wells, z_top, z_bot, seed=0) -> np.ndarray:
    """Hex well layout clipped to the domain; fixed screened interval in z."""
    plume_xy = np.atleast_2d(np.asarray(plume_xy, dtype=float))
    centroid = plume_xy.mean(axis=0)
    area = max(len(plume_xy), 1) * grid.dx * grid.dy
    spacing = np.sqrt(2.0 * area / (np.sqrt(3.0) * max(n_wells, 1)))
    pts = _hex_points(centroid, spacing, n_wells)
    lo_x, hi_x = grid.x0 + 0.5 * grid.dx, grid.x0 + grid.lx - 0.5 * grid.dx
    lo_y, hi_y = grid.y0 + 0.5 * grid.dy, grid.y0 + grid.ly - 0.5 * grid.dy
    pts[:, 0] = np.clip(pts[:, 0], lo_x, hi_x)
    pts[:, 1] = np.clip(pts[:, 1], lo_y, hi_y)
    return np.column_stack([pts, np.full(n_wells, z_top), np.full(n_wells, z_bot)])


# ---------------------------------------------------------------------------
# Steady 3D Darcy flow (TPFA)
# ---------------------------------------------------------------------------
class FlowModel3D:
    """Steady Darcy flow with linear well superposition (one LU reuse)."""

    def __init__(self, grid, aquifer, h_left=0.0, h_right=0.0) -> None:
        if aquifer.K.shape != (grid.nz, grid.ny, grid.nx):
            raise ValueError("K shape does not match the grid")
        self.grid = grid
        self.aquifer = aquifer
        self.h_left = float(h_left)
        self.h_right = float(h_right)
        self.Kh = np.asarray(aquifer.K, dtype=float)
        self.Kz = self.Kh * aquifer.kv_ratio
        self.phi = aquifer.phi
        self.A, self.rhs_const = self._build_matrix()
        self._lu = splu(self.A.tocsc())

    def _build_matrix(self):
        g = self.grid
        nz, ny, nx, n = g.nz, g.ny, g.nx, g.n
        idx = np.arange(n).reshape(nz, ny, nx)
        dx, dy, dz = g.dx, g.dy, g.dz
        diag = np.zeros(n)
        rows, cols, vals = [], [], []

        def hmean(a, b):
            return 2.0 * a * b / (a + b)

        # interior x faces
        Kf = hmean(self.Kh[:, :, :-1], self.Kh[:, :, 1:])
        cx = Kf * (dy * dz) / dx
        L, R = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
        diag[L] += cx.ravel()
        diag[R] += cx.ravel()
        rows += [R, L]
        cols += [L, R]
        vals += [-cx.ravel(), -cx.ravel()]

        # interior y faces
        Kf = hmean(self.Kh[:, :-1, :], self.Kh[:, 1:, :])
        cy = Kf * (dx * dz) / dy
        U, D = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()
        diag[U] += cy.ravel()
        diag[D] += cy.ravel()
        rows += [D, U]
        cols += [U, D]
        vals += [-cy.ravel(), -cy.ravel()]

        # interior z faces (vertical anisotropy)
        Kf = hmean(self.Kz[:-1], self.Kz[1:])
        cz = Kf * (dx * dy) / dz
        B, T = idx[:-1].ravel(), idx[1:].ravel()
        diag[B] += cz.ravel()
        diag[T] += cz.ravel()
        rows += [T, B]
        cols += [B, T]
        vals += [-cz.ravel(), -cz.ravel()]

        # Dirichlet x boundaries (half-cell distance)
        rhs = np.zeros(n)
        cxL = 2.0 * self.Kh[:, :, 0] * (dy * dz) / dx
        cxR = 2.0 * self.Kh[:, :, -1] * (dy * dz) / dx
        diag[idx[:, :, 0].ravel()] += cxL.ravel()
        rhs[idx[:, :, 0].ravel()] += (cxL * self.h_left).ravel()
        diag[idx[:, :, -1].ravel()] += cxR.ravel()
        rhs[idx[:, :, -1].ravel()] += (cxR * self.h_right).ravel()

        rows.append(np.arange(n))
        cols.append(np.arange(n))
        vals.append(diag)
        A = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        ).tocsr()
        return A, rhs

    def solve(self, f=None) -> np.ndarray:
        rhs = self.rhs_const.copy()
        if f is not None:
            rhs = rhs + np.asarray(f, dtype=float).ravel()
        return self._lu.solve(rhs)

    def solve_perturbation(self, f: np.ndarray) -> np.ndarray:
        return self._lu.solve(np.asarray(f, dtype=float).ravel())

    def release_factorization(self) -> None:
        self._lu = None
        self.A = None

    def velocity(self, h: np.ndarray):
        """Face-centred seepage velocity ``v = -K grad(h) / phi``."""
        g = self.grid
        nz, ny, nx = g.nz, g.ny, g.nx
        h2 = np.asarray(h, dtype=float).reshape(nz, ny, nx)
        phi = self.phi

        def hmean(a, b):
            return 2.0 * a * b / (a + b)

        vx = np.zeros((nz, ny, nx + 1))
        Kf = hmean(self.Kh[:, :, :-1], self.Kh[:, :, 1:])
        vx[:, :, 1:nx] = -Kf * (h2[:, :, 1:] - h2[:, :, :-1]) / g.dx / phi
        vx[:, :, 0] = -self.Kh[:, :, 0] * (h2[:, :, 0] - self.h_left) / (0.5 * g.dx) / phi
        vx[:, :, nx] = -self.Kh[:, :, -1] * (self.h_right - h2[:, :, -1]) / (0.5 * g.dx) / phi

        vy = np.zeros((nz, ny + 1, nx))
        Kf = hmean(self.Kh[:, :-1, :], self.Kh[:, 1:, :])
        vy[:, 1:ny, :] = -Kf * (h2[:, 1:, :] - h2[:, :-1, :]) / g.dy / phi
        # top/bottom y faces: no-flow -> zero flux

        vz = np.zeros((nz + 1, ny, nx))
        Kf = hmean(self.Kz[:-1], self.Kz[1:])
        vz[1:nz, :, :] = -Kf * (h2[1:, :, :] - h2[:-1, :, :]) / g.dz / phi
        # top/bottom z faces: no-flow -> zero flux

        return vx, vy, vz


@dataclass
class FlowResponses3D:
    h0: np.ndarray
    hw: np.ndarray
    weights: np.ndarray
    well_specs: np.ndarray

    def head(self, q: Sequence[float]) -> np.ndarray:
        q = np.asarray(q, dtype=float).ravel()
        if q.size != self.hw.shape[0]:
            raise ValueError("q has the wrong length")
        return self.h0 + q @ self.hw


def flow_responses_3d(flow: FlowModel3D, well_specs, eps_cells=1.5) -> FlowResponses3D:
    well_specs = np.atleast_2d(np.asarray(well_specs, dtype=float))
    weights = np.vstack([
        gaussian_well_weights_3d(flow.grid, x, y, zt, zb, eps_cells)
        for x, y, zt, zb in well_specs
    ])
    h0 = flow.solve()
    hw = np.vstack([flow.solve_perturbation(-weights[i]) for i in range(weights.shape[0])])
    return FlowResponses3D(h0, hw, weights, well_specs)


# ---------------------------------------------------------------------------
# Transport operators
# ---------------------------------------------------------------------------
def _face_contribs(u, d, a, pu, pd, diag, rows, cols, vals):
    """Upwind contributions across a face; ``a`` is the signed volume flux.

    Positive ``a`` flows from cell ``u`` (upwind) into cell ``d`` (downwind).
    """
    a = np.asarray(a, dtype=float).ravel()
    u = np.asarray(u).ravel()
    d = np.asarray(d).ravel()
    pu = np.asarray(pu, dtype=float).ravel()
    pd = np.asarray(pd, dtype=float).ravel()
    pos = a >= 0.0
    if np.any(pos):
        diag[u[pos]] += pu[pos] * a[pos]
        rows.append(d[pos])
        cols.append(u[pos])
        vals.append(-pu[pos] * a[pos])
    neg = ~pos
    if np.any(neg):
        diag[d[neg]] += pd[neg] * (-a[neg])
        rows.append(u[neg])
        cols.append(d[neg])
        vals.append(-pd[neg] * (-a[neg]))


def advection_operator_3d(grid, vx, vy, vz, phi) -> sp.csr_matrix:
    """First-order upwind advection ``div(phi v C)`` in 3D."""
    g = grid
    nz, ny, nx, n = g.nz, g.ny, g.nx, g.n
    idx = np.arange(n).reshape(nz, ny, nx)
    p = np.full(n, float(phi))
    P = p[idx]
    diag = np.zeros(n)
    rows, cols, vals = [], [], []

    # interior x faces
    a = vx[:, :, 1:nx] * (g.dy * g.dz)
    _face_contribs(idx[:, :, :-1], idx[:, :, 1:], a,
                   P[:, :, :-1], P[:, :, 1:], diag, rows, cols, vals)
    # interior y faces
    a = vy[:, 1:ny, :] * (g.dx * g.dz)
    _face_contribs(idx[:, :-1, :], idx[:, 1:, :], a,
                   P[:, :-1, :], P[:, 1:, :], diag, rows, cols, vals)
    # interior z faces
    a = vz[1:nz, :, :] * (g.dx * g.dy)
    _face_contribs(idx[:-1], idx[1:], a,
                   P[:-1], P[1:], diag, rows, cols, vals)

    # x-boundary outflow (inflow has C = 0)
    v = vx[:, :, 0]
    m = v < 0.0
    if np.any(m):
        c = idx[:, :, 0][m]
        diag[c] += -P[:, :, 0][m] * v[m] * (g.dy * g.dz)
    v = vx[:, :, -1]
    m = v > 0.0
    if np.any(m):
        c = idx[:, :, -1][m]
        diag[c] += P[:, :, -1][m] * v[m] * (g.dy * g.dz)

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    return sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()


def face_dispersion_3d(grid, aquifer, vx, vy, vz):
    """Face conductances of the (diagonal) Bear dispersion tensor."""
    g = grid
    nz, ny, nx = g.nz, g.ny, g.nx
    vxc = 0.5 * (vx[:, :, :-1] + vx[:, :, 1:])
    vyc = 0.5 * (vy[:, :-1, :] + vy[:, 1:, :])
    vzc = 0.5 * (vz[:-1, :, :] + vz[1:, :, :])
    speed = np.sqrt(vxc ** 2 + vyc ** 2 + vzc ** 2)
    speed = np.maximum(speed, 1e-12)
    al, ath, atv = aquifer.alpha_l, aquifer.alpha_th, aquifer.alpha_tv
    Dxx = al * vxc ** 2 / speed + ath * vyc ** 2 / speed + atv * vzc ** 2 / speed
    Dyy = ath * vxc ** 2 / speed + al * vyc ** 2 / speed + atv * vzc ** 2 / speed
    Dzz = atv * vxc ** 2 / speed + atv * vyc ** 2 / speed + al * vzc ** 2 / speed
    phi = aquifer.phi
    gx = phi * 0.5 * (Dxx[:, :, :-1] + Dxx[:, :, 1:]) * (g.dy * g.dz) / g.dx
    gy = phi * 0.5 * (Dyy[:, :-1, :] + Dyy[:, 1:, :]) * (g.dx * g.dz) / g.dy
    gz = phi * 0.5 * (Dzz[:-1, :, :] + Dzz[1:, :, :]) * (g.dx * g.dy) / g.dz
    return gx, gy, gz


def dispersion_operator_3d(grid, gx, gy, gz) -> sp.csr_matrix:
    g = grid
    nz, ny, nx, n = g.nz, g.ny, g.nx, g.n
    idx = np.arange(n).reshape(nz, ny, nx)
    diag = np.zeros(n)
    rows, cols, vals = [], [], []

    L, R = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
    gg = gx.ravel()
    diag[L] += gg
    diag[R] += gg
    rows += [R, L]
    cols += [L, R]
    vals += [-gg, -gg]

    U, D = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()
    gg = gy.ravel()
    diag[U] += gg
    diag[D] += gg
    rows += [D, U]
    cols += [U, D]
    vals += [-gg, -gg]

    B, T = idx[:-1].ravel(), idx[1:].ravel()
    gg = gz.ravel()
    diag[B] += gg
    diag[T] += gg
    rows += [T, B]
    cols += [B, T]
    vals += [-gg, -gg]

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    return sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()


@dataclass
class TransportResult3D:
    times: np.ndarray
    C_well: np.ndarray
    C_record: Optional[np.ndarray]
    record_cells: Optional[np.ndarray]
    C_final: np.ndarray
    mass: dict
    # snapshots for the plume movie; empty unless ``capture_n`` was requested.
    C_frames: list = field(default_factory=list)
    frame_times: Optional[np.ndarray] = None


def transport_run_3d(grid, aquifer, flow, resp, q, dt, nsteps,
                     source_idx=None, source_rate=0.0, source_steps=None,
                     c_init=None, record_cells=None,
                     disp_ref=None, capture_n=0) -> TransportResult3D:
    """Implicit-Euler transport for one scenario.

    ``capture_n > 0`` keeps that many snapshots of the concentration field (evenly
    spaced over the time loop, including the final state) on the result as
    ``C_frames`` / ``frame_times``.  This exists so a movie can be rendered from
    *the same* iterates the objective used, instead of re-running the transport
    and hoping the two agree.
    """
    q = np.asarray(q, dtype=float).ravel()
    nw = q.size
    if resp.hw.shape[0] != nw:
        raise ValueError("q length does not match the number of wells")
    g = grid
    nz, ny, nx, n = g.nz, g.ny, g.nx, g.n
    phi = aquifer.phi
    V = g.cell_volume
    st = aquifer.R * phi * V / dt
    decay = aquifer.decay * aquifer.R * phi * V

    if disp_ref is None:
        vx0, vy0, vz0 = flow.velocity(resp.h0)
    else:
        vx0, vy0, vz0 = disp_ref
    gx, gy, gz = face_dispersion_3d(grid, aquifer, vx0, vy0, vz0)
    Adisp = dispersion_operator_3d(grid, gx, gy, gz)

    h = resp.head(q)
    vx, vy, vz = flow.velocity(h)
    Aadv = advection_operator_3d(grid, vx, vy, vz, phi)
    sink = q @ resp.weights
    A = (Aadv + Adisp + sp.diags(st + decay + sink)).tocsc()
    lu = splu(A)

    C = np.zeros(n) if c_init is None else np.asarray(c_init, dtype=float).ravel().copy()
    if C.size != n:
        raise ValueError("c_init has the wrong size")

    if record_cells is not None:
        record_cells = np.atleast_1d(np.asarray(record_cells, dtype=int))
    C_rec = np.zeros((nsteps, 0 if record_cells is None else record_cells.size))
    C_well = np.zeros((nsteps, nw))

    src = np.zeros(n)
    if source_idx is not None and source_rate != 0.0:
        src[int(source_idx)] = float(source_rate)

    # snapshot schedule: evenly spaced steps, always including the last one
    cap_steps: set = set()
    if capture_n and capture_n > 0:
        k_n = min(int(capture_n), nsteps)
        cap_steps = {int(round(v)) - 1 for v in
                     np.linspace(1, nsteps, k_n)}   # 0-based index of the step
        cap_steps = {min(max(k, 0), nsteps - 1) for k in cap_steps}
    frames: list = []
    frame_times: list = []

    mass_total = np.zeros(nsteps + 1)
    mass_source = np.zeros(nsteps + 1)
    mass_well = np.zeros(nsteps + 1)
    mass_out = np.zeros(nsteps + 1)
    mass_decay = np.zeros(nsteps + 1)
    mass_total[0] = float(np.sum(phi * aquifer.R * C) * V)

    for k in range(nsteps):
        active = src if (source_steps is None or k < source_steps) else 0.0
        C = lu.solve(st * C + active)
        C_well[k] = resp.weights @ C
        if record_cells is not None:
            C_rec[k] = C[record_cells]
        if k in cap_steps:
            frames.append(C.reshape(nz, ny, nx).copy())
            frame_times.append((k + 1) * dt)

        Cc = C.reshape(nz, ny, nx)
        mass_total[k + 1] = float(np.sum(phi * aquifer.R * C) * V)
        mass_source[k + 1] = mass_source[k] + float(np.sum(active)) * dt
        mass_well[k + 1] = mass_well[k] + float(np.dot(C, sink)) * dt
        out = 0.0
        out += float(np.sum(np.maximum(-vx[:, :, 0], 0.0) * phi * Cc[:, :, 0])) * (g.dy * g.dz)
        out += float(np.sum(np.maximum(vx[:, :, -1], 0.0) * phi * Cc[:, :, -1])) * (g.dy * g.dz)
        mass_out[k + 1] = mass_out[k] + out * dt
        mass_decay[k + 1] = mass_decay[k] + float(np.sum(decay * C)) * dt

    mass = {
        "total": mass_total,
        "source": mass_source,
        "well": mass_well,
        "outflow": mass_out,
        "decay": mass_decay,
    }
    return TransportResult3D(
        times=np.arange(nsteps + 1) * dt,
        C_well=C_well,
        C_record=C_rec if record_cells is not None else None,
        record_cells=record_cells,
        C_final=C.copy(),
        mass=mass,
        C_frames=frames,
        frame_times=np.asarray(frame_times, dtype=float) if frames else None,
    )


# ---------------------------------------------------------------------------
# Objective (cleanup time + cost)
# ---------------------------------------------------------------------------
@dataclass
class CostConfig3D:
    c_e: float = 1.0
    c_w: float = 1.0
    c_m: float = 1.0
    c_tau: float = 1.0
    c_fail: float = 10.0
    creg: float = 1.0
    window_start: float = 0.8
    h_min: float = -10.0
    eps_time: float = 0.05
    alpha: float = 0.05
    alpha_h: float = 0.01


def cleanup_time(v: np.ndarray, dt: float, T: float) -> tuple[float, bool]:
    v = np.asarray(v, dtype=float)
    idx = np.nonzero(v > 0.0)[0]
    if idx.size == 0:
        return 0.0, False
    last = int(idx[-1])
    return float((last + 1) * dt), bool(last == v.size - 1)


def soft_last_violation(v: np.ndarray, dt: float, eps: float):
    v = np.asarray(v, dtype=float).ravel()
    nt = v.size
    s = sigmoid(v / eps)
    ds = s * (1.0 - s) / eps
    t = (np.arange(nt) + 1) * dt
    R = np.ones(nt + 1)
    for n in range(nt - 1, -1, -1):
        R[n] = R[n + 1] * (1.0 - s[n])
    tau = float(np.sum(t * s * R[1:]))
    return tau


def scenario_objective_3d(grid, aquifer, res, q, h_obs, dt, T, cfg) -> dict:
    q = np.asarray(q, dtype=float).ravel()
    C_comp = res.C_record
    if C_comp is None:
        raise ValueError("transport result has no compliance record")
    nt = C_comp.shape[0]
    v_t = np.max(C_comp - cfg.creg, axis=1)
    i0 = int(np.floor(cfg.window_start * nt))
    G = float(np.max(v_t[i0:])) if i0 < nt else 0.0
    H = float(np.min(h_obs - cfg.h_min))
    tau_c, failed = cleanup_time(v_t, dt, T)

    J_pump = cfg.c_e * float(np.sum(q)) * T
    J_treat = cfg.c_w * float(np.sum(res.C_well * q[None, :]) * dt)
    J_res = cfg.c_m * float(np.sum(aquifer.R * aquifer.phi * res.C_final) * grid.cell_volume)

    eps = max(cfg.eps_time * cfg.creg, 1e-12)
    tau_soft = soft_last_violation(v_t, dt, eps)
    zmax = float(np.max(v_t) / eps)
    J_time = cfg.c_tau * tau_soft + cfg.c_fail * float(sigmoid(zmax))

    J = J_pump + J_treat + J_res + J_time
    m = res.mass
    bal = (m["total"][-1] - m["total"][0]
           - (m["source"][-1] - m["well"][-1] - m["outflow"][-1] - m["decay"][-1]))
    denom = max(abs(m["source"][-1]), abs(m["total"][0]), 1e-30)
    mass_err = float(bal / denom)
    return {
        "J": J, "J_pump": J_pump, "J_treat": J_treat, "J_res": J_res, "J_time": J_time,
        "G": G, "H": H, "tau_c": tau_c, "failed": bool(failed),
        "v_t": v_t, "C_comp": C_comp, "C_well": res.C_well, "C_final": res.C_final,
        "mass_balance_error": mass_err,
    }


# ---------------------------------------------------------------------------
# Scenario archive (SAA)
# ---------------------------------------------------------------------------
@dataclass
class ForwardConfig3D:
    dt: float = 36.5
    nsteps: int = 60
    grad: float = 1e-3
    source_xyz: tuple = (30.0, 50.0, 10.0)
    source_q: float = 10.0
    source_c: float = 100.0
    source_days: float = 365.0
    history_years: float = 0.0
    compliance_xyz: Sequence = ((185.0, 50.0, 10.0),)
    obs_xyz: Sequence = ((100.0, 50.0, 10.0),)
    eps_well: float = 1.5

    @property
    def T(self) -> float:
        return self.dt * self.nsteps

    @property
    def source_steps(self) -> int:
        return max(int(round(self.source_days / self.dt)), 1)

    @property
    def spinup_steps(self) -> int:
        """History mode (the 2001 problem): steps of unpumped transport that
        form the t=0 plume.  Zero unless ``history_years > 0``."""
        if self.history_years <= 0.0:
            return 0
        return max(int(round(self.history_years * 365.0 / self.dt)), 1)


@dataclass
class ScenarioProblem3D:
    scenario: Scenario3D
    flow: FlowModel3D
    resp: FlowResponses3D
    source_idx: int
    source_rate: float
    c0: Optional[np.ndarray] = None


class Archive3D:
    def __init__(self, grid, aquifer, well_specs, scenarios, fwd: ForwardConfig3D):
        self.grid = grid
        self.aquifer = aquifer
        self.well_specs = np.atleast_2d(np.asarray(well_specs, dtype=float))
        self.fwd = fwd
        self.scenarios = list(scenarios)
        self.compliance_cells = grid.indices(
            [p[0] for p in fwd.compliance_xyz],
            [p[1] for p in fwd.compliance_xyz],
            [p[2] for p in fwd.compliance_xyz],
        )
        self.obs_cells = grid.indices(
            [p[0] for p in fwd.obs_xyz],
            [p[1] for p in fwd.obs_xyz],
            [p[2] for p in fwd.obs_xyz],
        )
        self.source_idx = grid.index(*fwd.source_xyz)
        self.problems: list[ScenarioProblem3D] = []
        self._build()

    def _build(self):
        for s in self.scenarios:
            aq = Aquifer3D(
                K=s.K, kv_ratio=self.aquifer.kv_ratio, phi=self.aquifer.phi,
                R=self.aquifer.R, alpha_l=self.aquifer.alpha_l,
                alpha_th=self.aquifer.alpha_th, alpha_tv=self.aquifer.alpha_tv,
                decay=self.aquifer.decay,
            )
            h_left = self.fwd.grad * self.grid.lx * s.gradient_scale
            flow = FlowModel3D(self.grid, aq, h_left=h_left, h_right=0.0)
            resp = flow_responses_3d(flow, self.well_specs, self.fwd.eps_well)
            flow.release_factorization()
            rate = self.fwd.source_q * self.fwd.source_c * s.source_scale
            prob = ScenarioProblem3D(s, flow, resp, self.source_idx, rate)
            if self.fwd.history_years > 0.0:
                # 2001 problem: the plume formed over ``history_years`` of
                # unpumped transport (source active for its usual window),
                # then the source was removed; the snapshot defines t=0.
                spin = transport_run_3d(
                    self.grid, aq, flow, resp, np.zeros(self.n_wells),
                    self.fwd.dt, self.fwd.spinup_steps,
                    source_idx=prob.source_idx, source_rate=prob.source_rate,
                    source_steps=self.fwd.source_steps,
                )
                prob.c0 = spin.C_final
            self.problems.append(prob)

    @property
    def n_wells(self) -> int:
        return int(self.well_specs.shape[0])

    def evaluate(self, q, cost: CostConfig3D, keep: bool = False) -> "SAAEvaluation3D":
        q = np.asarray(q, dtype=float).ravel()
        if q.size != self.n_wells:
            raise ValueError(f"q has length {q.size}, expected {self.n_wells}")
        fwd = self.fwd
        J = np.zeros(len(self.problems))
        G = np.zeros_like(J)
        H = np.zeros_like(J)
        tau = np.zeros_like(J)
        failed = np.zeros_like(J, dtype=bool)
        details = []
        for m, prob in enumerate(self.problems):
            h = prob.resp.head(q)
            res = transport_run_3d(
                self.grid, prob.flow.aquifer, prob.flow, prob.resp, q,
                fwd.dt, fwd.nsteps,
                source_idx=prob.source_idx,
                source_rate=0.0 if fwd.history_years > 0.0 else prob.source_rate,
                source_steps=fwd.source_steps,
                c_init=prob.c0,
                record_cells=self.compliance_cells,
            )
            d = scenario_objective_3d(
                self.grid, prob.flow.aquifer, res, q, h[self.obs_cells],
                fwd.dt, fwd.T, cost,
            )
            J[m] = d["J"]
            G[m] = d["G"]
            H[m] = d["H"]
            tau[m] = d["tau_c"]
            failed[m] = d["failed"]
            details.append(d)
        return SAAEvaluation3D(q, J, G, H, tau, failed, details)


@dataclass
class SAAEvaluation3D:
    q: np.ndarray
    J: np.ndarray
    G: np.ndarray
    H: np.ndarray
    tau: np.ndarray
    failed: np.ndarray
    details: list

    @property
    def M(self) -> int:
        return self.J.size

    @property
    def mean_J(self) -> float:
        return float(np.mean(self.J))

    @property
    def se_J(self) -> float:
        return float(np.std(self.J, ddof=1) / np.sqrt(self.M)) if self.M > 1 else 0.0

    @property
    def reliability(self) -> float:
        return float(np.mean(self.G <= 0.0))

    @property
    def mean_tau(self) -> float:
        return float(np.mean(self.tau))

    def summary(self) -> dict:
        return {
            "M": int(self.M),
            "mean_J": self.mean_J,
            "se_J": self.se_J,
            "rel_se_J": self.se_J / max(abs(self.mean_J), 1e-12),
            "mean_G": float(np.mean(self.G)),
            "cvar_G": cvar(self.G, 0.05),
            "reliability": self.reliability,
            "violation_prob": 1.0 - self.reliability,
            "mean_H": float(np.mean(self.H)),
            "cvar_H": cvar(-self.H, 0.01),
            "mean_tau": self.mean_tau,
            "median_tau": float(np.median(self.tau)),
            "p90_tau": float(np.quantile(self.tau, 0.9)),
            "failure_fraction": float(np.mean(self.failed)),
            "J_pump": float(np.mean([d["J_pump"] for d in self.details])),
            "J_treat": float(np.mean([d["J_treat"] for d in self.details])),
            "J_res": float(np.mean([d["J_res"] for d in self.details])),
            "J_time": float(np.mean([d["J_time"] for d in self.details])),
            "max_mass_balance_error": float(
                max(abs(d["mass_balance_error"]) for d in self.details)
            ),
        }


# ---------------------------------------------------------------------------
# Optimization (pattern search + multi-start)
# ---------------------------------------------------------------------------
def project_capacity(q, q_max=50.0, Q_max=200.0) -> np.ndarray:
    q = np.clip(np.asarray(q, dtype=float), 0.0, q_max)
    s = q.sum()
    if s > Q_max:
        q = q * (Q_max / s)
    return q


class SAAProblem3D:
    def __init__(self, archive: Archive3D, cost: CostConfig3D, q_max=50.0,
                 Q_max=200.0, alpha=0.05, alpha_h=0.01, rho_g=1e6, rho_h=1e6,
                 g_margin: float = 0.0):
        self.archive = archive
        self.cost = cost
        self.q_max = q_max
        self.Q_max = Q_max
        self.alpha = alpha
        self.alpha_h = alpha_h
        self.rho_g = rho_g
        self.rho_h = rho_h
        # The penalty is on (CVaR_G + g_margin)^2, NOT on max(CVaR_G, 0)^2.
        # With g_margin = 0 the search stops exactly on the sample constraint,
        # which is where an SAA estimate is optimistic by construction: the
        # 2001 twin put its train CVaR at +0.070 mg/L and its held-out CVaR at
        # +1.41.  A positive margin asks the *sample* to satisfy the constraint
        # with room to spare, buying back some of that gap.  See
        # DOCS/2001_cvar_margin.md.
        self.g_margin = float(g_margin)
        self.n_wells = archive.n_wells
        self.n_eval = 0

    def evaluate(self, q, keep: bool = False) -> SAAEvaluation3D:
        q = project_capacity(q, self.q_max, self.Q_max)
        ev = self.archive.evaluate(q, self.cost, keep=keep)
        self.n_eval += 1
        return ev

    def objective(self, q) -> float:
        ev = self.evaluate(q)
        cg = cvar(ev.G, self.alpha)
        ch = cvar(-ev.H, self.alpha_h)
        return float(ev.mean_J + self.rho_g * max(cg + self.g_margin, 0.0) ** 2
                     + self.rho_h * max(ch, 0.0) ** 2)


def pattern_search(problem: SAAProblem3D, q0, step0=None, tol=1e-3,
                   max_iter=80, max_evals=2000):
    t0 = time.time()
    q = project_capacity(q0, problem.q_max, problem.Q_max)
    best = problem.objective(q)
    step = step0 if step0 is not None else 0.25 * problem.q_max
    hist = [{"eval": 1, "f": best, "q": q.tolist()}]
    nit = 0
    evals = 1
    while step > tol and nit < max_iter and evals < max_evals:
        improved = False
        for i in range(problem.n_wells):
            for sgn in (1.0, -1.0):
                cand = q.copy()
                cand[i] += sgn * step
                cand = project_capacity(cand, problem.q_max, problem.Q_max)
                if np.allclose(cand, q):
                    continue
                fc = problem.objective(cand)
                evals += 1
                if fc < best - 1e-12:
                    q, best = cand, fc
                    improved = True
                    hist.append({"eval": evals, "f": best, "q": q.tolist()})
                    break
            if evals >= max_evals:
                break
        nit += 1
        if not improved:
            step *= 0.5
        # Log every sweep.  At 8,000 cells one sweep is ~5 minutes, so without
        # this line a 45-minute start looks like a hung process -- the same
        # reason the 2D optimizer logs each iteration.
        log(f"  [opt] it={nit} evals={evals} step={step:.3g} best={best:.6g} "
            f"sum_q={q.sum():.2f} active={int((q > 1e-9).sum())} "
            f"({time.time() - t0:.1f}s)")
    return q, best, nit, hist


def multi_start(problem: SAAProblem3D, n_starts=2, seed=0, max_iter=60,
                max_evals=2000):
    q_max, n = problem.q_max, problem.n_wells
    starts = [np.zeros(n), np.full(n, 0.5 * q_max)]
    if n_starts > 2:
        rng = np.random.default_rng(seed)
        starts += [rng.uniform(0.0, 0.7 * q_max, n) for _ in range(n_starts - 2)]
    best_q, best_f, best_nit, best_hist = None, np.inf, 0, []
    for s, q0 in enumerate(starts[:n_starts]):
        log(f"  multi-start {s + 1}/{min(n_starts, len(starts))} "
            f"(q0 sum={q0.sum():.1f} m3/d)")
        q, f, nit, hist = pattern_search(problem, q0, max_iter=max_iter,
                                         max_evals=max_evals)
        log(f"    -> f={f:.4g} nit={nit} evals={problem.n_eval}")
        if f < best_f - 1e-12:
            best_q, best_f, best_nit, best_hist = q, f, nit, hist
    return best_q, best_f, best_nit, best_hist


# ---------------------------------------------------------------------------
# Optional batched PyTorch (GPU) backend
# ---------------------------------------------------------------------------
# This is the 3D counterpart of ``physics/fv2d_torch.py``: same seven-point
# discretisation as the NumPy/splu path above, but executed matrix-free and
# batched over ``S`` candidate rate vectors x ``M`` scenarios, so one kernel
# launch advances ``S*M`` PDE solves.  Darcy flow (SPD) uses batched CG, the
# implicit-Euler transport operator (nonsymmetric) uses batched BiCGSTAB with
# warm starts.  Everything stays in this single file so ``paperGPU`` still runs
# from one upload on a Colab GPU runtime (torch is preinstalled there).

TORCH_DTYPES = ({"float32": torch.float32, "float64": torch.float64}
                if _HAS_TORCH else {})


def torch_resolve_device(spec="auto"):
    if not _HAS_TORCH:
        raise RuntimeError("torch is not installed; the torch backend is unavailable")
    if isinstance(spec, torch.device):
        return spec
    s = (spec or "auto").strip().lower()
    if s in {"", "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(s)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"requested device {s!r} but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}, CUDA build {torch.version.cuda})"
        )
    return dev


def torch_dtype_of(spec="float64") -> torch.dtype:
    if isinstance(spec, torch.dtype):
        return spec
    key = str(spec).lower()
    if key not in TORCH_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(TORCH_DTYPES)}, got {spec!r}")
    return TORCH_DTYPES[key]


def torch_default_rtol(dtype: torch.dtype) -> float:
    """float32 asks for 1e-5, not 1e-6.

    The float32 residual floor of this solver sits right around 1e-6, so a 1e-6
    request is a coin flip: some operating points converge at 9.9e-7 and others
    stagnate just above the target.  With a stall guard that is no longer a 4000-
    iteration trap, but asking for a tolerance the arithmetic can reach is the
    real fix.
    """
    return 1e-11 if dtype == torch.float64 else 1e-5


@dataclass
class TorchKrylovReport:
    iterations: int = 0
    solves: int = 0
    worst_iterations: int = 0
    worst_residual: float = 0.0
    converged: bool = True
    stalled: bool = False

    def add(self, other: "TorchKrylovReport") -> None:
        self.iterations += other.iterations
        self.solves += other.solves
        self.worst_iterations = max(self.worst_iterations, other.worst_iterations)
        # Python's max(0.0, nan) == 0.0, which would swallow a nan residual and
        # report a perfectly converged solve.  Propagate non-finiteness instead.
        if not math.isfinite(other.worst_residual):
            self.worst_residual = float("nan")
        elif not math.isfinite(self.worst_residual):
            pass                      # keep the nan we already have
        else:
            self.worst_residual = max(self.worst_residual, other.worst_residual)
        self.converged = self.converged and other.converged
        self.stalled = self.stalled or other.stalled

    def as_dict(self) -> dict:
        return {
            "iterations": int(self.iterations),
            "solves": int(self.solves),
            "iterations_per_solve": round(
                self.iterations / self.solves, 3) if self.solves else 0.0,
            "worst_iterations": int(self.worst_iterations),
            "worst_residual": float(self.worst_residual),
            "converged": bool(self.converged),
            "stalled": bool(self.stalled),
        }


STALL_WINDOW = 60
"""Consecutive iterations without a new best residual before a solve is called
stalled.  It must be *no new best*, never *insufficient fractional improvement*:
a well-conditioned solve converges slowly and steadily, and an earlier
fractional-improvement rule aborted such solves at iteration 31 (and, on a real
GPU, turned a healthy run into nan objectives)."""


def _t_norm(t: torch.Tensor) -> torch.Tensor:
    """Row-wise 2-norm, computed in float64 when the input is float32.

    A Krylov residual is a sum of ~n positive terms; in float32 the rounding of
    that reduction sets a floor near 1e-6 that no tolerance below it can reach,
    and the resulting stall used to burn the full maxiter on every time step.
    """
    flat = t.reshape(t.shape[0], -1)
    if flat.dtype == torch.float32:
        return torch.linalg.vector_norm(flat.double(), dim=1).to(flat.dtype)
    return torch.linalg.vector_norm(flat, dim=1)


def _t_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    fa = a.reshape(a.shape[0], -1)
    fb = b.reshape(b.shape[0], -1)
    if fa.dtype == torch.float32:
        return (fa.double() * fb.double()).sum(dim=1).to(fa.dtype)
    return (fa * fb).sum(dim=1)


class _Stall3D:
    """Break a solve that stops improving, instead of running to maxiter."""

    def __init__(self) -> None:
        self.best = float("inf")
        self.since = 0

    def check(self, residual: float) -> bool:
        if not math.isfinite(residual):
            return True                       # a nan residual is already dead
        if residual < self.best:
            self.best = residual
            self.since = 0
            return False
        self.since += 1
        return self.since >= STALL_WINDOW


def _t_safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(num.dtype).tiny
    return num / torch.where(den.abs() < tiny, torch.full_like(den, tiny), den)


def _t_scale(coeff: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return coeff.reshape(-1, *([1] * (like.dim() - 1)))


def _t_item(t: torch.Tensor) -> float:
    return float(t.detach().item())


def cg3d(matvec, b: torch.Tensor, x0=None, diag=None, rtol: float = 1e-11,
         maxiter: int = 2000) -> tuple[torch.Tensor, TorchKrylovReport]:
    """Batched preconditioned conjugate gradients for SPD 3D systems."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    bnorm = _t_norm(b)
    scale = torch.where(bnorm > 0, bnorm, torch.ones_like(bnorm))
    z = r if diag is None else r / diag
    p = z.clone()
    rz = _t_dot(r, z)
    it = 0
    guard = _Stall3D()
    for it in range(1, maxiter + 1):
        if _t_item((_t_norm(r) / scale).max()) <= rtol:
            break
        if guard.check(_t_item((_t_norm(r) / scale).max())):
            break
        ap = matvec(p)
        alpha = _t_safe_div(rz, _t_dot(p, ap))
        x = x + _t_scale(alpha, p) * p
        r = r - _t_scale(alpha, r) * ap
        z = r if diag is None else r / diag
        rz_new = _t_dot(r, z)
        beta = _t_safe_div(rz_new, rz)
        p = z + _t_scale(beta, p) * p
        rz = rz_new
    residual = _t_item((_t_norm(r) / scale).max())
    report = TorchKrylovReport(iterations=it, solves=1, worst_iterations=it,
                               worst_residual=residual,
                               converged=residual <= max(rtol, 10.0 * rtol),
                               stalled=guard.since >= STALL_WINDOW)
    return x, report


def bicgstab3d(matvec, b: torch.Tensor, x0=None, diag=None, rtol: float = 1e-11,
               maxiter: int = 4000) -> tuple[torch.Tensor, TorchKrylovReport]:
    """Batched preconditioned BiCGSTAB for nonsymmetric 3D systems."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    bnorm = _t_norm(b)
    scale = torch.where(bnorm > 0, bnorm, torch.ones_like(bnorm))
    rhat = r.clone()
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    rho_old = torch.ones(b.shape[0], dtype=b.dtype, device=b.device)
    alpha = torch.ones_like(rho_old)
    omega = torch.ones_like(rho_old)
    it = 0
    guard = _Stall3D()
    for it in range(1, maxiter + 1):
        if _t_item((_t_norm(r) / scale).max()) <= rtol:
            break
        if guard.check(_t_item((_t_norm(r) / scale).max())):
            break
        rho = _t_dot(rhat, r)
        beta = _t_safe_div(rho, rho_old) * _t_safe_div(alpha, omega)
        p = r + _t_scale(beta, r) * (p - _t_scale(omega, p) * v)
        phat = p if diag is None else p / diag
        v = matvec(phat)
        alpha = _t_safe_div(rho, _t_dot(rhat, v))
        s = r - _t_scale(alpha, r) * v
        if _t_item((_t_norm(s) / scale).max()) <= rtol:
            x = x + _t_scale(alpha, x) * phat
            r = s
            break
        shat = s if diag is None else s / diag
        t = matvec(shat)
        omega = _t_safe_div(_t_dot(t, s), _t_dot(t, t))
        x = x + _t_scale(alpha, x) * phat + _t_scale(omega, x) * shat
        r = s - _t_scale(omega, r) * t
        rho_old = rho
    residual = _t_item((_t_norm(r) / scale).max())
    report = TorchKrylovReport(iterations=it, solves=1, worst_iterations=it,
                               worst_residual=residual,
                               converged=residual <= max(rtol, 10.0 * rtol),
                               stalled=guard.since >= STALL_WINDOW)
    return x, report


@dataclass
class Stencil7:
    """Face-coefficient representation of a cell-centred seven-point operator.

    Couplings are stored on interior faces; ``xe``/``xw`` (x), ``yn``/``ys``
    (y), ``zt``/``zb`` (z) hold the coefficient of the neighbour in the
    positive/negative coordinate direction.  Symmetric operators (Darcy flow,
    dispersion) have ``xe == xw`` etc.; upwind advection does not.
    """

    diag: torch.Tensor   # (B, nz, ny, nx)
    xe: torch.Tensor     # (B, nz, ny, nx-1)
    xw: torch.Tensor     # (B, nz, ny, nx-1)
    yn: torch.Tensor     # (B, nz, ny-1, nx)
    ys: torch.Tensor     # (B, nz, ny-1, nx)
    zt: torch.Tensor     # (B, nz-1, ny, nx)
    zb: torch.Tensor     # (B, nz-1, ny, nx)

    @staticmethod
    def symmetric(diag: torch.Tensor, xf: torch.Tensor, yf: torch.Tensor,
                  zf: torch.Tensor) -> "Stencil7":
        return Stencil7(diag, xf, xf, yf, yf, zf, zf)

    def __add__(self, other: "Stencil7") -> "Stencil7":
        return Stencil7(self.diag + other.diag, self.xe + other.xe,
                        self.xw + other.xw, self.yn + other.yn,
                        self.ys + other.ys, self.zt + other.zt,
                        self.zb + other.zb)

    def with_diagonal(self, diag: torch.Tensor) -> "Stencil7":
        return Stencil7(diag, self.xe, self.xw, self.yn, self.ys,
                        self.zt, self.zb)

    def apply(self, c: torch.Tensor) -> torch.Tensor:
        out = self.diag * c
        out[:, :, :, :-1] = out[:, :, :, :-1] + self.xe * c[:, :, :, 1:]
        out[:, :, :, 1:] = out[:, :, :, 1:] + self.xw * c[:, :, :, :-1]
        out[:, :, :-1, :] = out[:, :, :-1, :] + self.yn * c[:, :, 1:, :]
        out[:, :, 1:, :] = out[:, :, 1:, :] + self.ys * c[:, :, :-1, :]
        out[:, :-1, :, :] = out[:, :-1, :, :] + self.zt * c[:, 1:, :, :]
        out[:, 1:, :, :] = out[:, 1:, :, :] + self.zb * c[:, :-1, :, :]
        return out

    def apply_transpose(self, c: torch.Tensor) -> torch.Tensor:
        out = self.diag * c
        out[:, :, :, :-1] = out[:, :, :, :-1] + self.xw * c[:, :, :, 1:]
        out[:, :, :, 1:] = out[:, :, :, 1:] + self.xe * c[:, :, :, :-1]
        out[:, :, :-1, :] = out[:, :, :-1, :] + self.ys * c[:, :, 1:, :]
        out[:, :, 1:, :] = out[:, :, 1:, :] + self.yn * c[:, :, :-1, :]
        out[:, :-1, :, :] = out[:, :-1, :, :] + self.zb * c[:, 1:, :, :]
        out[:, 1:, :, :] = out[:, 1:, :, :] + self.zt * c[:, :-1, :, :]
        return out


def _tharmonic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 2.0 * a * b / (a + b)


def _tile_stencil7(st: Stencil7, batch: int) -> Stencil7:
    tile = lambda t: (t.unsqueeze(1).expand(t.shape[0], batch, *t.shape[1:])
                      .reshape(t.shape[0] * batch, *t.shape[1:]))  # noqa: E731
    return Stencil7(tile(st.diag), tile(st.xe), tile(st.xw), tile(st.yn),
                    tile(st.ys), tile(st.zt), tile(st.zb))


def _slice_stencil7(st: Stencil7, i0: int, i1: int) -> Stencil7:
    """Scenario-slice a Stencil7 along its batch dimension."""
    return Stencil7(st.diag[i0:i1], st.xe[i0:i1], st.xw[i0:i1], st.yn[i0:i1],
                    st.ys[i0:i1], st.zt[i0:i1], st.zb[i0:i1])


def _flat_face3d(t: torch.Tensor, S: int) -> torch.Tensor:
    """Lift ``(M, ...)`` face coefficients to ``(S*M, ...)``."""
    return (t.unsqueeze(0).expand(S, *t.shape)
            .reshape(S * t.shape[0], *t.shape[1:]).contiguous())


class FlowModelTorch3D:
    """Batched steady Darcy flow ``A h = b`` for ``M`` conductivity fields."""

    def __init__(self, grid, K, kv_ratio=1.0, phi=0.30, h_left=0.0, h_right=0.0,
                 dtype=torch.float64, device="cpu", rtol=None, maxiter=2000):
        self.grid = grid
        self.dtype = dtype
        self.device = torch.device(device)
        self.rtol = torch_default_rtol(dtype) if rtol is None else float(rtol)
        self.maxiter = int(maxiter)
        K = self._tensor(K)
        if K.dim() == 3:
            K = K.unsqueeze(0)
        if K.shape[-3:] != (grid.nz, grid.ny, grid.nx):
            raise ValueError("K shape does not match the grid")
        self.M = K.shape[0]
        self.Kh = K
        self.Kz = K * float(kv_ratio)
        self.phi = float(phi)
        g = grid
        self.cx = _tharmonic(self.Kh[..., :-1], self.Kh[..., 1:]) * (g.dy * g.dz) / g.dx
        self.cy = _tharmonic(self.Kh[..., :-1, :], self.Kh[..., 1:, :]) * (g.dx * g.dz) / g.dy
        self.cz = _tharmonic(self.Kz[..., :-1, :, :], self.Kz[..., 1:, :, :]) * (g.dx * g.dy) / g.dz
        self.cxL = 2.0 * self.Kh[..., 0] * (g.dy * g.dz) / g.dx
        self.cxR = 2.0 * self.Kh[..., -1] * (g.dy * g.dz) / g.dx
        self._h_left = self._to_scalar(h_left)
        self._h_right = self._to_scalar(h_right)
        self.diag, self.rhs_const = self._assemble()
        self._stencil = Stencil7.symmetric(self.diag, -self.cx, -self.cy, -self.cz)

    def _tensor(self, value) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(dtype=self.dtype, device=self.device)
        return torch.as_tensor(np.asarray(value, dtype=float),
                               dtype=self.dtype, device=self.device)

    def _to_scalar(self, value) -> torch.Tensor:
        t = self._tensor(np.atleast_1d(value).astype(float)).reshape(-1, 1, 1)
        if t.shape[0] == 1:
            t = t.expand(self.M, 1, 1).contiguous()
        return t

    def _assemble(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.grid
        diag = torch.zeros(self.M, g.nz, g.ny, g.nx, dtype=self.dtype,
                           device=self.device)
        diag[..., :-1] += self.cx
        diag[..., 1:] += self.cx
        diag[..., :-1, :] += self.cy
        diag[..., 1:, :] += self.cy
        diag[..., :-1, :, :] += self.cz
        diag[..., 1:, :, :] += self.cz
        diag[..., 0] += self.cxL
        diag[..., -1] += self.cxR
        rhs = torch.zeros_like(diag)
        rhs[..., 0] += self.cxL * self._h_left
        rhs[..., -1] += self.cxR * self._h_right
        return diag, rhs

    def stencil(self, batch=None) -> Stencil7:
        return self._stencil if batch in (None, 1) else _tile_stencil7(self._stencil, batch)

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        return self._stencil.apply(h)

    def solve(self, rhs_extra=None) -> tuple[torch.Tensor, TorchKrylovReport]:
        rhs = self.rhs_const if rhs_extra is None else self.rhs_const + rhs_extra
        return cg3d(self.apply, rhs, diag=self.diag, rtol=self.rtol,
                    maxiter=self.maxiter)

    def velocity(self, h: torch.Tensor):
        """Face-centred seepage velocity ``v = -K grad(h) / phi``.

        ``h`` may be ``(M, nz, ny, nx)`` or ``(S, M, nz, ny, nx)``; the
        per-scenario conductivity tensors broadcast against the leading axis.
        """
        g = self.grid
        nz, ny, nx = g.nz, g.ny, g.nx
        if h.dim() < 3 or h.shape[-3:] != (nz, ny, nx):
            raise ValueError("h must end in (nz, ny, nx)")
        if h.dim() >= 4 and h.shape[-4] != self.M:
            raise ValueError(f"velocity expects the scenario axis to match {self.M}")
        phi = self.phi
        lead = h.shape[:-3]
        vx = torch.zeros(*lead, nz, ny, nx + 1, dtype=h.dtype, device=h.device)
        vy = torch.zeros(*lead, nz, ny + 1, nx, dtype=h.dtype, device=h.device)
        vz = torch.zeros(*lead, nz + 1, ny, nx, dtype=h.dtype, device=h.device)

        Kx = _tharmonic(self.Kh[..., :-1], self.Kh[..., 1:])
        vx[..., 1:nx] = -Kx * (h[..., 1:] - h[..., :-1]) / g.dx / phi
        vx[..., 0] = -self.Kh[..., 0] * (h[..., 0] - self._h_left) / (0.5 * g.dx) / phi
        vx[..., nx] = -self.Kh[..., -1] * (self._h_right - h[..., -1]) / (0.5 * g.dx) / phi

        Ky = _tharmonic(self.Kh[..., :-1, :], self.Kh[..., 1:, :])
        vy[..., 1:ny, :] = -Ky * (h[..., 1:, :] - h[..., :-1, :]) / g.dy / phi

        Kz = _tharmonic(self.Kz[..., :-1, :, :], self.Kz[..., 1:, :, :])
        vz[..., 1:nz, :, :] = -Kz * (h[..., 1:, :, :] - h[..., :-1, :, :]) / g.dz / phi
        return vx, vy, vz


def well_weights_torch3d(grid, well_specs, eps_cells=1.5, dtype=torch.float64,
                         device="cpu") -> torch.Tensor:
    """Well kernels delegated to the NumPy reference (identical footprints)."""
    well_specs = np.atleast_2d(np.asarray(well_specs, dtype=float))
    w = np.vstack([
        gaussian_well_weights_3d(grid, x, y, zt, zb, eps_cells)
        for x, y, zt, zb in well_specs
    ])
    return torch.as_tensor(w, dtype=dtype, device=device)


@dataclass
class FlowResponsesTorch3D:
    h0: torch.Tensor              # (M, n)
    hw: torch.Tensor              # (M, nw, n)
    weights: torch.Tensor         # (nw, n)
    well_specs: np.ndarray        # (nw, 5)
    report: TorchKrylovReport = field(default_factory=TorchKrylovReport)

    @property
    def n_wells(self) -> int:
        return self.hw.shape[1]

    def head(self, q: torch.Tensor) -> torch.Tensor:
        q = q.to(dtype=self.h0.dtype, device=self.h0.device)
        if q.dim() == 1:
            return self.h0 + torch.einsum("i,min->mn", q, self.hw)
        return self.h0.unsqueeze(0) + torch.einsum("si,min->smn", q, self.hw)


def flow_responses_torch3d(flow: FlowModelTorch3D, well_specs,
                           eps_cells=1.5,
                           flow_chunk: Optional[int] = None) -> FlowResponsesTorch3D:
    """Background solve plus all unit-rate well responses, batched.

    The ``M * (n_wells + 1)`` systems are solved in scenario chunks of
    ``flow_chunk`` so a fine grid never needs a whole tiled stencil plus a full
    Krylov workspace at once (the paperGPU-level grids otherwise exceed a T4's
    16 GB in float32).
    """
    grid = flow.grid
    weights = well_weights_torch3d(grid, well_specs, eps_cells,
                                   dtype=flow.dtype, device=flow.device)
    nw = weights.shape[0]
    k = nw + 1
    M = flow.M
    chunk = M if not flow_chunk else max(1, int(flow_chunk))
    well_rhs = -weights.reshape(nw, grid.nz, grid.ny, grid.nx)  # (nw, nz, ny, nx)

    h0_parts, hw_parts, reports = [], [], []
    for i0 in range(0, M, chunk):
        i1 = min(i0 + chunk, M)
        m = i1 - i0
        rhs = torch.empty(m, k, grid.nz, grid.ny, grid.nx,
                          dtype=flow.dtype, device=flow.device)
        rhs[:, 0] = flow.rhs_const[i0:i1]
        rhs[:, 1:] = well_rhs.unsqueeze(0).expand(m, nw, grid.nz, grid.ny, grid.nx)
        b = rhs.reshape(m * k, grid.nz, grid.ny, grid.nx)
        st = _tile_stencil7(_slice_stencil7(flow._stencil, i0, i1), k)
        sol, rep = cg3d(st.apply, b, diag=st.diag, rtol=flow.rtol,
                        maxiter=flow.maxiter)
        sol = sol.reshape(m, k, grid.n)
        h0_parts.append(sol[:, 0, :])
        hw_parts.append(sol[:, 1:, :])
        reports.append(rep)
        del rhs, b, st, sol
    report = TorchKrylovReport()
    for r in reports:
        report.add(r)
    return FlowResponsesTorch3D(
        h0=torch.cat(h0_parts, dim=0),
        hw=torch.cat(hw_parts, dim=0),
        weights=weights.reshape(nw, grid.n),
        well_specs=np.atleast_2d(np.asarray(well_specs, dtype=float)),
        report=report,
    )


def face_dispersion_torch3d(grid, aquifer, vx, vy, vz):
    """Diagonal Bear dispersion face conductances, transcribed from numpy."""
    g = grid
    vxc = 0.5 * (vx[..., :-1] + vx[..., 1:])
    vyc = 0.5 * (vy[..., :-1, :] + vy[..., 1:, :])
    vzc = 0.5 * (vz[..., :-1, :, :] + vz[..., 1:, :, :])
    speed = torch.sqrt(vxc ** 2 + vyc ** 2 + vzc ** 2)
    speed = torch.clamp(speed, min=1e-12)
    al, ath, atv = float(aquifer.alpha_l), float(aquifer.alpha_th), float(aquifer.alpha_tv)
    Dxx = al * vxc ** 2 / speed + ath * vyc ** 2 / speed + atv * vzc ** 2 / speed
    Dyy = ath * vxc ** 2 / speed + al * vyc ** 2 / speed + atv * vzc ** 2 / speed
    Dzz = atv * vxc ** 2 / speed + atv * vyc ** 2 / speed + al * vzc ** 2 / speed
    phi = float(aquifer.phi)
    gx = phi * 0.5 * (Dxx[..., :-1] + Dxx[..., 1:]) * (g.dy * g.dz) / g.dx
    gy = phi * 0.5 * (Dyy[..., :-1, :] + Dyy[..., 1:, :]) * (g.dx * g.dz) / g.dy
    gz = phi * 0.5 * (Dzz[..., :-1, :, :] + Dzz[..., 1:, :, :]) * (g.dx * g.dy) / g.dz
    return gx, gy, gz


def dispersion_stencil7(gx: torch.Tensor, gy: torch.Tensor,
                        gz: torch.Tensor) -> Stencil7:
    b, nz, ny = gx.shape[0], gx.shape[1], gx.shape[2]
    nx = gx.shape[3] + 1
    diag = torch.zeros(b, nz, ny, nx, dtype=gx.dtype, device=gx.device)
    diag[..., :-1] += gx
    diag[..., 1:] += gx
    diag[..., :-1, :] += gy
    diag[..., 1:, :] += gy
    diag[..., :-1, :, :] += gz
    diag[..., 1:, :, :] += gz
    return Stencil7.symmetric(diag, -gx, -gy, -gz)


def advection_stencil7(grid, phi: float, vx: torch.Tensor, vy: torch.Tensor,
                       vz: torch.Tensor) -> Stencil7:
    """First-order upwind advection ``div(phi v C)`` in 3D."""
    g = grid
    nz, ny, nx = g.nz, g.ny, g.nx
    b = vx.shape[0]
    zero = torch.zeros((), dtype=vx.dtype, device=vx.device)
    diag = torch.zeros(b, nz, ny, nx, dtype=vx.dtype, device=vx.device)

    # interior x faces
    v = vx[..., 1:nx]
    a = v * (g.dy * g.dz)
    pos = v >= 0.0
    diag[..., :-1] += torch.where(pos, phi * a, zero)
    diag[..., 1:] += torch.where(pos, zero, -phi * a)
    xe = torch.where(pos, zero, phi * a)
    xw = torch.where(pos, -phi * a, zero)

    # interior y faces
    v = vy[..., 1:ny, :]
    a = v * (g.dx * g.dz)
    pos = v >= 0.0
    diag[..., :-1, :] += torch.where(pos, phi * a, zero)
    diag[..., 1:, :] += torch.where(pos, zero, -phi * a)
    yn = torch.where(pos, zero, phi * a)
    ys = torch.where(pos, -phi * a, zero)

    # interior z faces
    v = vz[..., 1:nz, :, :]
    a = v * (g.dx * g.dy)
    pos = v >= 0.0
    diag[..., :-1, :, :] += torch.where(pos, phi * a, zero)
    diag[..., 1:, :, :] += torch.where(pos, zero, -phi * a)
    zt = torch.where(pos, zero, phi * a)
    zb = torch.where(pos, -phi * a, zero)

    # x boundary outflow (inflow carries C = 0; y/z are no-flow)
    v0 = vx[..., 0]
    m = v0 < 0.0
    diag[..., 0] += torch.where(m, -phi * v0 * (g.dy * g.dz), zero)
    v1 = vx[..., nx]
    m = v1 > 0.0
    diag[..., -1] += torch.where(m, phi * v1 * (g.dy * g.dz), zero)
    return Stencil7(diag, xe, xw, yn, ys, zt, zb)


@dataclass
class TransportBatch3D:
    times: torch.Tensor                  # (nsteps+1,)
    C_well: torch.Tensor                 # (nsteps, S, M, nw)
    C_record: Optional[torch.Tensor]     # (nsteps, S, M, n_record)
    C_final: torch.Tensor                # (S, M, n)
    mass: dict
    report: TorchKrylovReport = field(default_factory=TorchKrylovReport)
    fields: Optional[torch.Tensor] = None   # (nsteps+1, S, M, n) if store_fields

    @property
    def n_steps(self) -> int:
        return self.C_well.shape[0]


def transport_batch3d(grid, aquifer, flow: FlowModelTorch3D, resp: FlowResponsesTorch3D,
                      Q, dt: float, nsteps: int, source_idx=None, source_rate=0.0,
                      source_steps=None, c_init=None, record_cells=None,
                      store_fields=False, rtol=None, maxiter=4000,
                      warm_start=True) -> TransportBatch3D:
    """Batched implicit-Euler transport for ``S`` candidates x ``M`` scenarios."""
    dev, dtype = flow.device, flow.dtype
    nz, ny, nx, n = grid.nz, grid.ny, grid.nx, grid.n
    if not isinstance(Q, torch.Tensor):
        Q = torch.as_tensor(np.asarray(Q, dtype=float), dtype=dtype, device=dev)
    Q = Q.to(dtype=dtype, device=dev)
    single = Q.dim() == 1
    if single:
        Q = Q.unsqueeze(0)
    S, nw = Q.shape
    if nw != resp.n_wells:
        raise ValueError("Q length does not match the number of wells")
    M = flow.M
    B = S * M
    rtol = torch_default_rtol(dtype) if rtol is None else float(rtol)

    phi = float(aquifer.phi)
    V = grid.cell_volume
    st_val = float(aquifer.R * phi * V / dt)
    decay_val = float(aquifer.decay * aquifer.R * phi * V)

    # Frozen background dispersion (no-pumping velocity).
    h0_field = resp.h0.reshape(M, nz, ny, nx)
    vx0, vy0, vz0 = flow.velocity(h0_field)
    gx, gy, gz = face_dispersion_torch3d(grid, aquifer, vx0, vy0, vz0)
    disp = dispersion_stencil7(_flat_face3d(gx, S), _flat_face3d(gy, S),
                               _flat_face3d(gz, S))

    # Heads and velocities for every candidate and scenario.
    h = resp.head(Q).reshape(S, M, nz, ny, nx)
    vx, vy, vz = flow.velocity(h)
    h = h.reshape(B, nz, ny, nx)
    vx = vx.reshape(B, nz, ny, nx + 1)
    vy = vy.reshape(B, nz, ny + 1, nx)
    vz = vz.reshape(B, nz + 1, ny, nx)
    adv = advection_stencil7(grid, phi, vx, vy, vz)

    sink = (Q @ resp.weights.reshape(nw, n)).reshape(S, n)      # (S, n)
    sink = sink.unsqueeze(1).expand(S, M, n).reshape(B, nz, ny, nx)
    diag2d = (st_val + decay_val + sink.reshape(B, nz, ny, nx))
    A = (adv + disp).with_diagonal((adv.diag + disp.diag) + diag2d)
    A_diag = A.diag

    C = torch.zeros(B, nz, ny, nx, dtype=dtype, device=dev)
    if c_init is not None:
        # one initial field per scenario (M, ...) or one per batch entry (B, ...)
        ci = torch.as_tensor(c_init, dtype=dtype, device=dev).reshape(-1, n)
        if ci.shape[0] == M:
            ci = ci.reshape(1, M, n).expand(S, M, n).reshape(B, n)
        elif ci.shape[0] != B:
            raise ValueError("c_init must be one per scenario (M) or one per "
                             f"batch entry (B); got {ci.shape[0]}")
        C = ci.reshape(B, nz, ny, nx).clone()
    src_flat = torch.zeros(B, n, dtype=dtype, device=dev)
    if source_idx is not None:
        if torch.is_tensor(source_rate):
            rate = source_rate.detach().to(device=dev, dtype=dtype).reshape(-1)
        else:
            rate = torch.as_tensor(np.asarray(source_rate, dtype=float),
                                   dtype=dtype, device=dev).reshape(-1)
        if rate.numel() == 1:
            rate_b = rate.expand(B)
        elif rate.numel() == M:
            rate_b = rate.reshape(1, M).expand(S, M).reshape(B)
        elif rate.numel() == B:
            rate_b = rate
        else:
            raise ValueError("source_rate must be scalar, one per scenario, "
                             f"or one per batch entry (got {rate.numel()})")
        if bool((rate != 0).any()):
            src_flat[:, int(source_idx)] = rate_b
    src = src_flat.reshape(B, nz, ny, nx)

    if record_cells is not None:
        record_cells = np.atleast_1d(np.asarray(record_cells, dtype=int))
    nrec = 0 if record_cells is None else int(record_cells.size)
    C_well = torch.zeros(nsteps, S, M, nw, dtype=dtype, device=dev)
    C_rec = (torch.zeros(nsteps, S, M, nrec, dtype=dtype, device=dev)
             if nrec else None)
    C_fields = (torch.zeros(nsteps + 1, S, M, n, dtype=dtype, device=dev)
                if store_fields else None)
    if C_fields is not None:
        C_fields[0] = C.reshape(S, M, n)

    mass_total = torch.zeros(nsteps + 1, S, M, dtype=dtype, device=dev)
    mass_source = torch.zeros(nsteps + 1, S, M, dtype=dtype, device=dev)
    mass_well = torch.zeros(nsteps + 1, S, M, dtype=dtype, device=dev)
    mass_outflow = torch.zeros(nsteps + 1, S, M, dtype=dtype, device=dev)
    mass_decay = torch.zeros(nsteps + 1, S, M, dtype=dtype, device=dev)
    mass_total[0] = ((phi * aquifer.R * C).sum(dim=(1, 2, 3)) * V).reshape(S, M)

    vx_left = vx[..., 0]
    vx_right = vx[..., nx]
    weights_nw = resp.weights.reshape(nw, n)
    report = TorchKrylovReport()

    for k in range(nsteps):
        active = (src if (source_steps is None or k < source_steps)
                  else torch.zeros_like(src))
        rhs = st_val * C + active
        C, rep = bicgstab3d(A.apply, rhs, x0=C if warm_start else None,
                            diag=A_diag, rtol=rtol, maxiter=maxiter)
        report.add(rep)
        if C_fields is not None:
            C_fields[k + 1] = C.reshape(S, M, n)

        Cf = C.reshape(S, M, n)
        C_well[k] = torch.einsum("in,smn->smi", weights_nw, Cf)
        if C_rec is not None:
            C_rec[k] = Cf[:, :, record_cells]

        mass_total[k + 1] = ((phi * aquifer.R * C).sum(dim=(1, 2, 3)) * V).reshape(S, M)
        mass_source[k + 1] = mass_source[k] + (active.sum(dim=(1, 2, 3)) * dt).reshape(S, M)
        mass_well[k + 1] = mass_well[k] + ((C * sink).sum(dim=(1, 2, 3)) * dt).reshape(S, M)
        out = (torch.clamp(-vx_left, min=0.0) * phi * C[..., 0]).sum(dim=(1, 2)) * (grid.dy * grid.dz)
        out = out + (torch.clamp(vx_right, min=0.0) * phi * C[..., -1]).sum(dim=(1, 2)) * (grid.dy * grid.dz)
        mass_outflow[k + 1] = mass_outflow[k] + out.reshape(S, M) * dt
        mass_decay[k + 1] = mass_decay[k] + (
            (decay_val * C).sum(dim=(1, 2, 3)) * dt).reshape(S, M)

    mass = {
        "total": mass_total,
        "source": mass_source,
        "well": mass_well,
        "outflow": mass_outflow,
        "decay": mass_decay,
    }
    return TransportBatch3D(
        times=torch.arange(nsteps + 1, dtype=dtype, device=dev) * dt,
        C_well=C_well,
        C_record=C_rec,
        C_final=C.reshape(S, M, n),
        mass=mass,
        report=report,
        fields=C_fields,
    )


def cvar_batch3d(values: torch.Tensor, alpha: float) -> torch.Tensor:
    """Batched empirical CVaR at level ``1 - alpha``; ``values`` shape (S, M)."""
    import math
    M = values.shape[1]
    sorted_values = torch.sort(values, dim=1, descending=True).values
    aM = alpha * M
    k = int(math.floor(aM))
    if k <= 0:
        return sorted_values[:, 0]
    if k >= M:
        return sorted_values.mean(dim=1)
    eta = sorted_values[:, k]
    head = sorted_values[:, :k].sum(dim=1)
    return (head + (aM - k) * eta) / aM


def sigmoid_t3d(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.tanh(0.5 * z))


def cleanup_time_batch3d(v: torch.Tensor, dt: float):
    nt = v.shape[0]
    idx = torch.arange(nt, dtype=v.dtype, device=v.device).reshape(
        nt, *([1] * (v.dim() - 1)))
    positive = v > 0.0
    last = torch.where(positive, idx, torch.zeros_like(idx)).max(dim=0).values
    any_positive = positive.any(dim=0)
    tau = torch.where(any_positive, (last + 1.0) * dt, torch.zeros_like(last))
    failed = any_positive & (last == nt - 1)
    return tau, failed


def soft_last_violation_batch3d(v: torch.Tensor, dt: float, eps: float) -> torch.Tensor:
    nt = v.shape[0]
    s = sigmoid_t3d(v / eps)
    t = (torch.arange(nt, dtype=v.dtype, device=v.device) + 1.0).reshape(
        nt, *([1] * (v.dim() - 1))) * dt
    ones = torch.ones_like(s)
    tail = torch.flip(torch.cumprod(torch.flip(1.0 - s, dims=[0]), dim=0), dims=[0])
    r_shift = torch.cat([tail[1:], ones[:1]], dim=0)
    return (t * s * r_shift).sum(dim=0)


def scenario_objective_batch3d(res: TransportBatch3D, Q: torch.Tensor,
                               h_obs: torch.Tensor, dt: float, T: float,
                               cost: CostConfig3D, mass_weight: float) -> dict:
    if res.C_record is None:
        raise ValueError("transport result has no compliance record")
    Q = Q.to(dtype=res.C_final.dtype, device=res.C_final.device)
    C_comp = res.C_record                        # (nt, S, M, n_rec)
    nt = C_comp.shape[0]
    v_t = (C_comp - cost.creg).max(dim=-1).values  # (nt, S, M)
    i0 = int(nt * cost.window_start)
    G = v_t[i0:].max(dim=0).values
    H = (h_obs - cost.h_min).min(dim=-1).values
    tau_c, failed = cleanup_time_batch3d(v_t, dt)

    J_pump = cost.c_e * Q.sum(dim=-1).reshape(-1, 1).expand_as(G) * T
    J_treat = cost.c_w * dt * torch.einsum("nsmi,si->sm", res.C_well, Q)
    J_res = cost.c_m * (res.C_final * mass_weight).sum(dim=-1)

    eps = max(cost.eps_time * cost.creg, 1e-12)
    tau_soft = soft_last_violation_batch3d(v_t, dt, eps)
    zmax = v_t.max(dim=0).values / eps
    J_time = cost.c_tau * tau_soft + cost.c_fail * sigmoid_t3d(zmax)
    J = J_pump + J_treat + J_res + J_time

    mass = res.mass
    bal = (mass["total"][-1] - mass["total"][0]
           - (mass["source"][-1] - mass["well"][-1]
              - mass["outflow"][-1] - mass["decay"][-1]))
    denom = torch.maximum(
        torch.maximum(mass["source"][-1].abs(), mass["total"][0].abs()),
        torch.full_like(mass["total"][0], 1e-30))
    mass_err = bal / denom
    return {
        "J": J, "J_pump": J_pump, "J_treat": J_treat, "J_res": J_res,
        "J_time": J_time, "G": G, "H": H, "tau_c": tau_c, "failed": failed,
        "v_t": v_t, "C_comp": C_comp, "C_well": res.C_well,
        "C_final": res.C_final, "mass_balance_error": mass_err,
    }


@dataclass
class SAAEvaluationBatch3D:
    Q: torch.Tensor
    J: torch.Tensor
    G: torch.Tensor
    H: torch.Tensor
    tau: torch.Tensor
    failed: torch.Tensor
    details: dict
    keep: bool = False

    @property
    def S(self) -> int:
        return self.J.shape[0]

    @property
    def M(self) -> int:
        return self.J.shape[1]

    @property
    def mean_J(self) -> torch.Tensor:
        return self.J.mean(dim=1)

    @property
    def reliability(self) -> torch.Tensor:
        return (self.G <= 0.0).to(self.J.dtype).mean(dim=1)

    def summary(self, index: int = 0) -> dict:
        J = self.J[index].detach().cpu().numpy()
        G = self.G[index].detach().cpu().numpy()
        H = self.H[index].detach().cpu().numpy()
        tau = self.tau[index].detach().cpu().numpy()
        failed = self.failed[index].detach().cpu().numpy()
        M = int(self.M)
        mean_J = float(np.mean(J))
        se = float(np.std(J, ddof=1) / np.sqrt(M)) if M > 1 else 0.0
        d = self.details
        return {
            "M": M,
            "mean_J": mean_J,
            "se_J": se,
            "rel_se_J": se / max(abs(mean_J), 1e-12),
            "mean_G": float(np.mean(G)),
            "cvar_G": cvar(G, 0.05),
            "reliability": float(np.mean(G <= 0.0)),
            "violation_prob": 1.0 - float(np.mean(G <= 0.0)),
            "mean_H": float(np.mean(H)),
            "cvar_H": cvar(-H, 0.01),
            "mean_tau": float(np.mean(tau)),
            "median_tau": float(np.median(tau)),
            "p90_tau": float(np.quantile(tau, 0.9)),
            "failure_fraction": float(np.mean(failed)),
            "J_pump": float(d["J_pump"][index].mean().detach().cpu()),
            "J_treat": float(d["J_treat"][index].mean().detach().cpu()),
            "J_res": float(d["J_res"][index].mean().detach().cpu()),
            "J_time": float(d["J_time"][index].mean().detach().cpu()),
            "max_mass_balance_error": float(
                d["mass_balance_error"][index].abs().max().detach().cpu()),
        }


def finite_or_raise3d(values, what: str, hint: str = "") -> None:
    """A nan objective must stop the run, not quietly poison the search.

    Without this, `f=nan` propagates as `best=nan` for every iteration and a
    paid GPU session is spent comparing nans -- the 2D backend learned this the
    expensive way.  The message names the knobs that actually change the answer.
    """
    values = np.asarray(values, dtype=float).ravel()
    bad = np.nonzero(~np.isfinite(values))[0]
    if bad.size == 0:
        return
    msg = (f"3D {what} is not finite for candidate(s) {bad.tolist()[:8]}"
           + (f" [{hint}]" if hint else ""))
    raise RuntimeError(
        msg + ". Check the Krylov report (residual / iterations / stalled): "
        "raise --krylov-maxiter, loosen --krylov-rtol, use --dtype float64, "
        "or fall back to --backend numpy."
    )


class TorchArchive3D:
    """Batched random-field archive resident on the device."""

    supports_batching = True

    def __init__(self, grid, aquifer, well_specs, scenarios, fwd: ForwardConfig3D,
                 device="auto", dtype="float64", rtol=None, maxiter=4000,
                 flow_chunk: Optional[int] = None, label="archive"):
        self.grid = grid
        self.aquifer = aquifer
        self.well_specs = np.atleast_2d(np.asarray(well_specs, dtype=float))
        self.scenarios = list(scenarios)
        self.fwd = fwd
        self.device = torch_resolve_device(device)
        self.dtype = torch_dtype_of(dtype)
        self.rtol = rtol
        self.maxiter = int(maxiter)
        self.label = label

        self.compliance_cells = grid.indices(
            [p[0] for p in fwd.compliance_xyz],
            [p[1] for p in fwd.compliance_xyz],
            [p[2] for p in fwd.compliance_xyz],
        )
        self.obs_cells = grid.indices(
            [p[0] for p in fwd.obs_xyz],
            [p[1] for p in fwd.obs_xyz],
            [p[2] for p in fwd.obs_xyz],
        )
        self.source_idx = grid.index(*fwd.source_xyz)

        K = np.stack([np.asarray(s.K, dtype=float) for s in self.scenarios])
        h_left = np.array([fwd.grad * grid.lx * s.gradient_scale
                           for s in self.scenarios], dtype=float)
        self.flow = FlowModelTorch3D(
            grid, K, kv_ratio=aquifer.kv_ratio, phi=aquifer.phi,
            h_left=h_left, h_right=0.0, dtype=self.dtype, device=self.device,
            rtol=rtol, maxiter=self.maxiter,
        )
        self.resp = flow_responses_torch3d(self.flow, self.well_specs, fwd.eps_well,
                                           flow_chunk=flow_chunk)
        self.source_rate = torch.as_tensor(
            np.array([fwd.source_q * fwd.source_c * s.source_scale
                      for s in self.scenarios], dtype=float),
            dtype=self.dtype, device=self.device,
        )
        self.mass_weight = float(aquifer.R * aquifer.phi * grid.cell_volume)
        self.C0 = None
        if fwd.history_years > 0.0:
            # 2001 problem: batched unpumped spin-up (source active for its
            # first year), then the source is removed and the snapshot is t=0.
            t0 = time.time()
            Q0 = torch.zeros(1, self.n_wells, dtype=self.dtype, device=self.device)
            spin = transport_batch3d(
                grid, aquifer, self.flow, self.resp, Q0, fwd.dt,
                fwd.spinup_steps, source_idx=self.source_idx,
                source_rate=self.source_rate, source_steps=fwd.source_steps,
                record_cells=None, store_fields=False,
                rtol=rtol, maxiter=self.maxiter,
            )
            self.C0 = spin.C_final.detach().reshape(self.M, grid.nz, grid.ny, grid.nx)
            self.source_rate = torch.zeros_like(self.source_rate)
            log(f"{self.label} history: {fwd.history_years:.1f} y spin-up "
                f"({fwd.spinup_steps} steps) in {time.time() - t0:.1f}s -> IC "
                f"mean mass {float(self.C0.sum()) * self.mass_weight:.3g}")
        # Transport-solve health: a stalled BiCGSTAB silently feeds wrong J/G/H
        # into the search unless somebody looks, so it is aggregated here and
        # surfaced once, loudly, the first time it goes wrong.
        self.krylov = TorchKrylovReport()
        self._warned_krylov = False
        self.last_report: Optional[TorchKrylovReport] = None

    @property
    def M(self) -> int:
        return len(self.scenarios)

    @property
    def n_wells(self) -> int:
        return self.resp.n_wells

    def _as_Q(self, q) -> torch.Tensor:
        if isinstance(q, torch.Tensor):
            Q = q.to(dtype=self.dtype, device=self.device)
        else:
            Q = torch.as_tensor(np.atleast_2d(np.asarray(q, dtype=float)),
                                dtype=self.dtype, device=self.device)
        if Q.dim() == 1:
            Q = Q.unsqueeze(0)
        if Q.shape[1] != self.n_wells:
            raise ValueError(f"q has {Q.shape[1]} entries, expected {self.n_wells}")
        return Q

    def krylov_hint(self) -> str:
        rep = self.krylov.as_dict()
        return (f"transport {rep['solves']} solves, "
                f"{rep['iterations_per_solve']} it/solve, "
                f"worst residual {rep['worst_residual']:.2e}, "
                f"converged={rep['converged']}, stalled={rep['stalled']}")

    def transport(self, Q: torch.Tensor, store_fields: bool = False) -> TransportBatch3D:
        fwd = self.fwd
        res = self._transport(Q, store_fields)
        self.last_report = res.report
        self.krylov.add(res.report)
        if not res.report.converged and not self._warned_krylov:
            self._warned_krylov = True
            log(f"[torch] warning: {self.label} transport Krylov did not converge "
                f"(worst residual {res.report.worst_residual:.2e}, "
                f"{res.report.worst_iterations} iterations, "
                f"stalled={res.report.stalled}) -- objectives from this point on "
                f"are not trustworthy")
        return res

    def _transport(self, Q: torch.Tensor, store_fields: bool = False) -> TransportBatch3D:
        fwd = self.fwd
        return transport_batch3d(
            self.grid, self.aquifer, self.flow, self.resp, Q, fwd.dt, fwd.nsteps,
            source_idx=self.source_idx, source_rate=self.source_rate,
            source_steps=fwd.source_steps, c_init=self.C0,
            record_cells=self.compliance_cells,
            store_fields=store_fields, rtol=self.rtol, maxiter=self.maxiter,
        )

    def evaluate_many(self, Q, cost: CostConfig3D, keep: bool = False) -> SAAEvaluationBatch3D:
        Q = self._as_Q(Q)
        res = self.transport(Q, store_fields=keep)
        h = self.resp.head(Q)
        h_obs = h[:, :, self.obs_cells]
        out = scenario_objective_batch3d(
            res, Q, h_obs, self.fwd.dt, self.fwd.T, cost, self.mass_weight
        )
        return SAAEvaluationBatch3D(
            Q=Q, J=out["J"], G=out["G"], H=out["H"], tau=out["tau_c"],
            failed=out["failed"], details=out, keep=keep,
        )

    def evaluate(self, q, cost: CostConfig3D, keep: bool = False) -> SAAEvaluation3D:
        batch = self.evaluate_many(np.atleast_2d(np.asarray(q, dtype=float)),
                                   cost, keep=keep)
        J = batch.J[0].detach().cpu().numpy()
        G = batch.G[0].detach().cpu().numpy()
        H = batch.H[0].detach().cpu().numpy()
        tau = batch.tau[0].detach().cpu().numpy()
        failed = batch.failed[0].detach().cpu().numpy()
        details = []
        for m in range(self.M):
            details.append({
                "J": float(J[m]),
                "J_pump": float(batch.details["J_pump"][0, m]),
                "J_treat": float(batch.details["J_treat"][0, m]),
                "J_res": float(batch.details["J_res"][0, m]),
                "J_time": float(batch.details["J_time"][0, m]),
                "G": float(G[m]),
                "H": float(H[m]),
                "tau_c": float(tau[m]),
                "failed": bool(failed[m]),
                "mass_balance_error": float(batch.details["mass_balance_error"][0, m]),
                "v_t": batch.details["v_t"][:, 0, m].detach().cpu().numpy(),
                "C_comp": batch.details["C_comp"][:, 0, m, :].detach().cpu().numpy(),
                "C_well": batch.details["C_well"][:, 0, m, :].detach().cpu().numpy(),
                "C_final": batch.details["C_final"][0, m].detach().cpu().numpy(),
            })
        return SAAEvaluation3D(q, J, G, H, tau, failed, details)


class SAAProblemTorch3D:
    def __init__(self, archive: TorchArchive3D, cost: CostConfig3D, q_max=50.0,
                 Q_max=200.0, alpha=0.05, alpha_h=0.01, rho_g=1e6, rho_h=1e6,
                 g_margin: float = 0.0):
        self.archive = archive
        self.cost = cost
        self.q_max = q_max
        self.Q_max = Q_max
        self.alpha = alpha
        self.alpha_h = alpha_h
        self.rho_g = rho_g
        self.rho_h = rho_h
        self.g_margin = float(g_margin)   # see SAAProblem3D
        self.n_wells = archive.n_wells
        self.n_eval = 0
        self.supports_batching = True

    def batch_objective(self, Q):
        Q = np.atleast_2d(np.asarray(Q, dtype=float))
        Q = np.stack([project_capacity(row, self.q_max, self.Q_max) for row in Q])
        ev = self.archive.evaluate_many(Q, self.cost)
        cg = cvar_batch3d(ev.G, self.alpha)
        ch = cvar_batch3d(-ev.H, self.alpha_h)
        f = (ev.mean_J
             + self.rho_g * torch.clamp(cg + self.g_margin, min=0.0) ** 2
             + self.rho_h * torch.clamp(ch, min=0.0) ** 2)
        self.n_eval += int(Q.shape[0])
        f_np = f.detach().cpu().numpy()
        finite_or_raise3d(f_np, "objective", self.archive.krylov_hint())
        return f_np, ev

    def objective(self, q) -> float:
        f, _ = self.batch_objective(np.atleast_2d(q))
        return float(f[0])


def pattern_search_batched3d(problem: SAAProblemTorch3D, q0, step0=None, tol=1e-3,
                             max_iter=60, max_evals=2000, chunk=None):
    """Generalized pattern search: one batched compass sweep per iteration."""
    q = project_capacity(q0, problem.q_max, problem.Q_max)
    best = problem.objective(q)
    step = step0 if step0 is not None else 0.25 * problem.q_max
    hist = [{"eval": 1, "f": best, "q": q.tolist()}]
    nit = 0
    evals = 1
    while step > tol and nit < max_iter and evals < max_evals:
        cands = []
        for i in range(problem.n_wells):
            for sgn in (1.0, -1.0):
                cand = q.copy()
                cand[i] += sgn * step
                cand = project_capacity(cand, problem.q_max, problem.Q_max)
                if np.allclose(cand, q):
                    continue
                cands.append(cand)
        if not cands:
            step *= 0.5
            nit += 1
            continue
        budget = max(int(max_evals) - evals, 1)
        C = cands[:budget]
        if chunk and chunk > 0 and len(C) > chunk:
            f_parts = []
            for j in range(0, len(C), chunk):
                f_parts.append(problem.batch_objective(np.stack(C[j:j + chunk]))[0])
            f_batch = np.concatenate(f_parts)
        else:
            f_batch = problem.batch_objective(np.stack(C))[0]
        evals += len(f_batch)
        k = int(np.argmin(f_batch))
        improved = bool(f_batch[k] < best - 1e-12)
        if improved:
            q = C[k]
            best = float(f_batch[k])
            hist.append({"eval": evals, "f": best, "q": q.tolist()})
        else:
            step *= 0.5
        nit += 1
        # Same reasoning as the numpy loop: a 60-90 s sweep with no output makes
        # a healthy 20-minute start look hung.
        log(f"  [opt] it={nit} evals={evals} step={step:.3g} best={best:.6g} "
            f"sum_q={q.sum():.2f} active={int((q > 1e-9).sum())}")
    return q, best, nit, hist


def multi_start_batched3d(problem: SAAProblemTorch3D, n_starts=2, seed=0,
                          max_iter=60, max_evals=2000, chunk=None):
    q_max, n = problem.q_max, problem.n_wells
    starts = [np.zeros(n), np.full(n, 0.5 * q_max)]
    if n_starts > 2:
        rng = np.random.default_rng(seed)
        starts += [rng.uniform(0.0, 0.7 * q_max, n) for _ in range(n_starts - 2)]
    best_q, best_f, best_nit, best_hist = None, np.inf, 0, []
    for s, q0 in enumerate(starts[:n_starts]):
        log(f"  multi-start {s + 1}/{min(n_starts, len(starts))} "
            f"(q0 sum={q0.sum():.1f} m3/d)")
        q, f, nit, hist = pattern_search_batched3d(problem, q0, max_iter=max_iter,
                                                   max_evals=max_evals, chunk=chunk)
        log(f"    -> f={f:.4g} nit={nit} evals={problem.n_eval}")
        if f < best_f - 1e-12:
            best_q, best_f, best_nit, best_hist = q, f, nit, hist
    return best_q, best_f, best_nit, best_hist


# ---------------------------------------------------------------------------
# 1D slices through the optimum
# ---------------------------------------------------------------------------
# ``q*`` is a point in n_wells dimensions, which is unplottable.  These helpers
# project it onto one-dimensional lines (one well's rate, the total-pumping
# scale, an equal split, the share between the two largest wells) and score
# every point with the same batched archive the optimizer used, so the *shape*
# of the optimum becomes a 2D curve: penalized f, mean J, cvar_G, reliability.
def _slice_marker(lo: float, hi: float, n: int, marker: float) -> np.ndarray:
    """Even grid that always includes ``marker``, so the curve hits q* exactly."""
    x = np.linspace(lo, hi, n)
    return np.unique(np.sort(np.concatenate([x, [marker]])))


def _slice_coordinate(q, q_max):
    out = []
    for i in range(q.size):
        t = _slice_marker(0.0, q_max, 20, float(q[i]))
        Q = np.tile(q, (t.size, 1))
        Q[:, i] = t
        out.append({"kind": "coordinate", "well": i, "x": t, "Q": Q,
                    "marker": float(q[i])})
    return out


def _slice_scale(q, s_max=2.0):
    s = _slice_marker(0.0, s_max, 20, 1.0)
    Q = s[:, None] * q[None, :]
    return [{"kind": "scale", "x": s, "Q": Q, "marker": 1.0}]


def _slice_equal(q, total_max, n_wells):
    T = np.linspace(0.0, total_max, 21)
    Q = (T / n_wells)[:, None] * np.ones((1, n_wells))
    return [{"kind": "equal", "x": T, "Q": Q, "marker": float(q.sum())}]


def _slice_split(q):
    order = np.argsort(q)[::-1]
    i, j = int(order[0]), int(order[1])
    S = float(q[i] + q[j])
    if S <= 0.0:
        return []
    share = float(q[i] / S)
    alpha = _slice_marker(0.0, 1.0, 20, share)
    Q = np.tile(q, (alpha.size, 1))
    Q[:, i] = alpha * S
    Q[:, j] = (1.0 - alpha) * S
    return [{"kind": "split", "i": i, "j": j, "x": alpha, "Q": Q,
             "marker": share}]


def _slice_score(archive, cost, Q, cfg):
    """Score a (K, n) candidate matrix in one batched call; reduce to curves."""
    ev = archive.evaluate_many(Q, cost)
    mean_J = ev.mean_J.detach().cpu().numpy()
    cg = cvar_batch3d(ev.G, cfg["alpha"]).detach().cpu().numpy()
    ch = cvar_batch3d(-ev.H, cfg["alpha_h"]).detach().cpu().numpy()
    rel = ev.reliability.detach().cpu().numpy()
    f = (mean_J
         + cfg["rho_g"] * np.clip(cg, 0.0, None) ** 2
         + cfg["rho_h"] * np.clip(ch, 0.0, None) ** 2)
    return {"mean_J": mean_J, "f": f, "cvar_G": cg, "reliability": rel,
            "total": np.asarray(Q, dtype=float).sum(axis=1)}


def _slice_plot_coordinates(results, q, q_max, outdir, infeas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coords = [r for r in results if r["kind"] == "coordinate"]
    cols = 3
    rows = int(np.ceil(len(coords) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.4 * rows),
                             squeeze=False)
    for r, ax in zip(coords, axes.ravel()):
        bad = r["reliability"] < infeas
        if bad.any():
            ax.fill_between(r["x"], r["f"].min() - 1, r["f"].max() + 1,
                            where=bad, color="tab:red", alpha=0.08,
                            label="chance infeasible")
        ax.plot(r["x"], r["f"], "k-", lw=2, label="penalized f")
        ax.plot(r["x"], r["mean_J"], "b--", lw=1.4, label="mean J")
        ax.axvline(r["marker"], color="tab:green", lw=1.5, ls=":")
        ax.set_title(f"well {r['well']} (q*={q[r['well']]:.2f})")
        ax.set_xlabel("well rate (m3/d)")
        ax.set_ylabel("objective")
        ax.legend(fontsize=7, loc="best")
    for ax in axes.ravel()[len(coords):]:
        ax.axis("off")
    fig.suptitle("coordinate slices through q*")
    fig.tight_layout()
    fig.savefig(outdir / "coordinate_slices.png", dpi=150)
    plt.close(fig)


def _slice_plot_total(results, q, outdir, infeas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scale = next(r for r in results if r["kind"] == "scale")
    equal = next(r for r in results if r["kind"] == "equal")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(scale["total"], scale["f"], "k-", lw=2, label="mix q = s*q*")
    ax.plot(equal["total"], equal["f"], "tab:gray", lw=1.6, ls="--",
            label="equal split q = (T/n)*1")
    ax.axvline(q.sum(), color="tab:green", ls=":", lw=1.5)
    ax.annotate(f"q* total {q.sum():.1f} m3/d", xy=(q.sum(), scale["f"].min()),
                xytext=(q.sum() * 1.05, scale["f"].max()),
                arrowprops=dict(arrowstyle="->", color="tab:green"), fontsize=8)
    reliab = scale["reliability"]
    ok = np.nonzero(reliab >= infeas)[0]
    if ok.size:
        s_ok = scale["total"][ok[0]]
        ax.axvline(s_ok, color="tab:red", ls="-.", lw=1.2)
        ax.annotate(f"reliability >= {infeas:.2f} at {s_ok:.1f} m3/d",
                    xy=(s_ok, ax.get_ylim()[0]), fontsize=8, color="tab:red",
                    rotation=90, va="bottom")
    ax.set_xlabel("total pumping (m3/d)")
    ax.set_ylabel("penalized objective f")
    ax.set_title("optimized mix vs equal split, vs total pumping")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "total_pumping_slices.png", dpi=150)
    plt.close(fig)


def _slice_plot_split(results, q, outdir, infeas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = [r for r in results if r["kind"] == "split"]
    if not splits:
        return
    r = splits[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bad = r["reliability"] < infeas
    if bad.any():
        ax.fill_between(r["x"], r["f"].min() - 1, r["f"].max() + 1, where=bad,
                        color="tab:red", alpha=0.08, label="chance infeasible")
    ax.plot(r["x"], r["f"], "k-", lw=2, label="penalized f")
    ax.plot(r["x"], r["mean_J"], "b--", lw=1.4, label="mean J")
    ax.axvline(r["marker"], color="tab:green", ls=":", lw=1.5)
    ax.set_xlabel(f"share to well {r['i']}")
    ax.set_ylabel("objective")
    ax.set_title(f"split between wells {r['i']} and {r['j']} "
                 f"(q* share {r['marker']:.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "split_slice.png", dpi=150)
    plt.close(fig)


def run_slices1d(archive, cost, q_star, cfg, outdir):
    """Generate the 1D-slice figures for a finished torch run's q*.

    Reuses ``archive`` (the train archive already on the device) so there is no
    second build and every slice is one batched ``evaluate_many``.  Returns a
    small dict for ``metrics["slices1d"]``.
    """
    q = np.asarray(q_star, dtype=float).ravel()
    q_max = float(cfg["q_max"])
    n = q.size
    log(f"slices1d: projecting q* onto 1D lines (archive M={archive.M})")
    slices = (_slice_coordinate(q, q_max)
              + _slice_scale(q)
              + _slice_equal(q, max(100.0, 2.0 * float(q.sum())), n)
              + _slice_split(q))
    infeas = 1.0 - cfg["alpha"] - 0.01
    results = []
    for sl in slices:
        what = sl["kind"] + (f" well={sl['well']}" if sl["kind"] == "coordinate" else "")
        log(f"slices1d: scoring {what}")
        r = _slice_score(archive, cost, sl["Q"], cfg)
        r.update(sl)
        results.append(r)
    out = outdir / "slices1d"
    out.mkdir(parents=True, exist_ok=True)
    _slice_plot_coordinates(results, q, q_max, out, infeas)
    _slice_plot_total(results, q, out, infeas)
    _slice_plot_split(results, q, out, infeas)
    payload = []
    for r in results:
        payload.append({
            "kind": r["kind"],
            **({"well": r["well"]} if r["kind"] == "coordinate" else {}),
            **({"i": r["i"], "j": r["j"]} if r["kind"] == "split" else {}),
            "x": np.asarray(r["x"]).tolist(),
            "total": np.asarray(r["total"]).tolist(),
            "mean_J": np.asarray(r["mean_J"]).tolist(),
            "f": np.asarray(r["f"]).tolist(),
            "cvar_G": np.asarray(r["cvar_G"]).tolist(),
            "reliability": np.asarray(r["reliability"]).tolist(),
        })
    (out / "slices1d.json").write_text(json.dumps(
        {"q": q.tolist(), "slices": payload}, indent=2))
    log(f"slices1d: wrote {out}")
    return {"dir": str(out), "n_slices": len(results),
            "archive": getattr(archive, "label", "train")}


# ---------------------------------------------------------------------------
# Smart sizing + resource detection
# ---------------------------------------------------------------------------
# 2001 problem: the plume has been spreading for five years before remediation
# starts, so the single downstream point at x = 185 m never sees it.  Monitor a
# lattice over the contaminated footprint instead -- [x0, x1, nx, y0, y1, ny] in
# metres.  See DOCS/2001_problem.txt for the measured extent that fixes it.
COMPLIANCE_2001 = (45.0, 100.0, 4, 10.0, 90.0, 3)

PRESETS = {
    "smoke": dict(nx=12, ny=6, nz=3, nsteps=20, m_train=6, m_test=12,
                  max_evals=20, n_starts=1, n_wells=4),
    "quick": dict(nx=20, ny=10, nz=5, nsteps=40, m_train=12, m_test=24,
                  max_evals=60, n_starts=1, n_wells=6),
    "full": dict(nx=24, ny=12, nz=6, nsteps=80, m_train=24, m_test=48,
                 max_evals=120, n_starts=2, n_wells=6),
    "paper": dict(nx=32, ny=16, nz=8, nsteps=100, m_train=64, m_test=128,
                  max_evals=400, n_starts=3, n_wells=9),
    "paperGPU": dict(nx=64, ny=32, nz=16, nsteps=100, m_train=64, m_test=128,
                     max_evals=400, n_starts=3, n_wells=9),
    # Quadrupled second dimension: ly 100 -> 400 m and ny 32 -> 128, so dy stays
    # 3.125 m (cells stay cubes in the horizontal plane) while the aquifer
    # becomes 200 x 400 x 20 m = 131,072 cells (4x paperGPU).  Motivation: in
    # the paperGPU optimum the dominant well sits at y = 1.56 m, i.e. in the
    # first cell row against the y = 0 no-flow face -- a boundary artifact this
    # box removes.  A longer y-domain needs ~15.3k KL modes for 95% of the
    # log-K variance, hence the raised cap; batch/flow chunking as in level3.
    "paperGPU_big": dict(nx=64, ny=128, nz=16, ly=400.0, nsteps=100,
                         m_train=64, m_test=128, max_evals=400, n_starts=3,
                         n_wells=9, batch_chunk=2, n_kl_cap=16384,
                         flow_chunk=8),
    # 1.5x per-axis refinement of paperGPU: 96x48x24 = 110,592 cells.  The
    # 18-candidate compass sweep at M=64 would need ~20 GB float32, so the
    # sweep is chunked (batch_chunk=6 -> B=384) to stay inside a T4's 16 GB.
    "paperGPU_level2": dict(nx=96, ny=48, nz=24, nsteps=100, m_train=64,
                            m_test=128, max_evals=400, n_starts=3, n_wells=9,
                            batch_chunk=6),
    # 2x per-axis refinement of paperGPU: 128x64x32 = 262,144 cells.  A
    # chunked sweep (batch_chunk=2 -> B=128), a chunked flow solve
    # (flow_chunk=8 -> B=80) and a raised KL cap (16,384 modes) keep the finer
    # grid inside T4 memory and ~95% log-K variance.
    "paperGPU_level3": dict(nx=128, ny=64, nz=32, nsteps=100, m_train=64,
                            m_test=128, max_evals=400, n_starts=3, n_wells=9,
                            batch_chunk=2, n_kl_cap=16384, flow_chunk=8),
    # The 2001 problem: same geometry and physics, but ``history_years`` of
    # unpumped transport (source active for its first year, then removed)
    # form the plume that defines t=0; the wells must clean up that
    # historical contamination, not one that develops during the horizon.
    "paperGPU_2001": dict(nx=64, ny=32, nz=16, nsteps=100, m_train=64,
                          m_test=128, max_evals=400, n_starts=3, n_wells=9,
                          history_years=5.0, compliance_region=COMPLIANCE_2001),
    "paperGPU_2001_level3": dict(nx=128, ny=64, nz=32, nsteps=100,
                                 m_train=64, m_test=128, max_evals=400,
                                 n_starts=3, n_wells=9, batch_chunk=2,
                                 n_kl_cap=16384, flow_chunk=8,
                                 history_years=5.0,
                                 compliance_region=COMPLIANCE_2001),
    # 8,000 cells: 4.6x the "full" preset and 2x "paper" in cell count, at
    # dx = dy = 5 m, dz = 2 m.  Chosen because ell_x = ell_y = 20 m is then
    # resolved by 4 cells (it is 2.4 cells at "full"), and a 30 %-of-thickness
    # screen spans 3 layers (1.8 at "full"), so the vertical structure of a
    # partially penetrating well is actually represented.  Cost measured on
    # this machine: 0.78 s per scenario at nsteps=100, i.e. ~19 s per
    # 24-scenario evaluation, so the search is budget-clamped, deliberately.
    "size_mid": dict(nx=40, ny=20, nz=10, nsteps=100, m_train=24, m_test=48,
                     max_evals=200, n_starts=2, n_wells=6, movie_frames=32),
}


def detect_resources() -> dict:
    cpu = os.cpu_count() or 2
    mem_gb = None
    try:
        import psutil  # type: ignore
        mem_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    in_colab = "COLAB_GPU" in os.environ or "google.colab" in sys.modules
    return {"cpu": cpu, "mem_gb": mem_gb, "colab": in_colab}


def autotune_budget(archive: Archive3D, cost: CostConfig3D, n_wells: int,
                    max_evals: int, n_starts: int, budget_s: float):
    """Measure one real evaluation and clamp ``max_evals`` to the budget."""
    t0 = time.time()
    archive.evaluate(np.zeros(n_wells), cost)
    per_eval = time.time() - t0
    est = max_evals * n_starts * per_eval
    new_evals = max_evals
    if est > budget_s:
        new_evals = max(4, int(max_evals * budget_s / est))
    log(f"calibration: {per_eval:.3f}s per full-archive evaluation "
        f"(est. {est:.0f}s for {max_evals}x{n_starts} evals)")
    if new_evals < max_evals:
        log(f"budget {budget_s:.0f}s clamps max_evals {max_evals} -> {new_evals}")
    return new_evals, per_eval


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def no_pump_field(grid, aquifer_base, scenario, fwd, dummy_well):
    aq = Aquifer3D(
        K=scenario.K, kv_ratio=aquifer_base.kv_ratio, phi=aquifer_base.phi,
        R=aquifer_base.R, alpha_l=aquifer_base.alpha_l,
        alpha_th=aquifer_base.alpha_th, alpha_tv=aquifer_base.alpha_tv,
        decay=aquifer_base.decay,
    )
    flow = FlowModel3D(grid, aq, h_left=fwd.grad * grid.lx * scenario.gradient_scale,
                       h_right=0.0)
    resp = flow_responses_3d(flow, dummy_well, fwd.eps_well)
    flow.release_factorization()
    res = transport_run_3d(
        grid, aq, flow, resp, np.zeros(1), fwd.dt,
        fwd.spinup_steps if fwd.history_years > 0.0 else fwd.nsteps,
        source_idx=grid.index(*fwd.source_xyz),
        source_rate=fwd.source_q * fwd.source_c * scenario.source_scale,
        source_steps=fwd.source_steps,
    )
    return res.C_final


def _refuse_heavy_local(job: str, cfg: dict) -> None:
    """Hard-stop a heavy job on a non-Colab machine (see ``local_guard``)."""
    if _local_guard is None:
        return
    _local_guard.guard(
        job,
        n_cells=int(cfg["nx"]) * int(cfg["ny"]) * int(cfg["nz"]),
        m_train=cfg.get("m_train"),
        n_starts=cfg.get("n_starts"),
    )


def run(cfg: dict, outdir: Path, budget_s: float, plots: bool, zip_results: bool) -> dict:
    _refuse_heavy_local("full3D_colab_run.run", cfg)
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)
    log(f"start out={outdir}")

    # ---- grid / aquifer / KL -------------------------------------------
    grid = Grid3D(cfg["nx"], cfg["ny"], cfg["nz"], cfg["lx"], cfg["ly"], cfg["lz"])
    log(f"grid {grid.nx}x{grid.ny}x{grid.nz} = {grid.n} cells "
        f"({grid.dx:.1f} x {grid.dy:.1f} x {grid.dz:.1f} m)")
    aquifer = Aquifer3D(
        K=np.full((grid.nz, grid.ny, grid.nx), cfg["k0"]),
        kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
        alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"], alpha_tv=cfg["alpha_tv"],
        decay=cfg["decay"],
    )
    kl = KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
              n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
              target_variance=cfg["target_variance"], n_kl_cap=cfg["n_kl_cap"])
    log(f"KL: n_kl={kl.n_kl} retained_variance={kl.retained:.3f} "
        f"(sigma={kl.sigma}, ell=({cfg['ell_x']},{cfg['ell_y']},{cfg['ell_z']}))")

    fwd = ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
        source_xyz=tuple(cfg["source_xyz"]),
        source_q=cfg["source_q"], source_c=cfg["source_c"],
        source_days=cfg["source_days"],
        history_years=cfg["history_years"],
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]],
        eps_well=cfg["eps_well"],
    )
    cost = CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"], window_start=cfg["window_start"],
        h_min=cfg["h_min"], eps_time=cfg["eps_time"],
        alpha=cfg["alpha"], alpha_h=cfg["alpha_h"],
    )
    if cfg["history_years"] > 0.0:
        log(f"2001 problem: {cfg['history_years']:.1f} y of unpumped transport "
            "define t=0; the source is removed for remediation")

    # ---- well layout from the mean no-pumping plume --------------------
    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    z_top, z_bot = z_mid + half, z_mid - half
    dummy_well = np.array([[grid.lx / 2, grid.ly / 2, z_top, z_bot]])
    log("design plume (mean no-pumping field over 5 scenarios)")
    fields = []
    for k in range(5):
        s = sample_scenarios(grid, kl, [9000 + k])[0]
        fields.append(no_pump_field(grid, aquifer, s, fwd, dummy_well))
    Cmean = np.mean(fields, axis=0).reshape(grid.nz, grid.ny, grid.nx)
    # depth-averaged 2D design plume
    C2d = Cmean.mean(axis=0)
    threshold = 0.05 * float(C2d.max())
    mask = C2d >= threshold
    if mask.sum() < 4:
        mask = np.zeros_like(mask, dtype=bool)
        j, i = np.unravel_index(np.argmax(C2d), C2d.shape)
        mask[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2] = True
    plume_xy = np.column_stack([
        grid.x0 + (np.nonzero(mask)[1] + 0.5) * grid.dx,
        grid.y0 + (np.nonzero(mask)[0] + 0.5) * grid.dy,
    ])
    well_specs = (np.atleast_2d(np.asarray(cfg["pin_wells"], dtype=float))
                  if cfg.get("pin_wells") is not None else
                  place_wells_3d(grid, plume_xy, cfg["n_wells"], z_top, z_bot,
                                seed=cfg["seed"]))
    if cfg.get("pin_wells") is not None:
        log("wells: PINNED layout (prior-derived placement bypassed)")
    log(f"wells: {well_specs.shape[0]} partially penetrating "
        f"(screen z in [{z_bot:.1f}, {z_top:.1f}] m)")

    # ---- scenario archives --------------------------------------------
    seeds_tr = [cfg["seed_train"] + i for i in range(cfg["m_train"])]
    seeds_te = [cfg["seed_test"] + i for i in range(cfg["m_test"])]
    train_scen = sample_scenarios(grid, kl, seeds_tr)
    test_scen = sample_scenarios(grid, kl, seeds_te)
    t_arch = time.time()
    train = Archive3D(grid, aquifer, well_specs, train_scen, fwd)
    test = Archive3D(grid, aquifer, well_specs, test_scen, fwd)
    log(f"archives ready: {len(train_scen)} train / {len(test_scen)} test "
        f"scenarios in {time.time() - t_arch:.1f}s")

    # reproducibility check (same seed -> same field)
    sa = sample_scenarios(grid, kl, [4242])[0]
    sb = sample_scenarios(grid, kl, [4242])[0]
    reproducible = bool(np.array_equal(sa.K, sb.K) and np.array_equal(sa.coeffs, sb.coeffs))

    # ---- SAA convergence at a fixed uniform q --------------------------
    q_uniform = np.full(train.n_wells, 0.1 * cfg["q_max"])
    ev_tr_uni = train.evaluate(q_uniform, cost)
    ev_te_uni = test.evaluate(q_uniform, cost)
    Js = ev_te_uni.J
    sizes = [m for m in (4, 8, 16, 32) if m <= Js.size]
    if not sizes or sizes[-1] != Js.size:
        sizes.append(Js.size)
    conv = [{"M": int(m), "mean_J": float(Js[:m].mean()),
             "se_J": float(Js[:m].std(ddof=1) / np.sqrt(m)) if m > 1 else 0.0}
            for m in sizes]

    # ---- smart budget calibration -------------------------------------
    max_evals, per_eval = autotune_budget(
        train, cost, train.n_wells, cfg["max_evals"], cfg["n_starts"], budget_s)

    # ---- optimization --------------------------------------------------
    log(f"optimize: pattern search, {cfg['n_starts']} starts, "
        f"max_evals={max_evals} (per start budget)")
    problem = SAAProblem3D(
        train, cost, q_max=cfg["q_max"], Q_max=cfg["Q_max"],
        alpha=cfg["alpha"], alpha_h=cfg["alpha_h"],
        rho_g=cfg["rho_g"], rho_h=cfg["rho_h"],
        g_margin=cfg.get("g_margin", 0.0),
    )
    t_opt = time.time()
    q_star, f_star, nit, hist = multi_start(
        problem, n_starts=cfg["n_starts"], seed=cfg["seed"],
        max_iter=cfg["max_iter"], max_evals=max_evals,
    )
    log(f"optimization done in {time.time() - t_opt:.1f}s "
        f"(f*={f_star:.4g}, {problem.n_eval} evaluations)")

    ev_tr = train.evaluate(q_star, cost)
    ev_te = test.evaluate(q_star, cost)
    q_none = np.zeros(train.n_wells)
    ev_none = test.evaluate(q_none, cost)

    # ---- gates ---------------------------------------------------------
    alpha = cfg["alpha"]

    def _penalized(ev):
        cg = cvar(ev.G, alpha)
        ch = cvar(-ev.H, cfg["alpha_h"])
        return ev.mean_J + cfg["rho_g"] * max(cg, 0.0) ** 2 \
               + cfg["rho_h"] * max(ch, 0.0) ** 2

    gates = {
        "KL_retained_variance>=0.95": kl.retained >= 0.95,
        "reproducible": reproducible,
        "mass_balance<=1%": ev_te.summary()["max_mass_balance_error"] <= 0.01,
        "test_reliability>=1-alpha-1%": ev_te.reliability >= 1.0 - alpha - 0.01,
        "optimization_improved_vs_no_pump": _penalized(ev_te) < _penalized(ev_none),
        "no_pump_reliability": float(ev_none.reliability),
    }
    metrics = {
        "config": cfg,
        "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n": grid.n},
        "resources": {**detect_resources(), "backend": "numpy",
                      "device": "cpu", "dtype": "float64",
                      "solver": "scipy.splu"},
        "kl": {"n_kl": kl.n_kl, "retained_variance": kl.retained},
        "reproducible": reproducible,
        "saa_convergence": conv,
        "uniform_q": ev_te_uni.summary(),
        "opt": {
            "f_star": float(f_star),
            "q_star": q_star.tolist(),
            "total_pumping": float(q_star.sum()),
            "active_wells": int(np.sum(q_star > 1e-6)),
            "n_evaluations": int(problem.n_eval),
            "nit": nit,
            "per_eval_s": per_eval,
            "train": ev_tr.summary(),
            "test": ev_te.summary(),
            "no_pump_test": ev_none.summary(),
            "test_gap_vs_train": float(
                (ev_te.mean_J - ev_tr.mean_J) / max(abs(ev_tr.mean_J), 1e-12)
            ),
        },
        "wells": well_specs.tolist(),
        "gates": gates,
        "wall_clock_s": time.time() - t0,
    }
    # ---- plume movie (unconditional, self-guarded) ----------------------
    # Deliberately before metrics.json is written: the artifact paths belong in
    # the metrics, and a movie must not be something a later failure can skip.
    metrics["movie"] = _movie_if_enabled(cfg, outdir, grid, test, well_specs,
                                         q_star, fwd, cost)

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (outdir / "policy.json").write_text(json.dumps({
        "q": q_star.tolist(), "wells": well_specs.tolist(),
        "alpha": alpha, "chance": "cvar",
    }, indent=2))
    (outdir / "run_config.json").write_text(json.dumps(cfg, indent=2))

    # ---- figures (optional, guarded) -----------------------------------
    if plots:
        _make_plots(outdir, grid, Cmean, C2d, mask, well_specs, q_star,
                    hist, ev_te, fwd, cost, z_top, z_bot)

    # ---- summary -------------------------------------------------------
    o = metrics["opt"]
    print("\n=== 3D stochastic run: gates ===")
    for k, v in gates.items():
        print(f"  {k}: {v}")
    print(f"\nq* = {np.round(q_star, 2).tolist()} m3/d "
          f"(total {o['total_pumping']:.1f} m3/d, {o['active_wells']} active)")
    print(f"train J = {o['train']['mean_J']:.2f}   test J = {o['test']['mean_J']:.2f}")
    print(f"test reliability = {o['test']['reliability']:.3f}   "
          f"mean cleanup = {o['test']['mean_tau']:.0f} d")
    print(f"results -> {outdir}  ({metrics['wall_clock_s']:.1f}s)")

    if zip_results:
        _zip_results(outdir)
    return metrics


def run_torch(cfg: dict, outdir: Path, budget_s: float, plots: bool,
              zip_results: bool, device: str = "auto", dtype: str = "float64",
              rtol: Optional[float] = None, maxiter: int = 4000) -> dict:
    """Same stochastic pipeline as :func:`run`, on the batched torch backend."""
    if not _HAS_TORCH:
        raise RuntimeError("--backend torch requested but torch is not installed")
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)
    dev = torch_resolve_device(device)
    log(f"start out={outdir} backend=torch device={dev} dtype={dtype}")

    # ---- grid / aquifer / KL -------------------------------------------
    grid = Grid3D(cfg["nx"], cfg["ny"], cfg["nz"], cfg["lx"], cfg["ly"], cfg["lz"])
    log(f"grid {grid.nx}x{grid.ny}x{grid.nz} = {grid.n} cells "
        f"({grid.dx:.1f} x {grid.dy:.1f} x {grid.dz:.1f} m)")
    aquifer = Aquifer3D(
        K=np.full((grid.nz, grid.ny, grid.nx), cfg["k0"]),
        kv_ratio=cfg["kv_ratio"], phi=cfg["phi"], R=cfg["R"],
        alpha_l=cfg["alpha_l"], alpha_th=cfg["alpha_th"], alpha_tv=cfg["alpha_tv"],
        decay=cfg["decay"],
    )
    kl = KL3D(grid, cfg["sigma"], cfg["ell_x"], cfg["ell_y"], cfg["ell_z"],
              n_kl=cfg["n_kl"], k0=cfg["k0"], kv_ratio=cfg["kv_ratio"],
              target_variance=cfg["target_variance"], n_kl_cap=cfg["n_kl_cap"])
    log(f"KL: n_kl={kl.n_kl} retained_variance={kl.retained:.3f} "
        f"(sigma={kl.sigma}, ell=({cfg['ell_x']},{cfg['ell_y']},{cfg['ell_z']}))")

    fwd = ForwardConfig3D(
        dt=cfg["dt"], nsteps=cfg["nsteps"], grad=cfg["grad"],
        source_xyz=tuple(cfg["source_xyz"]),
        source_q=cfg["source_q"], source_c=cfg["source_c"],
        source_days=cfg["source_days"],
        history_years=cfg["history_years"],
        compliance_xyz=[tuple(p) for p in cfg["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in cfg["obs_xyz"]],
        eps_well=cfg["eps_well"],
    )
    cost = CostConfig3D(
        c_e=cfg["c_e"], c_w=cfg["c_w"], c_m=cfg["c_m"], c_tau=cfg["c_tau"],
        c_fail=cfg["c_fail"], creg=cfg["creg"], window_start=cfg["window_start"],
        h_min=cfg["h_min"], eps_time=cfg["eps_time"],
        alpha=cfg["alpha"], alpha_h=cfg["alpha_h"],
    )
    if cfg["history_years"] > 0.0:
        log(f"2001 problem: {cfg['history_years']:.1f} y of unpumped transport "
            "define t=0; the source is removed for remediation")

    # ---- well layout from the mean no-pumping plume (batched on device) --
    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    z_top, z_bot = z_mid + half, z_mid - half
    dummy_well = np.array([[grid.lx / 2, grid.ly / 2, z_top, z_bot]])
    log("design plume (mean no-pumping field over 5 scenarios, torch)")
    design_scen = sample_scenarios(grid, kl, [9000 + k for k in range(5)])
    design = TorchArchive3D(grid, aquifer, dummy_well, design_scen, fwd,
                            device=dev, dtype=dtype, rtol=rtol, maxiter=maxiter,
                            flow_chunk=cfg.get("flow_chunk"), label="design")
    if fwd.history_years > 0.0:
        C_design = design.C0.detach().cpu().numpy()
    else:
        Q0 = torch.zeros(1, 1, dtype=design.dtype, device=design.device)
        C_design = design.transport(Q0, store_fields=True).C_final[0].detach().cpu().numpy()
    Cmean = C_design.mean(axis=0).reshape(grid.nz, grid.ny, grid.nx)
    C2d = Cmean.mean(axis=0)
    threshold = 0.05 * float(C2d.max())
    mask = C2d >= threshold
    if mask.sum() < 4:
        mask = np.zeros_like(mask, dtype=bool)
        j, i = np.unravel_index(np.argmax(C2d), C2d.shape)
        mask[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2] = True
    plume_xy = np.column_stack([
        grid.x0 + (np.nonzero(mask)[1] + 0.5) * grid.dx,
        grid.y0 + (np.nonzero(mask)[0] + 0.5) * grid.dy,
    ])
    well_specs = (np.atleast_2d(np.asarray(cfg["pin_wells"], dtype=float))
                  if cfg.get("pin_wells") is not None else
                  place_wells_3d(grid, plume_xy, cfg["n_wells"], z_top, z_bot,
                                 seed=cfg["seed"]))
    if cfg.get("pin_wells") is not None:
        log("wells: PINNED layout (prior-derived placement bypassed)")
    log(f"wells: {well_specs.shape[0]} partially penetrating "
        f"(screen z in [{z_bot:.1f}, {z_top:.1f}] m)")

    # ---- scenario archives ----------------------------------------------
    seeds_tr = [cfg["seed_train"] + i for i in range(cfg["m_train"])]
    seeds_te = [cfg["seed_test"] + i for i in range(cfg["m_test"])]
    train_scen = sample_scenarios(grid, kl, seeds_tr)
    test_scen = sample_scenarios(grid, kl, seeds_te)
    t_arch = time.time()
    train = TorchArchive3D(grid, aquifer, well_specs, train_scen, fwd,
                           device=dev, dtype=dtype, rtol=rtol, maxiter=maxiter,
                           flow_chunk=cfg.get("flow_chunk"), label="train")
    test = TorchArchive3D(grid, aquifer, well_specs, test_scen, fwd,
                          device=dev, dtype=dtype, rtol=rtol, maxiter=maxiter,
                          flow_chunk=cfg.get("flow_chunk"), label="test")
    log(f"archives ready: {len(train_scen)} train / {len(test_scen)} test "
        f"scenarios in {time.time() - t_arch:.1f}s")

    reproducible = bool(
        np.array_equal(sample_scenarios(grid, kl, [4242])[0].K,
                       sample_scenarios(grid, kl, [4242])[0].K)
    )

    # ---- slices-only mode: skip optimization, slice a supplied q* --------
    if cfg.get("slices_only"):
        q_star = np.asarray(cfg.get("slices_q"), dtype=float).ravel()
        if q_star.size != train.n_wells:
            raise RuntimeError(
                f"--q has {q_star.size} values, expected {train.n_wells}")
        log(f"slices-only: q* = {np.round(q_star, 2).tolist()} "
            f"(sum {q_star.sum():.2f} m3/d)")
        ev_tr = train.evaluate_many(q_star, cost)
        ev_te = test.evaluate_many(q_star, cost)
        slices_info = run_slices1d(train, cost, q_star, cfg, outdir)
        metrics = {
            "config": cfg,
            "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n": grid.n},
            "resources": {**detect_resources(), "backend": "torch",
                           "device": str(dev), "dtype": dtype,
                           "device_name": (torch.cuda.get_device_name(dev)
                                           if dev.type == "cuda" else "cpu"),
                           "torch": torch.__version__,
                           "rtol": (rtol if rtol is not None
                                    else torch_default_rtol(torch_dtype_of(dtype))),
                           "maxiter": int(maxiter),
                           "transport_krylov": train.krylov.as_dict()},
            "mode": "slices-only",
            "q_star": q_star.tolist(),
            "train": ev_tr.summary(),
            "test": ev_te.summary(),
            "slices1d": slices_info,
            "wall_clock_s": time.time() - t0,
        }
        (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (outdir / "policy.json").write_text(json.dumps({
            "q": q_star.tolist(), "wells": well_specs.tolist(),
            "alpha": cfg["alpha"], "chance": "cvar",
        }, indent=2))
        (outdir / "run_config.json").write_text(json.dumps(cfg, indent=2))
        if zip_results:
            _zip_results(outdir)
        log(f"slices-only done -> {outdir} ({metrics['wall_clock_s']:.1f}s)")
        return metrics

    # ---- SAA convergence at a fixed uniform q ---------------------------
    q_uniform = np.full(train.n_wells, 0.1 * cfg["q_max"])
    ev_te_uni = test.evaluate_many(q_uniform, cost)
    Js = ev_te_uni.J[0].detach().cpu().numpy()
    sizes = [m for m in (4, 8, 16, 32) if m <= Js.size]
    if not sizes or sizes[-1] != Js.size:
        sizes.append(Js.size)
    conv = [{"M": int(m), "mean_J": float(Js[:m].mean()),
             "se_J": float(Js[:m].std(ddof=1) / np.sqrt(m)) if m > 1 else 0.0}
            for m in sizes]

    # ---- smart budget calibration ---------------------------------------
    t_cal = time.time()
    train.evaluate_many(np.zeros((1, train.n_wells)), cost)
    per_eval = time.time() - t_cal
    est = cfg["max_evals"] * cfg["n_starts"] * per_eval
    max_evals = cfg["max_evals"]
    if est > budget_s:
        max_evals = max(4, int(cfg["max_evals"] * budget_s / est))
    log(f"calibration: {per_eval:.3f}s per full-archive evaluation "
        f"(est. {est:.0f}s for {cfg['max_evals']}x{cfg['n_starts']} evals)")
    if max_evals < cfg["max_evals"]:
        log(f"budget {budget_s:.0f}s clamps max_evals {cfg['max_evals']} -> {max_evals}")

    # ---- optimization ----------------------------------------------------
    log(f"optimize: batched pattern search, {cfg['n_starts']} starts, "
        f"max_evals={max_evals} (per start budget)")
    problem = SAAProblemTorch3D(
        train, cost, q_max=cfg["q_max"], Q_max=cfg["Q_max"],
        alpha=cfg["alpha"], alpha_h=cfg["alpha_h"],
        rho_g=cfg["rho_g"], rho_h=cfg["rho_h"],
        g_margin=cfg.get("g_margin", 0.0),
    )
    t_opt = time.time()
    q_star, f_star, nit, hist = multi_start_batched3d(
        problem, n_starts=cfg["n_starts"], seed=cfg["seed"],
        max_iter=cfg["max_iter"], max_evals=max_evals,
        chunk=cfg.get("batch_chunk"),
    )
    log(f"optimization done in {time.time() - t_opt:.1f}s "
        f"(f*={f_star:.4g}, {problem.n_eval} evaluations)")

    ev_tr = train.evaluate_many(q_star, cost)
    ev_te = test.evaluate_many(q_star, cost)
    ev_none = test.evaluate_many(np.zeros(train.n_wells), cost)
    s_tr = ev_tr.summary()
    s_te = ev_te.summary()
    s_none = ev_none.summary()

    slices_info = None
    if cfg.get("slices1d"):
        slices_info = run_slices1d(train, cost, q_star, cfg, outdir)

    # ---- gates -----------------------------------------------------------
    alpha = cfg["alpha"]

    def _penalized(ev):
        J = ev.J[0].detach().cpu().numpy()
        G = ev.G[0].detach().cpu().numpy()
        H = ev.H[0].detach().cpu().numpy()
        cg = cvar(G, alpha)
        ch = cvar(-H, cfg["alpha_h"])
        return float(J.mean() + cfg["rho_g"] * max(cg, 0.0) ** 2
                     + cfg["rho_h"] * max(ch, 0.0) ** 2)

    gates = {
        "KL_retained_variance>=0.95": kl.retained >= 0.95,
        "reproducible": reproducible,
        "mass_balance<=1%": s_te["max_mass_balance_error"] <= 0.01,
        "test_reliability>=1-alpha-1%": s_te["reliability"] >= 1.0 - alpha - 0.01,
        "optimization_improved_vs_no_pump": _penalized(ev_te) < _penalized(ev_none),
        "no_pump_reliability": float(s_none["reliability"]),
    }
    metrics = {
        "config": cfg,
        "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n": grid.n},
        "resources": {**detect_resources(), "backend": "torch",
                       "device": str(dev), "dtype": dtype,
                       "device_name": (torch.cuda.get_device_name(dev)
                                       if dev.type == "cuda" else "cpu"),
                       "torch": torch.__version__,
                       "rtol": (rtol if rtol is not None
                                else torch_default_rtol(torch_dtype_of(dtype))),
                       "maxiter": int(maxiter),
                       # 100 steps x 100 scenarios of BiCGSTAB: if these stalled
                       # the objective is not trustworthy, so record them.
                       "transport_krylov": train.krylov.as_dict()},
        "kl": {"n_kl": kl.n_kl, "retained_variance": kl.retained},
        "reproducible": reproducible,
        "saa_convergence": conv,
        "uniform_q": ev_te_uni.summary(),
        "opt": {
            "f_star": float(f_star),
            "q_star": q_star.tolist(),
            "total_pumping": float(q_star.sum()),
            "active_wells": int(np.sum(q_star > 1e-6)),
            "n_evaluations": int(problem.n_eval),
            "nit": nit,
            "per_eval_s": per_eval,
            "train": s_tr,
            "test": s_te,
            "no_pump_test": s_none,
            "test_gap_vs_train": float(
                (s_te["mean_J"] - s_tr["mean_J"]) / max(abs(s_tr["mean_J"]), 1e-12)
            ),
        },
        "wells": well_specs.tolist(),
        "gates": gates,
        "flow_krylov": train.resp.report.as_dict(),
        "slices1d": slices_info,
        "wall_clock_s": time.time() - t0,
    }
    metrics["movie"] = _movie_if_enabled(cfg, outdir, grid, test, well_specs,
                                         q_star, fwd, cost)

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (outdir / "policy.json").write_text(json.dumps({
        "q": q_star.tolist(), "wells": well_specs.tolist(),
        "alpha": alpha, "chance": "cvar",
    }, indent=2))
    (outdir / "run_config.json").write_text(json.dumps(cfg, indent=2))

    if plots:
        from types import SimpleNamespace
        # _make_plots wants the per-scenario vector and its summary scalars; the
        # batched object carries (S, M) tensors, so give it a numpy view rather
        # than teaching the plot code about tensors.
        J_view = ev_te.J[0].detach().cpu().numpy()
        ev_te_view = SimpleNamespace(
            J=J_view, M=ev_te.M, mean_J=float(np.mean(J_view)),
            reliability=float(ev_te.reliability[0].detach().cpu().item()),
            mean_tau=float(np.mean(ev_te.tau[0].detach().cpu().numpy())),
        )
        _make_plots(outdir, grid, Cmean, C2d, mask, well_specs, q_star,
                    hist, ev_te_view, fwd, cost, z_top, z_bot)

    # ---- summary ---------------------------------------------------------
    o = metrics["opt"]
    print("\n=== 3D stochastic run (torch): gates ===")
    for k, v in gates.items():
        print(f"  {k}: {v}")
    print(f"\nq* = {np.round(q_star, 2).tolist()} m3/d "
          f"(total {o['total_pumping']:.1f} m3/d, {o['active_wells']} active)")
    print(f"train J = {o['train']['mean_J']:.2f}   test J = {o['test']['mean_J']:.2f}")
    print(f"test reliability = {o['test']['reliability']:.3f}   "
          f"mean cleanup = {o['test']['mean_tau']:.0f} d")
    print(f"results -> {outdir}  ({metrics['wall_clock_s']:.1f}s)")

    if zip_results:
        _zip_results(outdir)
    return metrics


def _movie_if_enabled(cfg: dict, outdir: Path, grid, archive, well_specs,
                      q_star, fwd, cost) -> dict:
    """Run the movie stage unless the config switched it off.

    On by default and reported either way: a disabled movie is logged as
    ``{"enabled": False}`` rather than silently absent, so nobody has to guess
    whether it ran.
    """
    if not bool(cfg.get("movie", True)):
        log("movie: disabled by cfg['movie']=false (no 3D movie will exist)")
        return {"enabled": False, "reason": "cfg.movie = false"}
    n = int(cfg.get("movie_frames", 24))
    stride = int(cfg.get("movie_stride", 1))
    info = make_plume_movie(outdir / "movies", grid, archive, well_specs,
                            q_star, fwd,
                            cost=cost, n_frames=max(4, n), stride_xy=max(1, stride),
                            stride_z=int(cfg.get("movie_stride_z", 1)))
    info["enabled"] = True
    return info


def _numpy_problem(archive, index: int = 0) -> "ScenarioProblem3D":
    """Return a NumPy :class:`ScenarioProblem3D` for one scenario.

    The movie is rendered by the NumPy reference solver even when the search ran
    on the torch backend (a movie is one scenario, once -- there is nothing to
    batch and the reference is the one with a mass ledger).  A torch archive does
    not hold NumPy problems, so build the single one on demand: one
    factorisation, roughly a millisecond at these grid sizes.
    """
    problems = getattr(archive, "problems", None)
    if problems:
        return problems[index]
    scenarios = list(getattr(archive, "scenarios"))
    aq0 = archive.aquifer
    fwd = archive.fwd
    aq = Aquifer3D(
        K=scenarios[index].K, kv_ratio=aq0.kv_ratio, phi=aq0.phi, R=aq0.R,
        alpha_l=aq0.alpha_l, alpha_th=aq0.alpha_th, alpha_tv=aq0.alpha_tv,
        decay=aq0.decay,
    )
    h_left = fwd.grad * archive.grid.lx * scenarios[index].gradient_scale
    flow = FlowModel3D(archive.grid, aq, h_left=h_left, h_right=0.0)
    resp = flow_responses_3d(flow, archive.well_specs, fwd.eps_well)
    flow.release_factorization()
    rate = fwd.source_q * fwd.source_c * scenarios[index].source_scale
    return ScenarioProblem3D(scenarios[index], flow, resp,
                             archive.source_idx, rate)


def make_plume_movie(movie_dir: Path, grid, archive, well_specs, q_star, fwd,
                     cost=None, n_frames: int = 24, scenario_index: int = 0,
                     stride_xy: int = 1, stride_z: int = 1,
                     eps: float = 1e-6) -> dict:
    """Render ``outdir/movies/``: untreated plume beside the plume under ``q*``.

    This is called unconditionally by :func:`run` -- not from ``_make_plots``,
    not behind ``--plots``, not after the figures.  A run that spent an hour on a
    GPU should not be able to finish without a picture of what the policy did,
    so the movie owns its own guard: any failure is recorded in ``metrics`` and
    in ``movie3d_error.txt`` but cannot abort the run, and the raw field stacks
    are still saved.

    Both panels use the *same* scenario (``scenario_index`` of the archive) and a
    single colour scale, so the difference between them is the pumping and
    nothing else.
    """
    movies = Path(movie_dir)          # the movie output directory, not the run's
    movies.mkdir(parents=True, exist_ok=True)
    info: dict = {"dir": str(movies)}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "SCRIPTS"))
        import plume_movie3d as pmv
    except Exception as exc:
        log(f"movie: renderer unavailable ({exc})")
        (movies / "movie3d_error.txt").write_text(
            f"renderer import failed: {type(exc).__name__}: {exc}\n",
            encoding="utf-8")
        return {"dir": str(movies), "error": f"import: {exc}"}

    try:
        prob = _numpy_problem(archive, int(scenario_index))
        q_star = np.asarray(q_star, dtype=float).ravel()
        common = dict(
            source_idx=prob.source_idx, source_rate=prob.source_rate,
            source_steps=fwd.source_steps, record_cells=archive.compliance_cells,
        )
        stacks = {}
        for tag, q in (("none", np.zeros_like(q_star)), ("opt", q_star)):
            if tag == "opt" and not np.any(q > eps):
                # A degenerate all-zero optimum IS the untreated case; do not pay
                # for the same solve twice, but say so -- two identical panels
                # otherwise look like a rendering bug.
                stacks[tag] = stacks["none"]
                info["degenerate"] = True
                log("movie: q* is all zeros, so both panels show the untreated "
                    "plume (the run found no pumping is worth paying for)")
                continue
            t0 = time.time()
            res = transport_run_3d(
                grid, prob.flow.aquifer, prob.flow, prob.resp, q,
                fwd.dt, fwd.nsteps, capture_n=n_frames, **common)
            meta = dict(
                nx=grid.nx, ny=grid.ny, nz=grid.nz, lx=grid.lx, ly=grid.ly,
                lz=grid.lz, creg=float(getattr(cost, "creg", 1.0)),
                total_pumping=float(np.sum(q)),
                wells=[[float(w[0]), float(w[1]), float(qq),
                        float(w[2]), float(w[3])]
                       for w, qq in zip(archive.well_specs, q)],
                source=[float(v) for v in fwd.source_xyz],
                compliance=[float(v) for v in fwd.compliance_xyz[0]],
                scenario_label=(f"scenario {scenario_index} of "
                                f"{getattr(archive, 'M', 1)}"),
                trace=np.asarray(res.C_record[:, 0], dtype=float)
                if res.C_record is not None and res.C_record.size else None,
            )
            stacks[tag] = pmv.capture_arrays(
                res.frame_times if res.frame_times is not None
                else np.linspace(0, fwd.T, len(res.C_frames)),
                res.C_frames, meta=meta, stride_xy=stride_xy,
                stride_z=stride_z)
            log(f"movie: {tag} field captured ({len(res.C_frames)} frames, "
                f"{time.time() - t0:.1f}s)")
        art = pmv.make_movie(stacks["none"], stacks["opt"], movies,
                             title="plume under the optimized policy")
        for k, v in art.items():
            if k in ("mp4", "gif", "contact", "fields") and v:
                try:
                    info[k] = str(Path(v).relative_to(movies.parent))
                except ValueError:
                    info[k] = str(v)
        if art.get("error"):
            info["error"] = art["error"]
        log(f"movie: {info}")
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        try:
            (movies / "movie3d_error.txt").write_text(
                f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        except Exception:
            pass
        log(f"movie failed ({info['error']}) -- run continues")
    return info


def _make_plots(outdir, grid, Cmean, C2d, mask, well_specs, q_star, hist,
                ev_te, fwd, cost, z_top, z_bot):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log(f"matplotlib unavailable, skipping figures ({exc})")
        return

    X, Y = np.meshgrid(
        grid.x0 + (np.arange(grid.nx) + 0.5) * grid.dx,
        grid.y0 + (np.arange(grid.ny) + 0.5) * grid.dy,
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    pc = ax.pcolormesh(X, Y, C2d, shading="nearest", cmap="viridis")
    ax.scatter(well_specs[:, 0], well_specs[:, 1], marker="v", c="r", s=40,
               label="wells")
    ax.set_title("Depth-averaged design plume and well layout")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(pc, ax=ax, label="mean C (mg/L)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "well_layout.png", dpi=110)
    plt.close(fig)

    if hist:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([h["eval"] for h in hist], [h["f"] for h in hist], "o-")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("best penalised objective")
        ax.set_title("pattern-search convergence (best start)")
        fig.tight_layout()
        fig.savefig(outdir / "figures" / "convergence.png", dpi=110)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(ev_te.J, bins=min(20, max(5, ev_te.M // 5)), alpha=0.7)
    ax.axvline(ev_te.mean_J, color="r", ls="--", label="mean")
    ax.set_xlabel("scenario objective J")
    ax.set_title("test distribution under q*")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "test_distribution.png", dpi=110)
    plt.close(fig)


def _zip_results(outdir: Path):
    zpath = outdir / "colab3d_results.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in outdir.rglob("*"):
            if f.is_file() and f.name != "colab3d_results.zip":
                zf.write(f, f.relative_to(outdir))
    log(f"zipped -> {zpath}")


# ---------------------------------------------------------------------------
# Config / CLI
# ---------------------------------------------------------------------------
def _compliance_points(p: dict, ly: float, z_mid: float) -> list:
    """Compliance monitoring points for a preset.

    Default is the single downstream point at ``compliance_x`` (185 m).  A
    preset may instead give ``compliance_region = [x0, x1, nx, y0, y1, ny]``
    to monitor a lattice over a footprint -- which is what the 2001 problem
    needs, because a plume that has been spreading for years has no single
    downstream point left to guard (see DOCS/2001_problem.txt).
    """
    reg = p.get("compliance_region")
    if not reg:
        return [[p.get("compliance_x", 185.0), 0.5 * ly, z_mid]]
    x0, x1, nx, y0, y1, ny = [float(v) for v in reg]
    xs = np.linspace(x0, x1, max(int(nx), 1))
    ys = np.linspace(y0, y1, max(int(ny), 1))
    return [[float(x), float(y), z_mid] for x in xs for y in ys]


def parse_prior_overrides(items) -> dict:
    """Parse ``--prior key=value`` strings into typed config overrides.

    The prior knobs (grad, k0, sigma, ell_*, source_*, ...) are plain keys of
    the config dict, so one generic flag lets a robustness sweep re-optimise on
    a shifted prior without a new flag per knob.  Values are int, float, or str.
    """
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError("--prior expects key=value, got " + repr(it))
        k, _, v = it.partition("=")
        k = k.strip()
        if not k:
            raise ValueError("--prior has an empty key: " + repr(it))
        v = v.strip()
        if not v:
            raise ValueError("--prior has an empty value: " + repr(it))
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def build_config(preset: str, overrides: dict) -> dict:
    p = dict(PRESETS[preset])
    lx = p.get("lx", 200.0)
    ly = p.get("ly", 100.0)
    lz = p.get("lz", 20.0)
    z_mid = lz / 2.0
    cfg = {
        # grid / domain
        "nx": p["nx"], "ny": p["ny"], "nz": p["nz"],
        "lx": lx, "ly": ly, "lz": lz,
        # aquifer / flow
        "k0": 10.0, "kv_ratio": 0.1, "phi": 0.30, "R": 1.0,
        "grad": 1e-3,
        "alpha_l": 5.0, "alpha_th": 0.5, "alpha_tv": 0.05, "decay": 0.0,
        # random field
        "sigma": 0.5, "ell_x": 20.0, "ell_y": 20.0, "ell_z": 6.0,
        "n_kl": 0, "target_variance": 0.95, "n_kl_cap": p.get("n_kl_cap", 4096),
        # wells
        "n_wells": p["n_wells"], "q_max": 50.0, "Q_max": 200.0,
        "eps_well": 1.5, "z_screen_frac": 0.3,
        # source / compliance / obs: transverse position is the domain centre,
        # so a preset that changes ly keeps the plume in the middle of the box
        "source_xyz": [p.get("source_x", 30.0), 0.5 * ly, z_mid],
        "source_q": 10.0, "source_c": 100.0,
        "source_days": 365.0,
        "history_years": p.get("history_years", 0.0),
        "compliance_xyz": _compliance_points(p, ly, z_mid),
        "obs_xyz": [[p.get("obs_x", 100.0), 0.5 * ly, z_mid]],
        # time
        "dt": 36.5, "nsteps": p["nsteps"],
        # SAA / cost / optim
        "m_train": p["m_train"], "m_test": p["m_test"],
        "alpha": 0.05, "alpha_h": 0.01,
        "c_e": 1.0, "c_w": 1.0, "c_m": 1.0, "c_tau": 1.0, "c_fail": 10.0,
        "creg": 1.0, "window_start": 0.8, "h_min": -10.0, "eps_time": 0.05,
        "rho_g": 1e6, "rho_h": 1e6,
        # mg/L of CVaR headroom the sample is asked to hold.  0.0 reproduces
        # every run made before 2026-12-07 exactly.
        "g_margin": 0.0,
        "max_evals": p["max_evals"], "n_starts": p["n_starts"],
        "max_iter": 60,
        "batch_chunk": p.get("batch_chunk", None),
        "flow_chunk": p.get("flow_chunk", None),
        # plume movie: ON by default, never a per-run decision to forget
        "movie": True, "movie_frames": p.get("movie_frames", 24),
        "movie_stride": 1, "movie_stride_z": 1,
        "seed": 0, "seed_train": 1000, "seed_test": 500000,
    }
    cfg.update(overrides)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="full")
    ap.add_argument("--budget", type=float, default=20.0,
                    help="optimizer wall-clock budget in minutes (default 20)")
    ap.add_argument("--backend", choices=["numpy", "torch"], default="numpy",
                    help="solver backend: numpy/splu (reference) or batched torch (GPU)")
    ap.add_argument("--device", default="auto",
                    help="torch device (auto/cuda/cuda:0/cpu/mps)")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64",
                    help="torch working precision (float32 is the GPU throughput mode)")
    ap.add_argument("--krylov-rtol", type=float, default=None,
                    help="override the Krylov solver tolerance")
    ap.add_argument("--krylov-maxiter", type=int, default=4000,
                    help="max Krylov iterations per solve")
    ap.add_argument("--nx", type=int, default=None)
    ap.add_argument("--ny", type=int, default=None)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--n-starts", type=int, default=None,
                    help="override the preset's number of pattern-search starts")
    ap.add_argument("--m-train", type=int, default=None,
                    help="override the preset's training scenario count")
    ap.add_argument("--m-test", type=int, default=None,
                    help="override the preset's test scenario count")
    ap.add_argument("--max-evals", type=int, default=None,
                    help="override the preset's evaluation budget per start")
    ap.add_argument("--history-years", type=float, default=None,
                    help="2001 problem: years of unpumped transport that form "
                         "the t=0 plume (source active year 1, then removed); "
                         "0 = the standard source-in-horizon problem")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the preset's optimizer/well-layout seed")
    ap.add_argument("--seed-train", type=int, default=None,
                    help="base seed of the training scenarios; default 1000. "
                         "Change it to draw an INDEPENDENT archive of the same "
                         "size (a sampling replica), which --seed does not do")
    ap.add_argument("--seed-test", type=int, default=None,
                    help="base seed of the test scenarios; default 500000")
    ap.add_argument("--batch-chunk", type=int, default=None,
                    help="candidates per batched pattern-search sweep; the sweep "
                         "holds batch_chunk*n_candidates scenarios on the "
                         "device, so a large --m-train on a 16 GB card needs "
                         "this (--m-train 1024 on a T4 -> --batch-chunk 6)")
    ap.add_argument("--flow-chunk", type=int, default=None,
                    help="scenarios per flow-solve batch (memory knob)")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--no-plots", dest="plots", action="store_false",
                    help="skip matplotlib figures")
    ap.add_argument("--zip", dest="zip_results", action="store_true",
                    help="write colab3d_results.zip for download")
    ap.add_argument("--slices1d", action="store_true",
                    help="after optimization, render 1D slices through q* "
                         "(torch backend only; reuses the on-device train archive)")
    ap.add_argument("--slices-only", action="store_true",
                    help="skip optimization and slice a supplied q* (with --q); "
                         "torch backend only")
    ap.add_argument("--q", default=None,
                    help="comma-separated q* vector for --slices-only, e.g. "
                         "\"0,0,0.586,0,0,0,0,34.57,0\"")
    ap.add_argument("--pin-wells-json", default=None, metavar="JSON",
                    help="pin the well layout to a JSON list of [x,y,z_top,z_bot] "
                         "(or an object with a 'wells' key) instead of placing the "
                         "wells on the shifted prior's design plume; needed to "
                         "re-optimise q on a shifted prior at fixed wells")
    ap.add_argument("--prior", action="append", default=None,
                    metavar="KEY=VALUE",
                    help="override one prior/physics knob, e.g. "
                         "--prior grad=0.0005 or --prior sigma=0.65 (repeatable; "
                         "see DOCS/2001_robustness.md)")
    ap.add_argument("--cvar-margin", type=float, default=None, metavar="MG_L",
                    help="mg/L of CVaR headroom the SAA sample must hold: the "
                         "penalty acts on (CVaR_G + margin), so a positive value "
                         "asks the sample to clear the limit with room to spare "
                         "(default 0.0 = penalise max(CVaR_G, 0), the historic "
                         "behaviour).  See DOCS/2001_cvar_margin.md.")
    args = ap.parse_args()

    res = detect_resources()
    log(f"resources: cpu={res['cpu']} mem={res.get('mem_gb')} colab={res['colab']}")

    overrides = {}
    if args.nx is not None:
        overrides["nx"] = args.nx
    if args.ny is not None:
        overrides["ny"] = args.ny
    if args.nz is not None:
        overrides["nz"] = args.nz
    if args.n_starts is not None:
        overrides["n_starts"] = args.n_starts
    if args.m_train is not None:
        overrides["m_train"] = args.m_train
    if args.m_test is not None:
        overrides["m_test"] = args.m_test
    if args.max_evals is not None:
        overrides["max_evals"] = args.max_evals
    if args.history_years is not None:
        overrides["history_years"] = args.history_years
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.seed_train is not None:
        overrides["seed_train"] = args.seed_train
    if args.seed_test is not None:
        overrides["seed_test"] = args.seed_test
    if args.batch_chunk is not None:
        overrides["batch_chunk"] = args.batch_chunk
    if args.flow_chunk is not None:
        overrides["flow_chunk"] = args.flow_chunk
    if args.pin_wells_json:
        raw = args.pin_wells_json.strip()
        if not (raw.startswith("[") or raw.startswith("{")):
            # a path instead of inline JSON: resolve next to this file, which is
            # the repo clone on the VM
            fp = Path(raw)
            if not fp.exists():
                fp = Path(__file__).resolve().parent / raw
            raw = fp.read_text(encoding="utf-8")
        w = json.loads(raw)
        if isinstance(w, dict):
            w = w["wells"]
        overrides["pin_wells"] = [[float(x) for x in row] for row in w]
    if args.prior:
        overrides.update(parse_prior_overrides(args.prior))
    if args.cvar_margin is not None:
        overrides["g_margin"] = args.cvar_margin
    if args.slices1d:
        overrides["slices1d"] = True
    if args.slices_only:
        if args.backend != "torch":
            ap.error("--slices-only requires --backend torch")
        if not args.q:
            ap.error("--slices-only requires --q <comma-separated vector>")
        try:
            q_vec = [float(x) for x in args.q.split(",") if x.strip() != ""]
        except ValueError:
            ap.error("--q must be comma-separated numbers")
        overrides["slices_only"] = True
        overrides["slices_q"] = q_vec
    cfg = build_config(args.preset, overrides)
    _refuse_heavy_local("full3D_colab_run --preset " + args.preset, cfg)

    n_cells = cfg["nx"] * cfg["ny"] * cfg["nz"]
    if args.backend == "numpy" and n_cells > 200_000:
        log(f"warning: {n_cells} cells is large for a sparse LU; "
            "consider a smaller --nz or --preset")
    if cfg["nz"] >= cfg["ny"]:
        log("warning: nz >= ny; vertical layers are meant to be coarse (nz << nx, ny)")

    out = Path(args.out) if args.out else Path("out3d_colab") / f"run_{args.preset}"
    if args.backend == "torch":
        run_torch(cfg, out, budget_s=args.budget * 60.0, plots=args.plots,
                  zip_results=args.zip_results, device=args.device,
                  dtype=args.dtype, rtol=args.krylov_rtol,
                  maxiter=args.krylov_maxiter)
    else:
        run(cfg, out, budget_s=args.budget * 60.0, plots=args.plots,
            zip_results=args.zip_results)


if __name__ == "__main__":
    main()
