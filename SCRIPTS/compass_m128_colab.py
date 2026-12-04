"""Run the paper-grid compass search at M_train = 128 on a Colab GPU.

The thesis table `tab:3d-optimiser-paper` has one unmeasured row: the compass at
M_train = 128.  It cannot be measured on the workstation (three attempts died in
the allocator with < 1 GB free on a shared 8 GB box), so it is measured here
instead.  The workstation is a driver only: this script does all the transport
solves on the VM.

The Colab CLI ships exactly ONE file, so this script fetches the rest of the
repository itself: it clones https://github.com/sergiolucero/TesisNov26 at a
pinned commit into /content, imports the real simulator from it (no duplicated
physics), builds the identical problem the local runs built, runs the compass,
scores the policy on the held-out test archive, and writes a zip that the driver
downloads.

Reproduce the local row exactly:
  * grid / aquifer / KL from f3.build_config("paper", {}), M_train seeds 1000+i,
    M_test seeds 500000+i, alpha 0.05, rho_g 1e6, q_max 50, Q_max 200;
  * wells placed from the 5-scenario design plume (seeds 9000+k) thresholded at
    5% of peak, hexagon via place_wells_3d(..., seed=0) -- the same nine wells as
    the M=40 runs, so the only thing that changes is the sample size;
  * the SCALAR first-improving compass (f3.pattern_search) that produced the
    M=40 row, not the batched argmin variant, so the rows stay comparable;
  * scoring by f3's own SAAProblemTorch3D.objective on the test archive, plus a
    Wilson interval computed here.

Usage on the VM:
  python compass_m128_colab.py --commit <sha> --m-train 128 --evals 200 \
      --out compass_m128 --variant scalar --dtype float32

Prints 'results ->' and 'zipped ->' at the end so notify_runs.py / the .bat loop
can detect completion without parsing anything else.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = "https://github.com/sergiolucero/TesisNov26"
WORK = Path("/content") if Path("/content").exists() else Path(".").resolve()
Z = 1.959963984540054      # same constant as certify_policy / certify_gpu


# ---------------------------------------------------------------------------
# the repository
# ---------------------------------------------------------------------------
def _repo(commit: str) -> Path:
    """Return a checkout of the pinned commit, cloning it if needed."""
    if Path("full3D_colab_run.py").exists():        # already inside a checkout
        return Path(".").resolve()
    dst = WORK / "repo"
    if not (dst / "full3D_colab_run.py").exists():
        if not dst.exists():
            print(f"[repo] cloning {REPO} -> {dst}", flush=True)
            subprocess.run(["git", "clone", "--filter=blob:none", REPO, str(dst)],
                           check=True, capture_output=True, text=True)
        if commit:
            # tolerate a SHA that is not a branch tip: check locally first
            have = subprocess.run(["git", "-C", str(dst), "cat-file", "-e",
                                   f"{commit}^{{commit}}"], capture_output=True)
            if have.returncode != 0:
                for cmd in (["fetch", "--quiet", "origin", commit],
                            ["fetch", "--quiet", "origin"]):
                    subprocess.run(["git", "-C", str(dst)] + cmd,
                                   check=False, capture_output=True, text=True)
            subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", "--detach",
                            commit], check=False, capture_output=True, text=True)
    head = subprocess.run(["git", "-C", str(dst), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True)
    print(f"[repo] at {dst} commit {head.stdout.strip() or '?'}", flush=True)
    return dst


def load_f3(root: Path):
    if "f3" in sys.modules:
        return sys.modules["f3"]
    spec = importlib.util.spec_from_file_location("f3", root / "full3D_colab_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["f3"] = mod                    # dataclasses need the registration
    spec.loader.exec_module(mod)
    return mod


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + Z * Z / n
    c = p + Z * Z / (2 * n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


# ---------------------------------------------------------------------------
# the problem: a copy of pyomo_opt.build() without the pyomo import
# ---------------------------------------------------------------------------
def build(f3, preset: str, m_train: int, m_test: int, dtype: str, device: str,
          flow_chunk: int | None = None, n_wells: int | None = None, seed: int = 0):
    import numpy as np

    cfg = f3.build_config(preset, {})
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
                 target_variance=cfg["target_variance"], n_kl_cap=cfg["n_kl_cap"])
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

    z_mid = grid.lz / 2.0
    half = 0.5 * cfg["z_screen_frac"] * grid.lz
    z_top, z_bot = z_mid + half, z_mid - half
    dummy = np.array([[grid.lx / 2, grid.ly / 2, z_top, z_bot]])
    design = f3.TorchArchive3D(grid, aquifer, dummy,
                               f3.sample_scenarios(grid, kl, [9000 + k for k in range(5)]),
                               fwd, device=device, dtype=dtype, label="design",
                               flow_chunk=flow_chunk or cfg.get("flow_chunk"))
    C = (design.C0.detach().cpu().numpy() if fwd.history_years > 0
         else design.transport(np.zeros((1, 1))).C_final[0].detach().cpu().numpy())
    C2d = C.mean(axis=0).reshape(grid.nz, grid.ny, grid.nx).mean(axis=0)
    mask = C2d >= 0.05 * float(C2d.max())
    plume_xy = np.column_stack([
        grid.x0 + (np.nonzero(mask)[1] + 0.5) * grid.dx,
        grid.y0 + (np.nonzero(mask)[0] + 0.5) * grid.dy])
    wells = f3.place_wells_3d(grid, plume_xy, cfg["n_wells"], z_top, z_bot, seed=seed)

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
    print(f"[build] grid {grid.nx}x{grid.ny}x{grid.nz}={grid.n}  n_kl={kl.n_kl}  "
          f"wells={wells.shape[0]}  M_train={m_train} M_test={m_test}  "
          f"alpha={cfg['alpha']} (alpha*M={cfg['alpha'] * m_train:g})", flush=True)
    print("[build] wells (x,y):", np.round(wells[:, :2], 1).tolist(), flush=True)
    return cfg, grid, wells, train, test, cost, problem


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="", help="commit to clone (must be pushed)")
    ap.add_argument("--preset", default="paper")
    ap.add_argument("--m-train", type=int, default=128)
    ap.add_argument("--m-test", type=int, default=128)
    ap.add_argument("--evals", type=int, default=200, help="compass evaluation budget")
    ap.add_argument("--variant", default="scalar", choices=("scalar", "batched"))
    ap.add_argument("--chunk", type=int, default=None,
                    help="candidate batch for --variant batched")
    ap.add_argument("--flow-chunk", type=int, default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="compass_m128")
    args = ap.parse_args()

    import numpy as np

    root = _repo(args.commit)
    f3 = load_f3(root)
    torch = f3.torch
    if torch.cuda.is_available():
        print(f"[gpu] {torch.cuda.get_device_name(0)}", flush=True)

    t_build = time.time()
    cfg, grid, wells, train, test, cost, problem = build(
        f3, args.preset, args.m_train, args.m_test, args.dtype, args.device,
        flow_chunk=args.flow_chunk)
    build_s = time.time() - t_build
    n = wells.shape[0]

    # cold start from zero, exactly like the local runs
    t0 = time.time()
    q0 = np.zeros(n)
    if args.variant == "batched":
        q, f, nit, hist = f3.pattern_search_batched3d(
            problem, q0, max_evals=args.evals, chunk=args.chunk)
    else:
        q, f, nit, hist = f3.pattern_search(problem, q0, max_evals=args.evals)
    wall = time.time() - t0
    evals = int(problem.n_eval)
    per_eval = wall / max(evals, 1)
    print(f"[compass] f={f:.6g} sum_q={q.sum():.3f} active={int((q > 1e-9).sum())} "
          f"nit={nit} evals={evals} wall={wall:.1f}s ({per_eval:.2f}s/eval)", flush=True)
    print("[compass] q =", np.round(q, 4).tolist(), flush=True)

    # score on the held-out archive, the same way the local rows were scored
    def score(qq, name):
        ev = test.evaluate(qq, cost)
        G = np.asarray(ev.G).ravel()
        J = np.asarray(ev.J).ravel()
        hits = int((G <= 0).sum())
        rel = hits / G.size
        lo, hi = wilson(hits, int(G.size))
        print(f"[score] {name:9s} sum={qq.sum():7.2f} | test mean_J {J.mean():10.1f} "
              f"rel {rel:.4f} [{lo:.3f}, {hi:.3f}] CVaR_G {f3.cvar(G, cost.alpha):+.3f}",
              flush=True)
        return {"q": [float(x) for x in qq], "sum_q": float(qq.sum()),
                "mean_J": float(J.mean()), "reliability": rel,
                "hits": hits, "n": int(G.size), "wilson": [float(lo), float(hi)],
                "cvar_G": float(f3.cvar(G, cost.alpha)),
                "min_G": float(G.min())}

    t_s = time.time()
    scores = {"compass": score(q, "compass"), "no_pump": score(np.zeros(n), "no-pump")}
    print(f"[score] held-out scoring took {time.time() - t_s:.1f}s", flush=True)

    out = {
        "preset": args.preset, "variant": args.variant, "dtype": args.dtype,
        "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n": grid.n},
        "n_kl": int(getattr(train, "n_kl", 0) or 0),
        "m_train": args.m_train, "m_test": args.m_test, "alpha": cfg["alpha"],
        "evals_budget": args.evals, "wells": wells.tolist(),
        "compass": {"f": float(f), "q": [float(x) for x in q], "nit": int(nit),
                    "evals": evals, "wall_s": wall, "s_per_eval": per_eval},
        "build_s": build_s, "scores": scores,
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "hist": hist[-60:],
        "commit": subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
        "wall_clock_s": time.time() - t_build,
    }

    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "compass_m128.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[compass] results -> {outdir / 'compass_m128.json'}", flush=True)

    zp = outdir / "compass_results.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(outdir / "compass_m128.json", "compass_m128.json")
    print(f"[compass] zipped -> {zp}  ({zp.stat().st_size} bytes)", flush=True)
    print(f"[compass] total wall {out['wall_clock_s']:.1f}s on {out['gpu']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
