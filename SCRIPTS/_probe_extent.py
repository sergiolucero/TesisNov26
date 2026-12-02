"""Where does the 2001 plume actually go?  (temporary extent probe)

Builds the level3 2001 setup (5-year unpumped spin-up), marches it to the end of
the remediation horizon with no pumping, and reports, for every downstream cell,
the maximum concentration over the compliance window.  The output is the extent
map that the expanded compliance region must cover.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("f3", ROOT / "full3D_colab_run.py")
f3 = importlib.util.module_from_spec(spec)
sys.modules["f3"] = f3
spec.loader.exec_module(f3)

sys.path.insert(0, str(ROOT / "SCRIPTS"))
from probe_2001 import build_level3_like  # noqa: E402


cfg_z_screen = 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=64)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--n-scen", type=int, default=1)
    ap.add_argument("--history-years", type=float, default=5.0)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    grid, arch, cost, cfg = build_level3_like(
        args.nx, args.ny, args.nz, args.n_scen, args.history_years,
        dtype=args.dtype, device="cpu")
    fwd = arch.fwd
    print("archive ready", flush=True)

    M = args.n_scen
    Q = torch.zeros(1, arch.n_wells, dtype=dtype)
    tb = arch.transport(Q, store_fields=True)
    C = tb.fields                                # (nsteps+1, S, M, n)
    nt = int(fwd.nsteps)
    i0 = int((nt + 1) * float(cost.window_start))
    Cw = C[i0:]                                  # window steps (+ final field)
    peak = Cw.reshape(-1, grid.nz, grid.ny, grid.nx).amax(dim=0).unsqueeze(0)
    print(f"steps {Cw.shape[0]}  peak C overall {float(peak.max()):.4g}", flush=True)

    for m in range(M):
        pk = peak[m]
        cmax_t = pk.amax(dim=0)                   # (ny,nx) max over depth
        cmax_d = pk.mean(dim=0)                   # (ny,nx) depth-averaged peak
        for thr in (0.5, 1.0, 5.0):
            ys, xs = torch.nonzero(cmax_t > thr, as_tuple=True)
            if xs.numel():
                print(f"  scen {m} thr {thr:>4}: cells {xs.numel():6d} "
                      f"x[{int(xs.min())},{int(xs.max())}] "
                      f"y[{int(ys.min())},{int(ys.max())}] "
                      f"= x[{float(xs.min() * grid.dx):.1f},{float(xs.max() * grid.dx):.1f}]m "
                      f"y[{float(ys.min() * grid.dy):.1f},{float(ys.max() * grid.dy):.1f}]m",
                      flush=True)
            else:
                print(f"  scen {m} thr {thr:>4}: none", flush=True)

    # depth-averaged-ish profile: max over y,z of the peak, per x column
    prof = peak.amax(dim=(1, 2)).amax(dim=0)      # (nx,)
    print("\n x[m]  max C (window, any y/z)")
    for i in range(0, grid.nx, max(1, grid.nx // 32)):
        print(f" {i * grid.dx:6.1f}  {float(prof[i]):9.4g}")


if __name__ == "__main__":
    main()
