#!/usr/bin/env python3
"""hybrid_m128_colab.py -- the recipe the thesis recommends, measured.

``nlp3d.py`` ended on a practical observation: the exact adjoint descends further
than the compass, but from a cold start it cannot even reach the feasible manifold
(at M_train=128 the unpumped design has CVaR_G +22.4 mg/L, and SLSQP walks back to
q=0).  The compass does not need a gradient to find a feasible design; it needs
only patience.  So the recommended recipe is HYBRID: let the compass supply a
feasible seed, then let SLSQP with the exact adjoint polish it.

That combination had never been run.  This script runs it, on a Colab GPU, at the
paper scale where the comparison was made: paper preset (32x16x8 = 4096 cells,
n_kl=1419, nine wells), M_train = M_test = 128, seeded with the design the compass
actually returned at that sample (six wells, 47.95 m3/d, f = 540 601.4, test
reliability 0.953).

It is a thin driver: it clones the repository at a pinned commit, imports
``nlp3d`` from the clone (so the SLSQP path, the adjoint and the scoring are the
same code the workstation used, not a copy), and calls its ``main()`` with
``--q0`` set to the compass design.

Usage on the VM (the Colab CLI ships one file)::

    python hybrid_m128_colab.py --commit <sha> --out run_hybrid_m128
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = "https://github.com/sergiolucero/TesisNov26"

# The compass design measured at M_train=128 (compass_m128.json, T4, 2026-12-03):
# six active wells, sum 47.95 m3/d, f = 540 601.4, test mean J 540 298.9,
# test reliability 0.9531 [0.902, 0.978].
Q_COMPASS = [10.3516, 12.5488, 12.3535, 12.5488, 0.0488, 0.0, 0.0, 0.0977, 0.0]
F_COMPASS = 540601.4
J_TEST_COMPASS = 540298.9
REL_COMPASS = 0.9531


def log(msg: str) -> None:
    print(f"[hybrid] {msg}", flush=True)


def resolve_repo(commit: str) -> Path:
    """Use the checkout we are in if it is the repository, else clone it there."""
    if Path("full3D_colab_run.py").exists() and Path("SCRIPTS/nlp3d.py").exists():
        log(f"using the current checkout at {Path('.').resolve()}")
        return Path(".").resolve()

    work = Path("/content") if Path("/content").exists() else Path(".")
    dest = work / "repo"
    if not (dest / "SCRIPTS" / "nlp3d.py").exists():
        log(f"cloning {REPO} -> {dest}")
        subprocess.check_call(["git", "clone", "--quiet", "--filter=blob:none", REPO, str(dest)])
    subprocess.check_call(["git", "-C", str(dest), "fetch", "--quiet", "origin"])
    subprocess.check_call(["git", "-C", str(dest), "checkout", "--quiet", commit])
    head = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    log(f"repo at {dest} commit {head}")
    return dest


def ensure_pyomo() -> None:
    """nlp3d imports pyomo_opt, which needs pyomo at import time (HiGHS is unused)."""
    try:
        import pyomo.environ  # noqa: F401
        log("pyomo already present")
    except Exception:
        log("installing pyomo + highspy (import-time dependency of pyomo_opt)")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "pyomo", "highspy"]
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--m-train", type=int, default=128)
    ap.add_argument("--m-test", type=int, default=128)
    ap.add_argument("--maxiter", type=int, default=15)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--q0", default=",".join(str(q) for q in Q_COMPASS),
                    help="seed, default = the measured compass design")
    ap.add_argument("--out", default="run_hybrid_m128")
    args = ap.parse_args()

    t0 = time.time()
    root = resolve_repo(args.commit)
    ensure_pyomo()

    outdir = root / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "nlp3d.json"

    sys.path.insert(0, str(root / "SCRIPTS"))
    import os

    os.chdir(root)  # adjoint3d/pyomo_opt resolve full3D_colab_run.py from cwd
    import nlp3d  # noqa: E402  (needs the clone on sys.path and cwd at the repo)

    argv = [
        "nlp3d.py",
        "--grid", "paper",
        "--m-train", str(args.m_train),
        "--m-test", str(args.m_test),
        "--starts", "1",
        "--q0", args.q0,
        "--maxiter", str(args.maxiter),
        "--chunk", str(args.chunk),
        "--formulation", "constrained",
        "--compass-evals", "0",
        "--out", str(json_path),
    ]
    log("nlp3d " + " ".join(argv[1:]))
    sys.argv = argv
    rc = nlp3d.main()
    log(f"nlp3d finished rc={rc} in {time.time() - t0:.1f}s")

    summary = {"q0_compass": [float(x) for x in args.q0.split(",")],
               "compass_reference": {"f": F_COMPASS, "test_mean_J": J_TEST_COMPASS,
                                     "test_reliability": REL_COMPASS}}
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        rows = (data.get("nlp") or {}).get("results") or []
        if rows:
            r = rows[0]
            summary["hybrid"] = {
                "f_true": r.get("f_true"),
                "sum_q": float(sum(r.get("q") or [])),
                "active_wells": int(sum(1 for x in (r.get("q") or []) if x > 1e-6)),
                "q": r.get("q"),
                "nit": r.get("nit"),
                "grad_evals": r.get("grad_evals"),
                "message": r.get("message"),
                "wall_s": (data.get("nlp") or {}).get("wall_s"),
            }
        test = (data.get("test") or {})
        if "nlp" in test:
            summary["hybrid_test"] = {
                k: test["nlp"].get(k) for k in ("mean_J", "reliability", "wilson", "cvar_G")
                if k in test["nlp"]
            }
        if "no_pump" in test:
            summary["no_pump_test"] = {
                k: test["no_pump"].get(k) for k in ("mean_J", "reliability")
                if k in test["no_pump"]
            }
    (outdir / "hybrid_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    log(f"compass seed f={F_COMPASS:,.1f}  test {J_TEST_COMPASS:,.1f}  rel {REL_COMPASS:.4f}")
    if "hybrid" in summary:
        h = summary["hybrid"]
        log(f"hybrid       f={h.get('f_true', float('nan')):,.1f}  "
            f"sum_q={h.get('sum_q', float('nan')):.2f}  "
            f"grad_evals={h.get('grad_evals')}  nit={h.get('nit')}")
    if "hybrid_test" in summary:
        ht = summary["hybrid_test"]
        log(f"hybrid test  mean_J={ht.get('mean_J', float('nan')):,.1f}  "
            f"rel={ht.get('reliability', float('nan')):.4f}  "
            f"wilson={ht.get('wilson')}  cvar_G={ht.get('cvar_G')}")

    zpath = outdir / "hybrid_results.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("nlp3d.json", "hybrid_summary.json"):
            f = outdir / name
            if f.exists():
                z.write(f, name)
    log(f"results -> {outdir}")
    log(f"zipped -> {zpath}  ({zpath.stat().st_size} bytes)")
    log(f"total wall {time.time() - t0:.1f}s")
    return 0

if __name__ == "__main__":
    sys.exit(main())
