#!/usr/bin/env python3
"""local_guard.py -- refuse to start a heavy simulation on this machine.

THE RULE
--------
Heavy simulations run on Colab.  Never here.  This laptop has ~8 GB of RAM with
roughly 1.5 GB free, and the compute is paid for on Colab, so a local launch
does not just fail -- it thrashes the machine for an hour and then dies, or
finishes slowly enough to look like a result.

"Here" is anything that is not a Colab runtime.  "Heavy" is any of:

    cells   > 8,192      (paperGPU = 32,768; level3 = 262,144)
    m_train > 16         (training scenarios per SAA evaluation)
    n_scen  > 256        (certification scenarios in one part)
    starts  > 1          (independent search starts for one policy)

`smoke` (216 cells, m_train 6) and `quick` (1,000 cells, m_train 12) are the
only `full3D_colab_run` presets that pass.  `full` is blocked on m_train 24 and
on its two starts, `paper` on m_train 64, and everything above that on cells:
`paperGPU`, `paperGPU_big`, `paperGPU_level2`, `paperGPU_level3`,
`paperGPU_2001`, `paperGPU_2001_level3`, `size_mid`.

Scoring 128 already-computed scenarios on the `paper` grid is a legitimate
local smoke test (0.4 s/scenario) and stays allowed; anything that *searches*
for a policy does not.

To run a heavy job, do it on a runtime:

    python colab_runner.py full3D_colab_run.py --gpu T4 -- --preset paperGPU_2001
    python SCRIPTS/run_detached_colab.py --gpu t4 --preset paperGPU_2001 -- ...

ESCAPE HATCH (deliberate, not accidental)
-----------------------------------------
Setting ``TESIS_ALLOW_LOCAL_HEAVY=1`` in the environment lets one heavy launch
through, after printing a banner that says so.  That is for a measured, short,
"I need one number and I am watching it" experiment -- if you find yourself
setting it twice, the job belongs on Colab.

    python local_guard.py                      # report the verdict here
    python local_guard.py --preset paperGPU    # verdict for one job

Wired into: ``full3D_colab_run.run`` / ``.main``, ``run_full3d.py``,
``SCRIPTS/nlp3d.py``, ``SCRIPTS/certify_all.py``, ``SCRIPTS/pyomo_opt.py`` and
``SCRIPTS/certify_gpu.py`` (last one carries an inline copy because ``colab run``
ships a single file).  ``tests/test_local_guard.py`` pins the thresholds.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ALLOW_ENV = "TESIS_ALLOW_LOCAL_HEAVY"
ON_COLAB_ENV = "TESIS_ON_COLAB"

# Cost thresholds.  Keep in sync with tests/test_local_guard.py.
LOCAL_MAX_CELLS = 8_192
LOCAL_MAX_M_TRAIN = 16
LOCAL_MAX_SCENARIOS = 256
LOCAL_MAX_STARTS = 1

# If less than this is free, a `quick`-sized job is a bad idea.  This box idles
# at 0.9-1.5 GB free out of 8 GB, so the floor is deliberately low: it catches a
# machine that is already swapping, not one that is merely busy.  Jobs smaller
# than FLOOR_MIN_CELLS are never refused for RAM -- they need none.
MIN_FREE_GB = 0.5
FLOOR_MIN_CELLS = 1_000

EXIT_BLOCKED = 3

COLAB_ENV_MARKERS = (
    "COLAB_GPU",
    "COLAB_RELEASE_TAG",
    "COLAB_TPU_ADDR",
    "COLAB_BACKEND_URL",
    "COLAB_KERNEL_MANAGER",
)

_HOWTO = """\
  Run it on a Colab runtime instead:

      python colab_runner.py full3D_colab_run.py --gpu T4 -- --preset <preset>
      python SCRIPTS/run_detached_colab.py --gpu T4 --dtype float32 \\
          --preset <preset> --budget 175 --out out3d_colab/run_<tag>

  Local presets are `smoke` (seconds) and `quick` (a minute).  Anything that
  takes longer than that is a Colab job -- see AGENTS.md, rule 0.
"""


# ---------------------------------------------------------------------------
# Where am I?
# ---------------------------------------------------------------------------
def on_colab() -> bool:
    """True if this process is running on a Colab runtime."""
    if os.environ.get(ON_COLAB_ENV, "").strip().lower() in {"1", "true", "yes"}:
        return True
    if any(os.environ.get(k) for k in COLAB_ENV_MARKERS):
        return True
    if "google.colab" in sys.modules:
        return True
    # A runtime's working tree lives under /content and ships a dist-packages
    # directory; a Windows or macOS laptop has neither.
    try:
        if Path("/content").is_dir():
            return (Path("/usr/lib/python3/dist-packages").is_dir()
                    or Path("/usr/local/lib/python3/dist-packages").is_dir())
    except OSError:
        pass
    return False


def _mem() -> dict:
    """Total/available RAM in GB; values are None if psutil is missing."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return {"total_gb": vm.total / 2**30, "free_gb": vm.available / 2**30}
    except Exception:
        return {"total_gb": None, "free_gb": None}


def _mem_text(mem: dict) -> str:
    if mem["total_gb"] is None:
        return "RAM unknown (psutil not installed)"
    return f"{mem['total_gb']:.1f} GB total, {mem['free_gb']:.2f} GB free"


# ---------------------------------------------------------------------------
# Is this job heavy?
# ---------------------------------------------------------------------------
def heavy_reason(n_cells=None, m_train=None, n_scen=None,
                 n_starts=None) -> str | None:
    """The first threshold this job trips, or None if it fits locally."""
    if n_cells is not None and n_cells > LOCAL_MAX_CELLS:
        return f"{n_cells:,} cells > {LOCAL_MAX_CELLS:,} (local cap)"
    if m_train is not None and m_train > LOCAL_MAX_M_TRAIN:
        return f"m_train {m_train} > {LOCAL_MAX_M_TRAIN} training scenarios"
    if n_scen is not None and n_scen > LOCAL_MAX_SCENARIOS:
        return (f"{n_scen:,} scenarios > {LOCAL_MAX_SCENARIOS} "
                f"(certification belongs on a runtime)")
    if n_starts is not None and n_starts > LOCAL_MAX_STARTS:
        return f"{n_starts} search starts > {LOCAL_MAX_STARTS}"
    return None


def preset_cost(preset: str):
    """(cells, m_train, n_starts) for a ``full3D_colab_run.PRESETS`` name."""
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import full3D_colab_run as f3d  # local import: keeps this module cheap

    p = f3d.PRESETS[preset]
    cells = int(p["nx"]) * int(p["ny"]) * int(p["nz"])
    return cells, p.get("m_train"), p.get("n_starts")


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------
def guard(job: str, *, n_cells=None, m_train=None, n_scen=None,
          n_starts=None, quiet: bool = False) -> None:
    """Exit with ``EXIT_BLOCKED`` if `job` is heavy and we are not on a runtime.

    Returns quietly when the job is allowed.  Deliberately a hard exit and not
    a warning: a warning gets scrolled past.
    """
    if on_colab():
        return
    if os.environ.get(ALLOW_ENV, "").strip().lower() not in {"", "0", "false", "no"}:
        if not quiet:
            print(f"[guard] {ALLOW_ENV} is set: letting {job!r} run locally. "
                  f"That is a deliberate exception, not a default.", flush=True)
        return

    why = heavy_reason(n_cells=n_cells, m_train=m_train, n_scen=n_scen,
                       n_starts=n_starts)
    mem = _mem()
    floor_applies = n_cells is None or n_cells >= FLOOR_MIN_CELLS
    if (why is None and floor_applies and mem["free_gb"] is not None
            and mem["free_gb"] < MIN_FREE_GB):
        why = (f"only {mem['free_gb']:.2f} GB of RAM free (< {MIN_FREE_GB} GB); "
               f"close something first")

    if why is None:
        return

    print(f"""
=============================== BLOCKED ===============================
[guard] {job} is a heavy simulation and this is not a Colab runtime.
[guard] reason:  {why}
[guard] machine: {_mem_text(mem)}

Heavy simulations never run locally in this repo.  Compute is paid for on
Colab and this box cannot hold the working set.
{_HOWTO}
[guard] exit {EXIT_BLOCKED} (blocked by policy; nothing was computed)
=======================================================================""",
          file=sys.stderr, flush=True)
    raise SystemExit(EXIT_BLOCKED)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Report whether a job may run here.")
    ap.add_argument("--preset", default=None,
                    help="a full3D_colab_run PRESETS name")
    ap.add_argument("--cells", type=int, default=None)
    ap.add_argument("--m-train", type=int, default=None)
    ap.add_argument("--scenarios", type=int, default=None)
    ap.add_argument("--starts", type=int, default=None)
    args = ap.parse_args(argv)

    cells, m_train, starts = args.cells, args.m_train, args.starts
    if args.preset:
        cells, m_train, starts = preset_cost(args.preset)

    where = "Colab runtime" if on_colab() else "local machine"
    print(f"[guard] here: {where} ({_mem_text(_mem())})")
    if args.preset:
        print(f"[guard] job:  preset {args.preset!r} = {cells:,} cells, "
              f"m_train {m_train}, {starts} start(s)")

    why = heavy_reason(n_cells=cells, m_train=m_train, n_scen=args.scenarios,
                       n_starts=starts)
    if on_colab():
        print("[guard] verdict: ALLOWED (on a runtime)")
        return 0
    if why:
        print(f"[guard] verdict: BLOCKED -- {why}")
        return EXIT_BLOCKED
    print("[guard] verdict: allowed locally")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
