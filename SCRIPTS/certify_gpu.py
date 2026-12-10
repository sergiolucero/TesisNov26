#!/usr/bin/env python3
"""certify_gpu.py -- large-ensemble reliability certification, on a Colab GPU.

Why this exists
---------------
Every gate-passing run was scored on ``m_test = 128`` scenarios.  At that size a
Wilson interval around 0.96 is about ``[0.91, 0.98]``, which straddles the 0.94
gate: the runs show a policy is *not shown* unreliable, not that it is
certified.  This script re-scores the policies on ten times more held-out
scenarios (fresh seeds, disjoint from training 1000... and test 500000...), so
the interval can resolve the question either way.

How it runs
-----------
``colab run`` ships exactly one Python file to the VM, so this script is
self-contained: it clones the thesis repo at a pinned commit, imports the real
3D physics from ``full3D_colab_run.py`` (no duplicated solver), and evaluates
the policies whose specs are baked in below -- grid, aquifer, KL basis, wells
and ``q``, all copied verbatim from each run's own ``run_config.json`` /
``policy.json`` / ``metrics.json``.

Scenarios are independent solves, so the scenario axis is sharded across
*processes* (``--workers``) and each card takes a disjoint seed range, which
gives a cross-dtype replication of the same experiment.

Usage (on the VM, or locally with --card local for a smoke test)::

    python certify_gpu.py --card t4   --seed0 600000 --scenarios 1024 --dtype float32
    python certify_gpu.py --card a100 --seed0 601024 --scenarios 1024 --dtype float64
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/sergiolucero/TesisNov26"
COMMIT = "2ed01ad"
WORK = Path("/content") if Path("/content").is_dir() else Path(".")

SPEC = {
 "big_capacity": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    200.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "flow_chunk": 8,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 0.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 400.0,
  "lz": 20.0,
  "n_kl": 15292,
  "n_kl_cap": 16384,
  "nsteps": 100,
  "nx": 64,
  "ny": 128,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    200.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   20.038574233916368,
   8.487388172145046,
   1.289011595773151,
   0.5199531746442431,
   25.58517472060312,
   28.714945901401244,
   41.5556914371242,
   44.94231786571117,
   28.86694289868143
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   200.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    132.04639050387595,
    195.86664244186048,
    13.0,
    7.0
   ],
   [
    96.08774703151177,
    195.86664244186048,
    13.0,
    7.0
   ],
   [
    114.06706876769385,
    164.7255437091656,
    13.0,
    7.0
   ],
   [
    150.02571224005806,
    164.7255437091656,
    13.0,
    7.0
   ],
   [
    114.06706876769385,
    227.00774117455535,
    13.0,
    7.0
   ],
   [
    150.02571224005806,
    227.00774117455535,
    13.0,
    7.0
   ],
   [
    168.00503397624016,
    195.86664244186048,
    13.0,
    7.0
   ],
   [
    132.04639050387595,
    133.58444497647076,
    13.0,
    7.0
   ],
   [
    132.04639050387595,
    258.1488399072502,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_capacity_200": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222,
   22.22222222222222
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_m128_t4": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "note": "m_train = 128 arm (2026-12-08): two active wells, sum 85.9375 m3/d, in-run test reliability 0.906 at M=128 -- worse than the m=64 twin, which is why this rung is certified rather than assumed.",
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   48.4375,
   0.0,
   0.0,
   0.0,
   0.0,
   37.5,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_m256_t4": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   31.94644520472026,
   14.982252151851295,
   41.15737963443995,
   19.0268747012898
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_uniform_1125": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   12.5,
   12.5,
   12.5,
   12.5,
   12.5,
   12.5,
   12.5,
   12.5,
   12.5
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_uniform_135": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   15.0,
   15.0,
   15.0,
   15.0,
   15.0,
   15.0,
   15.0,
   15.0,
   15.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_uniform_180": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   20.0,
   20.0,
   20.0,
   20.0,
   20.0,
   20.0,
   20.0,
   20.0,
   20.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "c2001_uniform_90": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   10.0,
   10.0,
   10.0,
   10.0,
   10.0,
   10.0,
   10.0,
   10.0,
   10.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "compass_six_M128": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    50.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 1419,
  "nsteps": 100,
  "nx": 32,
  "ny": 16,
  "nz": 8,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   10.3515625,
   12.548828125,
   12.353515625,
   12.548828125,
   0.048828125,
   0.0,
   0.0,
   0.09765625,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    125.0993816254417,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    87.43883107794588,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    162.7599321729375,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    125.0993816254417,
    3.125,
    13.0,
    7.0
   ],
   [
    68.60855580419798,
    21.879264455890713,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paperGPU_2001_a100": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   13.28125,
   0.0,
   0.0,
   0.390625,
   0.0,
   50.0,
   12.5
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paperGPU_2001_t4": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    45.0,
    10.0,
    10.0
   ],
   [
    45.0,
    50.0,
    10.0
   ],
   [
    45.0,
    90.0,
    10.0
   ],
   [
    63.33333333333333,
    10.0,
    10.0
   ],
   [
    63.33333333333333,
    50.0,
    10.0
   ],
   [
    63.33333333333333,
    90.0,
    10.0
   ],
   [
    81.66666666666666,
    10.0,
    10.0
   ],
   [
    81.66666666666666,
    50.0,
    10.0
   ],
   [
    81.66666666666666,
    90.0,
    10.0
   ],
   [
    100.0,
    10.0,
    10.0
   ],
   [
    100.0,
    50.0,
    10.0
   ],
   [
    100.0,
    90.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "history_years": 5.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "n_kl_cap": 4096,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   15.234375,
   0.0,
   0.0,
   0.0,
   0.0,
   50.0,
   10.9375
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    92.09016393442623,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    64.44441442886726,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    78.26728918164675,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    119.7359134399852,
    51.782786885245905,
    13.0,
    7.0
   ],
   [
    105.91303868720571,
    75.72470826372106,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    27.840865506770758,
    13.0,
    7.0
   ],
   [
    133.55878819276467,
    75.72470826372106,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paperGPU_2well": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    50.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 3936,
  "nsteps": 100,
  "nx": 64,
  "ny": 32,
  "nz": 16,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   0.5859375,
   0.0,
   0.0,
   0.0,
   0.0,
   34.5703125,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    131.1175847457627,
    53.815117148554336,
    13.0,
    7.0
   ],
   [
    95.66777427385875,
    53.815117148554336,
    13.0,
    7.0
   ],
   [
    166.56739521766667,
    53.815117148554336,
    13.0,
    7.0
   ],
   [
    113.39267950981073,
    23.114680720541884,
    13.0,
    7.0
   ],
   [
    113.39267950981073,
    84.51555357656679,
    13.0,
    7.0
   ],
   [
    148.8424899817147,
    23.114680720541884,
    13.0,
    7.0
   ],
   [
    148.8424899817147,
    84.51555357656679,
    13.0,
    7.0
   ],
   [
    131.1175847457627,
    1.5625,
    13.0,
    7.0
   ],
   [
    131.1175847457627,
    98.4375,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paper_1well_m256": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    50.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 1419,
  "nsteps": 100,
  "nx": 32,
  "ny": 16,
  "nz": 8,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   26.0498046875,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    125.0993816254417,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    87.43883107794588,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    162.7599321729375,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    125.0993816254417,
    3.125,
    13.0,
    7.0
   ],
   [
    68.60855580419798,
    21.879264455890713,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paper_1well_m64": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    50.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 1419,
  "nsteps": 100,
  "nx": 32,
  "ny": 16,
  "nz": 8,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   24.957275390625,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    125.0993816254417,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    87.43883107794588,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    162.7599321729375,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    125.0993816254417,
    3.125,
    13.0,
    7.0
   ],
   [
    68.60855580419798,
    21.879264455890713,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 },
 "paper_4well": {
  "R": 1.0,
  "alpha": 0.05,
  "alpha_h": 0.01,
  "alpha_l": 5.0,
  "alpha_th": 0.5,
  "alpha_tv": 0.05,
  "c_e": 1.0,
  "c_fail": 10.0,
  "c_m": 1.0,
  "c_tau": 1.0,
  "c_w": 1.0,
  "compliance_xyz": [
   [
    185.0,
    50.0,
    10.0
   ]
  ],
  "creg": 1.0,
  "decay": 0.0,
  "dt": 36.5,
  "ell_x": 20.0,
  "ell_y": 20.0,
  "ell_z": 6.0,
  "eps_time": 0.05,
  "eps_well": 1.5,
  "grad": 0.001,
  "h_min": -10.0,
  "k0": 10.0,
  "kv_ratio": 0.1,
  "lx": 200.0,
  "ly": 100.0,
  "lz": 20.0,
  "n_kl": 1419,
  "nsteps": 100,
  "nx": 32,
  "ny": 16,
  "nz": 8,
  "obs_xyz": [
   [
    100.0,
    50.0,
    10.0
   ]
  ],
  "phi": 0.3,
  "q": [
   12.5,
   12.5,
   12.5,
   12.5,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0
  ],
  "sigma": 0.5,
  "source_c": 100.0,
  "source_days": 365.0,
  "source_q": 10.0,
  "source_xyz": [
   30.0,
   50.0,
   10.0
  ],
  "target_variance": 0.95,
  "wells": [
   [
    125.0993816254417,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    87.10925144516935,
    13.0,
    7.0
   ],
   [
    106.2691063516938,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    143.9296568991896,
    21.879264455890713,
    13.0,
    7.0
   ],
   [
    87.43883107794588,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    162.7599321729375,
    54.494257950530034,
    13.0,
    7.0
   ],
   [
    125.0993816254417,
    3.125,
    13.0,
    7.0
   ],
   [
    68.60855580419798,
    21.879264455890713,
    13.0,
    7.0
   ]
  ],
  "window_start": 0.8
 }
}


# --------------------------------------------------------------------- setup
def _repo() -> Path:
    """Clone the pinned commit (depth 1) and return the checkout root."""
    here = Path("full3D_colab_run.py")
    if here.exists():          # running inside a checkout already (local smoke)
        return Path(".").resolve()
    dst = WORK / "repo"
    if (dst / "full3D_colab_run.py").exists():
        return dst
    if not dst.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", REPO, str(dst)],
                       check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(dst), "fetch", "--depth", "1", "origin", COMMIT],
                   check=False, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "--detach", COMMIT],
                   check=False, capture_output=True, text=True)
    return dst


def _stats(k: int, n: int) -> dict:
    from scipy.stats import beta as _beta
    p = k / n
    z = 1.959963984540054
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"reliability": p, "hits": k, "n_scen": n,
            "wilson95": [c - h, c + h],
            "jeffreys95": [float(_beta.ppf(0.025, k + 0.5, n - k + 0.5)),
                           float(_beta.ppf(0.975, k + 0.5, n - k + 0.5))],
            "wilson_excludes_094": bool(c - h >= 0.94),
            "point_clears_094": bool(p >= 0.94)}


# ------------------------------------------------------------------ workers
def run_shard(job: str, seed0: int, n: int, dtype: str, chunk: int,
              out_dir: Path, threads: int, device: str) -> dict:
    """One worker process: evaluate one policy on its own scenario range."""
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    root = _repo()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import full3D_colab_run as f3

    s = SPEC[job]
    grid = f3.Grid3D(s["nx"], s["ny"], s["nz"], s["lx"], s["ly"], s["lz"])
    aquifer = f3.Aquifer3D(K=np.full((s["nz"], s["ny"], s["nx"]), s["k0"]),
                           kv_ratio=s["kv_ratio"], phi=s["phi"], R=s["R"],
                           alpha_l=s["alpha_l"], alpha_th=s["alpha_th"],
                           alpha_tv=s["alpha_tv"], decay=s["decay"])
    kl = f3.KL3D(grid, s["sigma"], s["ell_x"], s["ell_y"], s["ell_z"],
                 n_kl=s["n_kl"], k0=s["k0"], kv_ratio=s["kv_ratio"],
                 target_variance=s["target_variance"],
                 n_kl_cap=int(s.get("n_kl_cap", 16384)))
    fwd = f3.ForwardConfig3D(
        dt=s["dt"], nsteps=s["nsteps"], grad=s["grad"],
        source_xyz=tuple(s["source_xyz"]), source_q=s["source_q"],
        source_c=s["source_c"], source_days=s["source_days"],
        history_years=s.get("history_years", 0.0),
        compliance_xyz=[tuple(p) for p in s["compliance_xyz"]],
        obs_xyz=[tuple(p) for p in s["obs_xyz"]], eps_well=s["eps_well"])
    cost = f3.CostConfig3D(c_e=s["c_e"], c_w=s["c_w"], c_m=s["c_m"],
                           c_tau=s["c_tau"], c_fail=s["c_fail"], creg=s["creg"],
                           window_start=s["window_start"], h_min=s["h_min"],
                           eps_time=s["eps_time"], alpha=s["alpha"],
                           alpha_h=s["alpha_h"])
    wells = np.asarray(s["wells"], dtype=float)
    q = np.asarray(s["q"], dtype=float)
    flow_chunk = int(s.get("flow_chunk", 8))

    seeds = np.arange(seed0, seed0 + n, dtype=int)
    G = np.empty(n)
    J = np.empty(n)
    TAU = np.empty(n)
    MBE = np.empty(n)
    t0 = time.time()
    for lo in range(0, n, chunk):
        sub = list(seeds[lo:lo + chunk])
        scen = f3.sample_scenarios(grid, kl, sub)
        arc = f3.TorchArchive3D(grid, aquifer, wells, scen, fwd, device=device,
                                dtype=dtype, label=job,
                                flow_chunk=min(flow_chunk, len(sub)))
        ev = arc.evaluate(q, cost)
        sl = slice(lo, lo + len(sub))
        G[sl] = np.asarray(ev.G, dtype=float).ravel()
        J[sl] = np.asarray(ev.J, dtype=float).ravel()
        TAU[sl] = np.asarray(ev.tau, dtype=float).ravel()
        MBE[sl] = np.asarray([d["mass_balance_error"] for d in ev.details])
        del arc, ev
        if device == "cuda":
            torch.cuda.empty_cache()
        done = min(lo + len(sub), n)
        rel = float(np.mean(G[:done] <= 0.0))
        rate = (time.time() - t0) / done
        print("    " + job + " seed " + str(seed0) + " " + str(done) + "/" + str(n) +
              "  rel so far " + format(rel, ".3f") +
              "  " + format(rate, ".3f") + " s/scen  ETA " +
              format(rate * (n - done), ".0f") + "s", flush=True)
    wall = time.time() - t0
    k = int(np.sum(G <= 0.0))
    res = {"job": job, "seed0": int(seed0), "n": n, "dtype": dtype,
           "grid": [s["nx"], s["ny"], s["nz"]], "n_kl": int(kl.n_kl),
           "sum_q": float(np.sum(q)),
           "active_wells": int(np.sum(q > 0.0)),
           "mean_J": float(J.mean()),
           "mean_tau": float(np.mean(TAU)),
           "max_mass_balance_error": float(np.max(np.abs(MBE))),
           "wall_s": wall, "s_per_scen": wall / n,
           **_stats(k, n), "G": [float(x) for x in G]}
    part = out_dir / ("part_" + job + "_s" + str(seed0) + "_n" + str(n) + ".json")
    part.write_text(json.dumps(res), encoding="utf-8")
    return res


def _job_cells(jobs_arg: str | None) -> int | None:
    """Largest grid in the requested job set (None if it cannot be resolved)."""
    try:
        names = [j.strip() for j in (jobs_arg or "").split(",") if j.strip()]
        if not names:
            return None
        return max(SPEC[n]["nx"] * SPEC[n]["ny"] * SPEC[n]["nz"]
                   for n in names if n in SPEC)
    except Exception:
        return None


def _refuse_heavy_local(job: str, *, n_scen=None, n_cells=None) -> None:
    """Inline copy of ``local_guard.guard``: ``colab run`` ships one file.

    Rule 0 of AGENTS.md -- heavy simulations never run on the laptop.  This
    copy exists because this script is shipped to a runtime as a single file
    and cannot import the repo module; it stands aside on Colab via the same
    environment markers.
    """
    if any(os.environ.get(k) for k in
           ("COLAB_GPU", "COLAB_RELEASE_TAG", "COLAB_BACKEND_URL",
            "COLAB_KERNEL_MANAGER")):
        return
    if os.environ.get("TESIS_ALLOW_LOCAL_HEAVY", "").strip().lower() not in \
            {"", "0", "false", "no"}:
        return
    why = None
    if n_cells is not None and n_cells > 8_192:
        why = f"{n_cells:,} cells > 8,192"
    elif n_scen is not None and n_scen > 256:
        why = f"{n_scen:,} scenarios > 256"
    try:
        import psutil  # type: ignore
        free = psutil.virtual_memory().available / 2**30
        total = psutil.virtual_memory().total / 2**30
        mem_txt = f"{total:.1f} GB total, {free:.2f} GB free"
        if why is None and free < 1.0:
            why = f"only {free:.2f} GB of RAM free"
    except Exception:
        mem_txt = "RAM unknown"
    if why is None:
        return
    print(f"\n[guard] BLOCKED: {job} -- {why}\n"
          "[guard] machine: " + mem_txt + "\n"
          "[guard] Heavy simulations never run locally (AGENTS.md, rule 0).\n"
          "[guard] Use a runtime: python SCRIPTS/run_detached_colab.py --gpu t4 ...\n"
          "[guard] Override for one watched, measured launch: "
          "TESIS_ALLOW_LOCAL_HEAVY=1\n", file=sys.stderr, flush=True)
    raise SystemExit(3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="t4", choices=["t4", "a100", "local"])
    ap.add_argument("--seed0", type=int, default=600000)
    ap.add_argument("--scenarios", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2,
                    help="scenario shards in parallel (each gets --threads threads)")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--jobs", default=None,
                    help="comma list; default is the card's job set")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dtype = args.dtype or ("float64" if args.card == "a100" else "float32")
    _refuse_heavy_local("certify_gpu --card " + args.card,
                       n_scen=args.scenarios, n_cells=_job_cells(args.jobs))
    default_jobs = {
        "t4": "paperGPU_2well,paper_4well,paper_1well_m256,paper_1well_m64,"
              "big_capacity,paperGPU_2001_t4,paperGPU_2001_a100,compass_six_M128,"
              "c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,"
              "c2001_uniform_180,c2001_capacity_200,c2001_m128_t4,c2001_m256_t4",
        "a100": "paper_4well,paper_1well_m256,paper_1well_m64,paperGPU_2well,"
                "big_capacity,paperGPU_2001_t4,paperGPU_2001_a100,"
                "c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,"
                "c2001_uniform_180,c2001_capacity_200,c2001_m256_t4",
        "local": "paper_4well",
    }[args.card]
    jobs = [j.strip() for j in (args.jobs or default_jobs).split(",") if j.strip()]
    out_dir = Path(args.out or (WORK / "out3d_colab" / ("certify_" + args.card)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config_certify.json").write_text(json.dumps(
        {"card": args.card, "dtype": dtype, "seed0": args.seed0,
         "scenarios": args.scenarios, "workers": args.workers,
         "chunk": args.chunk, "jobs": jobs, "commit": COMMIT}, indent=1),
        encoding="utf-8")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else device
    print("[certify] card=" + args.card + " dtype=" + dtype +
          " torch=" + torch.__version__ + " device=" + gpu, flush=True)

    summary = {}
    t_all = time.time()
    for job in jobs:
        per = max(1, args.scenarios // args.workers)
        n_total = per * args.workers
        print("[" + job + "] " + str(n_total) + " scenarios in " +
              str(args.workers) + " shards of " + str(per) +
              " from seed " + str(args.seed0), flush=True)
        # Shards run one after another: a Colab kernel has no importable
        # __main__, so a spawn-based pool dies with BrokenProcessPool.  The
        # parallelism in this experiment is across the two cards (T4 + A100)
        # and inside each solve, where flow_chunk batches whole scenarios.
        parts = []
        for i in range(args.workers):
            parts.append(run_shard(job, args.seed0 + i * per, per, dtype,
                                   args.chunk, out_dir, args.threads, device))
        G = [g for p in parts for g in p["G"]]
        n = len(G)
        k = sum(1 for g in G if g <= 0.0)
        merged = {"job": job, "dtype": dtype, "n_scen": n,
                  "seed0": args.seed0,
                  "s_per_scen": sum(p["n"] * p["s_per_scen"] for p in parts) / n,
                  "mean_J": sum(p["mean_J"] * p["n"] for p in parts) / n,
                  "mean_tau": sum(p["mean_tau"] * p["n"] for p in parts) / n,
                  "max_mass_balance_error": max(p["max_mass_balance_error"] for p in parts),
                  "sum_q": parts[0]["sum_q"],
                  "active_wells": parts[0]["active_wells"],
                  "grid": parts[0]["grid"], "n_kl": parts[0]["n_kl"]}
        merged.update(_stats(k, n))
        summary[job] = merged
        print("[" + job + "] rel " + format(merged["reliability"], ".4f") +
              " (" + str(k) + "/" + str(n) + ") Wilson [" +
              format(merged["wilson95"][0], ".4f") + ", " +
              format(merged["wilson95"][1], ".4f") + "] " +
              ("EXCLUDES" if merged["wilson_excludes_094"] else "straddles") +
              " 0.94  " + format(merged["s_per_scen"], ".3f") + " s/scen  " +
              format(merged["mean_J"], ".0f") + " J", flush=True)
        (out_dir / "results.json").write_text(json.dumps(
            {"card": args.card, "dtype": dtype, "seed0": args.seed0,
             "wall_s": time.time() - t_all, "results": summary}, indent=1),
            encoding="utf-8")

    print("\n[certify] done in " + format(time.time() - t_all, ".0f") +
          "s; results -> " + str(out_dir / "results.json"), flush=True)
    import zipfile
    with zipfile.ZipFile(out_dir / "certify_results.zip", "w",
                         compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.glob("*.json")):
            zf.write(p, p.name)
    print("zipped -> " + str(out_dir / "certify_results.zip"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
