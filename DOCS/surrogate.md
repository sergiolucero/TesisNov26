# Stage O-5: the surrogate, the measured gate, and what the pass does not mean

**Status (2026-12-16):** the configured **gate O3 passes** on the default 2D
benchmark with the new **delta-baseline pointwise record surrogate**:

| gate item | requirement | measured | result |
|---|---:|---:|---|
| field relative L² (final field) | ≤ 0.05 | **0.0246** | pass |
| mean relative cost error | ≤ 0.02 | **0.0161** | pass |
| cleanup-time error | ≤ 0.05 | **0.0000** | pass (coarse) |
| compliance-probability error | ≤ 0.01 | **0.0000** | pass (coarse) |
| inference speedup | ≥ 100× | **131.7×** (0.69 ms vs 91.32 ms) | pass |
| head-margin error (not a gate item) | — | 0.021 m | — |

Module: `stoch/surrogate.py`.  Tests: `tests/test_surrogate.py`, 19 cases
(data path, cost-interface fidelity, FNO/pointwise/record operators, autodiff
gradient, active-learning helpers, trust-region loop).  The earlier spectral FNO
experiments are preserved in `out/opt/O5_flat_baseline/` (flat baseline),
`out/opt/O5_cond_a/` and `out/opt/O5_cond_c/` (rate-conditioned refinements);
the passing run is `out/opt/O5/` (`fno/model.pt`, `report.json`), trained for
150 epochs in 399 s on 620 training samples built in 70 s from 20 scenarios ×
31 rate vectors.  Test set: 6 different scenarios × 27 different rate vectors
= 162 held-out samples.

## What changed

The spectral FNO passes failed on both accuracy and speed on this cheap 2D
benchmark (best conditioned measurements: field 0.443-0.502, cost
0.068-0.089, speed ~25×).  The passing surrogate uses three changes:

1. **Delta learning around the exact no-pumping baseline.**  For each scenario
   the NumPy solver computes the q=0 concentration snapshots once; the network
   sees those 20 baseline snapshots as input and predicts residuals added back
   to them.  This is one extra transport solve per scenario (90.5 ms/scenario,
   same order as one FV evaluation), a calibration cost discussed below.
2. **Flow features.**  The cheap flow half of the model is given as input:
   hydraulic head, cell-centred pumping velocity, background velocity, and the
   Gaussian well-sink field (six channels, standardised to O(1)).  The network
   no longer has to learn the nonlocal map K → flow from 20 scenarios.
3. **Decision-aligned pointwise record architecture.**  The passing model
   (`RecordDeltaSurrogate`, width 12, one 1×1-conv hidden layer, ~1.6k
   parameters) is a per-pixel MLP over the flow features and baseline
   snapshots.  It predicts the final log-field residual with one output channel,
   and predicts 20-step concentration residuals directly at the well patches,
   compliance cells, and head observation cells instead of emitting 20
   full-grid snapshots.  The output projection that dominated inference time is
   gone.  Losses combine log-field MSE, final-field relative L², record and
   treatment-cost relative errors, creg-scaled compliance-trace error, mass
   balance, and head error.

`C_well` remains the ε-smoothed extraction-weighted concentration `W @ C`
(the residual head samples a 3×3 patch around each well; baseline records are
precomputed exactly from the well kernel), the residual-mass term still uses
`b · R · φ`, and `decision_records` applies the unchanged cost model.  The
interface test still re-runs the exact forward records through
`decision_records` and checks J, G and τ against the archive.

`surrogate_trust_region_optimize` (FV-accepted trust-region SAA) and the
active-learning helpers `append_surrogate_data`, `select_worst_scenarios` and
`active_learning_round` (FV-validate candidate, add worst scenarios, retrain)
are implemented and unit-tested.  The gate run above uses `--opt-iters 0`
(train + gate only); a fresh optimal policy from the record surrogate is not
reported, and when flow features are enabled the SAA objective currently
replaces only the rate channels/embedding, not the stored flow-feature maps
for a new q (an open consistency item for optimization on this surrogate).

## The measured gate: history and caveats

| quantity | requirement | flat | cond. A | cond. C | record delta |
|---|---:|---:|---:|---:|---:|
| field relative L² | ≤ 0.05 | 4.10 | 0.443 | 0.502 | **0.0246** |
| mean cost error | ≤ 0.02 | 0.198 | 0.0886 | 0.0681 | **0.0161** |
| cleanup-time error | ≤ 0.05 | 0.0012 | 0.0000 | 0.0000 | **0.0000** |
| compliance-prob error | ≤ 0.01 | 0.000 | 0.000 | 0.000 | **0.0000** |
| speedup | ≥ 100× | 15.7× | 24.8× | 26.9× | **131.7×** |
| head-margin error | — | 0.081 m | 0.132 m | 0.068 m | **0.021 m** |

**The field pass is on a metric dominated by q = 0.**  On the 162-sample test
set, the six no-pumping samples carry 99.9635% of the squared final-field
energy (`field_energy_q0_share = 0.999635`).  The surrogate tracks those
baselines (q=0-only relative L² = 0.0141), but on the 156 pumped samples the
relative field error is **1.052** (105%).  In other words, the configured
global-norm field gate passes because the baseline is exact and dominates the
norm, not because the surrogate predicts pumped plumes to 2.5%.  Per-sample
relative errors are correspondingly skewed.  This is the same weak-instrument
issue flagged before the rewrite; a near-constraint or rate-balanced field test
is still needed before calling the surrogate a general field model.

**Cost and cleanup are real, though the compliance rows are coarse.**  The
mean per-sample relative cost error is 1.61% (median 1.37%, max 8.15%;
q=0-only 0.96%, pumped-samples 1.63%).  Compliance probability agrees at
`p = 0.9630` on both sides (the same six of 162 samples violate), which at
resolution `1/162 = 0.6%` is a coarse check; cleanup time is zero-error at the
182.5-day recording resolution because the compliance point is vacuous for most
pumped samples.  A near-limit compliance test (the 2001 lattice) remains the
right next validation.

**The speedup excludes the one-time scenario calibration.**  The timed
`_predict` path is 0.69 ms/sample against 91.32 ms for the NumPy forward solve
(131.7×).  It excludes the exact q=0 solve used to build each scenario's
baseline: that calibration costs 90.5 ms/scenario (~0.54 s for the six test
scenarios).  The configured gate timing, like the FV timing, uses a prebuilt
scenario archive and so excludes per-scenario setup.  Amortised over an
optimization loop with N candidate evaluations per scenario, the total speedup
is `N·91.3 / (N·0.69 + 90.5)`: about 57× at N=100, 117× at N=1000.  If one
charged the calibration over only the 162 test samples, the ratio would be
~22.6×.  This is a real accounting caveat, not hidden in the report.

## What remains open

* Nonzero-rate field accuracy (currently 105%) and the weak global field norm.
* Near-constraint compliance/cleanup test set; the present pass/fail rows are
  coarse.
* Flow-feature recomputation inside `surrogate_saa_objective` for candidate q
  and a fresh record-surrogate policy with trust-region / active-learning
  validation.
* On a 3D forward model (seconds per solve) the calibration cost would be
  negligible and the same delta-record approach has a much larger speed margin
  than on this cheap 2D grid.
