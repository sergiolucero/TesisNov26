# Stage O-5: the FNO surrogate, and what it is worth on this grid

**Status (2026-12-15):** implemented, tested, measured, and still **failing gate
O3** and **gate O6**.  The first implementation (flat per-well rate channels)
was improved to a rate-conditioned FNO with decision-aligned losses.  That
improved field error ~9x, cost error ~2-3x, and turned the surrogate-optimised
policy from a cap-saturating failure into a plausible policy, but neither the
accuracy gates nor the speed gate are met.  This document records the numbers,
the two recipes, and the diagnosis so the gate is not quietly forgotten.

Module: `stoch/surrogate.py` (data path, conditioned operator, training,
autodiff SAA, gate report).  Tests: `tests/test_surrogate.py`, 14 cases.
Artifacts:

| run | path | what it is |
|---|---|---|
| flat baseline | `out/opt/O5/` | width 32, 4 layers, no rate conditioning (original O-5 measurement) |
| conditioned A | `out/opt/O5_cond_a/` | width 16, 2 layers, rank-4 rate-conditioned spectral weights, `lam_rel=0.5`, `lam_records=0.2`; includes SAA optimization + FV re-score |
| conditioned C | `out/opt/O5_cond_c/` | same conditioned shape, stronger decision losses `lam_rel=2.0`, `lam_records=0.5`, `lam_cost=0.5`, `--opt-iters 0` (train + gate only) |

## What the surrogate is

A 2D Fourier neural operator that replaces the transport solve, not the cost
model.  It predicts the concentration field at a fixed set of recording steps
(every fifth step, so 20 snapshots of the 100-step horizon) plus the steady-state
head field; `C_well`, `C_record` and `C_final` are then read off the predicted
fields through the same functionals the forward model uses.

Three details are not decoration:

* **Rate conditioning.**  The rate vector is supplied both as one delta channel
  per well (`q_i / q_max` at the well cell) and to a small rate-embedding MLP
  that feeds per-layer rank-4 complex additive bases on the spectral weights
  plus a FiLM modulation.  The hypernetwork/FiLM heads are initialised small
  random (`std=0.02`, zero bias), so the conditioning is active and its gradient
  is nonzero from step 0.  The call signature keeps `q` optional; when omitted,
  the rates are recovered from the impulse channels.  This replaced the flat
  model in which the entire nonlinear response had to pass through a linear
  encoding.
* **`C_well` is the ε-smoothed extraction-weighted concentration** `W @ C`,
  with `W` the normalised Gaussian well kernel the flow model already builds.
  Reading the value at the well *cell* instead inflated the treatment term by
  71% -- the cell value is a peak, the extracted value is an average over the
  kernel.
* **The residual-mass term needs `b · R · φ`**, not the bare sum of `C_final`.
  Without it the treated mass is off by the factor `b φ ≈ 3` and any
  residual-dominated scenario (`q ≈ 0`) is wrong by 60%.

`tests/test_surrogate.py` pins the interface by re-running the cost model on the
*exact* forward records and checking it reproduces the archive's own `J`, `G`
and `τ`; the residual is only the recording-stride discretisation error.  The
same suite checks the conditioned operator depends on `q`, its gradient reaches
`q`, pooling preserves input resolution, and the torch CVaR matches
`stoch.objective.cvar`.  The conditioned model also predicts an extra head-margin
diagnostic `H_sur = min(head_pred - h_min)` (not a gate item).

## The measured gate

Train: 20 scenarios × 31 rate vectors = 620 forward solves (110-118 s of FV).
Test: 6 **different** scenarios × 27 **different** rate vectors = 162 samples, so
both generalisation axes are exercised at once, which is what the gate asks for.
All three runs use modes 12×8 and stride 5.  The flat baseline used width 32 and
4 layers; the two conditioned runs use width 16 and 2 layers (129k parameters)
and were trained for 120 epochs (1274 s) and 100 epochs (2182 s, under CPU load)
respectively.

| quantity (gate) | requirement | flat baseline | conditioned A | conditioned C | pass |
|---|---|---|---|---|---|
| field relative L² (final field) | ≤ 0.05 | 4.10 | 0.443 | 0.502 | **no** |
| mean cost error | ≤ 0.02 | 0.198 | 0.0886 | 0.0681 | **no** |
| cleanup-time error | ≤ 0.05 | 0.0012 | 0.0000 | 0.0000 | yes (coarse) |
| compliance-probability error | ≤ 0.01 | 0.000 | 0.000 | 0.000 | yes (coarse) |
| surrogate speedup | ≥ 100× | 15.7× (10-16× across runs) | 24.8× | 26.9× | **no** |
| head margin error (not a gate item) | — | 0.081 m | 0.132 m | 0.068 m | — |

The flat baseline's success metric was its field error 4.10 and cost error 0.198;
rate conditioning plus decision-aligned losses reduce those to 0.443-0.502 and
0.068-0.089.  Conditioned C buys the lowest cost error and the best head margin
at the expense of a slightly worse field norm (`lam_rel=2` trades global field
error for the decision records).  Both conditioned runs still miss O3 by an
order of magnitude on field and ~3.4-4.4× on cost, and miss O6 by ~4×.

**The two passing rows are weak evidence, not evidence of quality.**  The
compliance-probability error is zero because the surrogate and the FV agree on
every sample: both score `p = 0.9630`, i.e. the same six of 162 test samples
violate and the same 156 do not.  That is a genuine agreement -- and it is
measured to a resolution of `1/162 = 0.6%`, so the `≤ 1%` gate can only fail by a
whole sample.  With six positive cases, a surrogate that missed one violation
would still read `0.6%`.  The cleanup-time error of `0.00%` is relative to
cleanup times of thousands of days, i.e. below the 182.5-day recording
interval.  Widening the test set near the constraint -- or moving to the 2001
lattice, which is what `COMPLIANCE_2001` exists for -- is what would make those
two rows an actual measurement.

## Where the remaining error lives

Diagnostics on the 162-sample test set of the conditioned model:

* **Field error is concentrated on the plume.**  Cells with true `C >= 10`
  contribute 70.5% of the squared field error and `1 <= C < 10` another 27.8%;
  background cells (`< 1e-3`, ~90% of the field) contribute ~0.  Mean predicted
  concentration in the top bin is 18.5 against a true 20.5.  The earlier
  background-bias explanation describes the flat baseline, not the conditioned
  model.
* **Per-sample relative error is skewed.**  It ranges from 0.33 to 6.8e5
  (median 5.75) because flushed-plume samples have near-zero true energy
  (1e-14..1e-12), so a global field norm is a weak instrument and one cannot
  expect the global relative-L2 row to track decision accuracy.
* **Cost error is scatter, not aggregate bias.**  Mean predicted J is 0.9975×
  true (aggregate bias 0.25%) while mean per-sample `|dJ|/J` is 8.9%.  Component
  means: pumping 690929, treatment 348325 (0.991× the true records), residual
  11164 (1.041×), time 136.  Compliance `G` has mean -0.274 vs -0.238, MAE
  0.346, max error 12.25, correlation 0.895.  The cost metric is therefore
  sensitive to per-scenario treatment/residual scatter in the tail, not to a
  constant offset that could be calibrated away.
* The rate-conditioned operator is still a smooth mean-field approximation of a
  tail-dominated decision: the chance-constraint penalty needs accuracy in the
  worst 5% of scenarios, while the training loss is an average over all of them.

## The optimization demo: from safe-by-luck to decision-useful

The module optimizes the SAA objective with autodiff through the network
(`surrogate_saa_objective`, `q = q_max σ(z)` keeping the box, a total-capacity
penalty, mini-batches, and 3 starts).  It runs, the gradient reaches `q` (there
is a test for exactly that), and the result changed completely with
conditioning:

    flat baseline            sum q = 200 m3/d (total cap), objective 7.29e7
      FV re-score            mean J 1.095e6, reliability 1.0000

    conditioned A            sum q = 56.42 m3/d, objective 494572
      FV re-score            mean J 570924, reliability 1.0000, 2.45 s

The flat surrogate pushed every well open because it believed the constraint was
violated everywhere: its objective applied the squared hinge `ρ max(CVaR_G, 0)²`
with `ρ = 1e6` to a 4× field error.  The policy was perfectly reliable but cost
92% more than the conditioned policy on the same 20-scenario training archive;
it failed safely by luck.  The conditioned surrogate concentrates on one well (well 6 at
48.07 m3/d, with well 3 at 4.69) and its proposed policy is reliable on the FV
re-score, with a 13.4% gap between the surrogate objective (494572) and the FV
cost (570924).  That is no longer a catastrophic decision error, but it is still
a surrogate that would need FV validation before any certificate; the gate
numbers say it is not yet an optimization model.

For scale, the certified 3D `M_train=64` policy costs `6.45e5`; that is a
different 3D problem and is not a like-for-like comparison.  On the same 20-scenario
training archive the relevant comparison is conditioned-vs-flat re-score
(570924 vs 1.095e6).

## The speedup is ~25×, and that is a statement about the FV

The conditioned model calls at **4.5-8.8 ms per sample** across runs (shared
machine timing is noisy; the ratio is stable because the FV timing moves with
it) against **111-237 ms** for the NumPy forward solve on the 80×40 grid, i.e.
**25-27×**.  The original best-of-three measurement was 13.2 ms against 206.6 ms
= 15.7×; the earlier implementation rebuilt the flow factorisation inside the
timed loop, which understated the speedup.  The gate asks for 100×: even a
4.5 ms call requires a forward model of at least 0.45 s per scenario (8.8 ms
requires 0.88 s), while the 2D solve is ~0.11-0.24 s here.  Predicting 21 field
channels at full resolution cannot get to 100× on this grid.

The reason is the denominator, not the numerator.  The 2D forward solve is
**cheap**: a 3200-cell implicit-Euler transport with 100 steps costs ~0.15 s, and
a 16-scenario compass evaluation costs 2.4 s.  A surrogate cannot be worth 100×
against a model that is already fast.  The place where this machinery pays is 3D,
where the same solve costs 5-20 s per scenario in float64 (`DOCS/GPU.md`), so the
same operator would clear 100× without getting any better.  **The surrogate's
business case is a function of the forward model's cost, not of the surrogate's
accuracy.**

## What remains open

* Gate O3 accuracy (field and cost) and gate O6 speed are still open commitments;
  no surrogate-only policy should be reported as a result.
* The active-learning loop (FV-validate candidate, add worst scenarios and the
  candidate neighbourhood, retrain) is not implemented in `stoch/surrogate.py`.
* The compliance test set is coarse (six positive draws of 162); a near-limit
  test set, ideally the 2001 lattice, is needed before the compliance metrics
  mean anything.
* A trust-region or FV-in-the-loop safeguard is required before any surrogate
  policy can be certified; the current gate evidence is a negative result, not
  a license to optimize on the surrogate.
