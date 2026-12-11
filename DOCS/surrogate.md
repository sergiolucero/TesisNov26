# Stage O-5: the FNO surrogate, and what it is worth on this grid

**Status:** implemented, tested, measured, and now reported in the thesis
(`TEX/optimization.tex`, "What the measurement says"). **Gate O3 is not met**, and the two
reasons are structural rather than a shortage of epochs. This document records the
numbers and the diagnosis so the gate is not quietly forgotten.

Module: `stoch/surrogate.py` (data path, operator, autodiff SAA, gate report).
Tests: `tests/test_surrogate.py`, 12 cases. Artifacts: `out/opt/O5/fno/model.pt`,
`out/opt/O5/report.json`.

## What the surrogate is

A 2D Fourier neural operator that replaces the transport solve, not the cost
model. It predicts the concentration field at a fixed set of recording steps
(every fifth step, so 20 snapshots of the 100-step horizon) plus the steady-state
head field; `C_well`, `C_record` and `C_final` are then read off the predicted
fields at the well and compliance cells.

Two details are not decoration:

* `C_well` is the **ε-smoothed extraction-weighted** concentration
  `W @ C`, with `W` the normalised Gaussian well kernel the flow model already
  builds. Reading the value at the well *cell* instead was the first
  implementation and it inflated the treatment term by 71% -- the cell value is
  a peak, the extracted value is an average over the kernel. `tests/test_surrogate.py`
  now pins the cost model against the exact records, which is what caught it.
* The residual-mass term needs `b · R · φ`, not the bare sum of `C_final`. Without
  it the treated mass is off by the factor `b φ ≈ 3` and any residual-dominated
  scenario (q ≈ 0) is wrong by 60%.

Both were found by one test: re-run the cost model on the *exact* forward records
and check it reproduces the archive's own `J`, `G` and `τ`. That test is the whole
reason the interface below can be trusted while the operator is still poor.

## The measured gate

Train: 20 scenarios × 31 rate vectors = 620 forward solves (118 s of FV).
Test: 6 **different** scenarios × 27 **different** rate vectors = 162 samples, so
both generalisation axes are exercised at once, which is what the gate asks for.

| quantity (gate) | requirement | measured | pass |
|---|---|---|---|
| field relative L² (final field) | ≤ 0.05 | **4.10** | no |
| mean cost error | ≤ 0.02 | **0.198** | no |
| cleanup-time error | ≤ 0.05 | 0.0012 | yes (see below) |
| compliance-probability error | ≤ 0.01 | 0.000 | yes (see below) |
| surrogate speedup | ≥ 100× | **15.7×** | no |
| head margin error (not a gate item) | — | 0.081 m | — |

110 epochs, width 32, 4 spectral layers, modes 12×8, ~2 h on CPU. Validation loss
fell from 0.134 to 0.0447 and was still creeping down, so the network was not
converged; more epochs would improve these numbers without changing the
diagnosis.

**The two passing rows are weak evidence, not evidence of quality.** The
compliance-probability error is exactly zero because the surrogate and the FV
agree on every sample: both score `p = 0.9630`, i.e. the same six of 162 test
samples violate and the same 156 do not. That is a genuine agreement -- and it is
measured to a resolution of `1/162 = 0.6%`, so the `≤ 1%` gate can only fail by a
whole sample. With six positive cases, a surrogate that missed one violation
would still read `0.6%`. The cleanup-time error of `0.12%` is relative to
cleanup times of thousands of days, which is a fraction of the 182.5-day
recording interval, so it too is a coarse check rather than a sharp one.

The lesson is the resolution, not the vacuity: two of gate O3's four metrics are
estimated from a handful of constraint-active samples on this grid, and a
surrogate that agrees with the FV there has been tested on six draws of the tail
it is supposed to protect. Widening the test set near the constraint -- or moving
to the 2001 lattice, which is what `COMPLIANCE_2001` exists for -- is what would
make those two rows an actual measurement.

## Why the field error is 4.1 and not 0.4

The metric is the relative L² of the final field over the whole domain, and the
plume occupies a small fraction of it. A model whose background prediction is a
few hundredths of a mg/L too high scores badly on the norm even where the
decision-relevant concentrations are right -- which is consistent with the cost
error being 20% rather than 400%. The honest reading is that both numbers are
bad, and that `rel L²` over a mostly-empty field is a weak instrument. A
support-weighted or plume-masked metric would be more informative; the gate as
written is what is reported.

The deeper cause is the conditioning. The rate vector enters as **one linear
channel per well** (`q_i / q_max` at the well cell), so the operator has to infer
the entire response from a linear superposition it has only seen 31 examples of.
The response is not linear in `q` -- the extraction operator depends on `q` and
the transport is not separable -- so the network is being asked to learn a
nonlinear map through a linear encoding. Encoding `q` in a way that is not
additive (or conditioning the spectral weights on the rate vector, as a
hypernetwork would) is the obvious next step and is not implemented.

## The optimization demo, and why it is not a result

The module can optimize the SAA objective with autodiff through the network
(`surrogate_saa_objective`, with `q = q_max σ(z)` keeping the box). It runs, the
gradient reaches `q` (there is a test for exactly that), and it does not produce
a useful policy:

    surrogate optimum       sum q = 200 m3/d (the total cap), objective 7.29e7
    FV re-score of it       mean J 1.095e6, reliability 1.0000
    the m_train=64 policy   mean J 6.45e5, reliability 0.8975 (certified)

The surrogate pushed every well open because it *believes* the constraint is
violated everywhere: its objective is the squared-hinge penalty
`ρ max(CVaR_G, 0)²` with `ρ = 1e6`, and a 4× field error amplifies without bound
through a squared, million-weighted penalty. The policy it proposes is in fact
perfectly reliable -- and costs 70% more than the small-sample policy the
certificate rejects. So the surrogate fails *safely* here, which is luck rather
than a property of the method.

This is the useful negative result: a surrogate used inside a chance-constrained
recursive search needs **tail accuracy**, not average accuracy, and a squared
penalty at `ρ = 1e6` converts every error into a decision. Either the surrogate
has to be accurate where the tail lives, or the penalty has to be smoothed against
its error (the `--cvar-margin` idea from the 3D work, in the other direction).

## The speedup is 15.7×, and that is a statement about the FV

Best-of-three on an otherwise idle machine: **13.2 ms per sample** against
**206.6 ms** for the NumPy forward solve on the 80×40 grid, i.e. 15.7×.
The ratio is 9-17× across runs because a shared machine cannot time a 13 ms
call reliably, and because an earlier version of this benchmark rebuilt the flow
factorisation inside the timed loop, which understated the speedup by counting
the archive build against the FV. The gate asks for 100×, i.e. under 1.5 ms; predicting 21 field channels at
full resolution cannot get there on this grid.

The reason is the denominator, not the numerator. The 2D forward solve is
**cheap**: a 3200-cell implicit-Euler transport with 100 steps costs ~0.15 s, and
a 16-scenario compass evaluation costs 2.4 s. A surrogate cannot be worth 100×
against a model that is already fast. The place where this machinery pays is 3D,
where the same solve costs 5-20 s per scenario in float64 (`DOCS/GPU.md`), so the
same operator would clear 100× without getting any better. **The surrogate's
business case is a function of the forward model's cost, not of the surrogate's
accuracy.**
