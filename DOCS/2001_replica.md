# The m_train = 256 replica: is 0.9844 the recipe or the draw?

**Status:** ANSWERED — row 2 of the table below.  Certified 0.9873
[0.9815, 0.9913] on seeds 614400-616447, mean J 868 470, with train CVaR_G =
+0.1127 sitting ON the hinge.  The recipe reproduces; the hinge diagnostic does
not.  Details and the operational story are in the last two sections of
`DOCS/certification.txt`.

## The question

The 2001 certificate rests on one optimizer run: `paperGPU_2001` with
`m_train = 256`, three starts, on training scenarios `1000..1255`. It converged to
`q* = [0,0,0,0,0,31.95,14.98,41.16,19.03]`, `sum_q = 107.11 m3/d`, and certified
at `0.9844 [0.9780, 0.9889]` on fresh seeds `609216..611263`.

Everything the chapter now says about the 2001 problem is downstream of that one
draw. The obvious challenge: **the same recipe on a different archive might land
somewhere else**, and "raise `m_train` to 256" would then be a statement about one
lucky archive rather than about the method.

`--seed` cannot answer this. It moves the optimizer seed, so the training archive
is identical and the run is a search replica. `--seed-train`/`--seed-test` were
added for exactly this (commit e16e6a7): they move the *scenario draws*.

## Design

Same everything except the archive and the starts:

| | the certificate | this replica |
|---|---|---|
| preset | `paperGPU_2001` | same |
| grid | 64x32x16 | same |
| m_train / m_test | 256 / 128 | same |
| train scenario seeds | 1000..1255 | **9000..9255** |
| test scenario seeds | 500000..500127 | **700000..700127** |
| n_starts / max_evals | 3 / 400 (clamped 203) | 3 / 400 (clamped 217) |
| backend | torch float32, T4 | same |
| commit | 3863fd9 | e16e6a7 |

The archives are disjoint from every earlier draw (unit-tested in
`tests/test_cli_seed_flags.py`) and from every certification seed block.

## Decision rule, fixed before the result

Certify the resulting policy on fresh seeds `614400..616447` (n = 2048, T4,
~12 min). Then read the outcome against this table, which is written now so the
reading cannot drift afterwards:

| certified reliability | train CVaR_G at the optimum | reading |
|---|---|---|
| ≥ 0.94, interval excludes the gate | < 0.03 | the recipe reproduces; `m_train = 256` is the finding and 0.9844 was not luck |
| ≥ 0.94 | any | recipe works, but the hinge diagnostic is not sufficient (it fired at 64/128 by luck of placement) |
| < 0.94 with the interval excluding the gate | > 0.05 (on the hinge) | the hinge diagnostic *predicts* failure out of sample, which is the stronger claim |
| < 0.94 with the interval excluding the gate | < 0.03 | the diagnostic fails; 0.9844 came from the draw, and the thesis must say so |

The third row is the one worth hoping for, because it converts the training CVaR
from an observation into a predictive test. The fourth row is the one that would
cost the chapter its headline, and it has to be reported as found.

## What "large" costs here

217 evals/start x 3 starts at ~27.6 s/eval = ~5 h of T4, plus 73 s to build the
archives and a few minutes for the test evaluation and figures. The previous
m=256 run took 20 322 s (5.6 h) end to end and needed `--batch-chunk 4` to fit
256 scenarios x 18 compass candidates in 16 GB; without it both cards OOM.

Artifacts land in `out3d_colab/run_2001_m256_b/` (`policy.json`, `metrics.json`,
`run_config.json`, `colab3d_results.zip`).

## Result

| | the certificate | this replica |
|---|---|---|
| q* | [0,0,0,0,0,31.95,14.98,41.16,19.03] | [0,0,43.75,0,0,12.5,50,0,31.25] |
| total | 107.11 m3/d | **137.5 m3/d** |
| active wells | 4 | 4 |
| f* | 758 192 | 881 305 |
| train CVaR_G | +0.0258 | **+0.1127 (on the hinge)** |
| in-run test rel | 0.9766 | 0.9844 |
| CERTIFIED | 0.9844 [0.9780, 0.9889] | **0.9873 [0.9815, 0.9913]** |
| mean J (certified) | 757 597 | 868 470 |

Two findings, one of which reverses the previous note:

1. **The recipe reproduces.** `m_train = 256` on a completely disjoint archive
   certifies again, and slightly higher. The 0.9844 was not one lucky draw.
2. **The hinge diagnostic is refuted.** The pre-registered row 2 fired: train
   CVaR on the hinge, certificate in hand. "A hinged M=256 run will fail out of
   sample" is false. The two failures in the three-point sample-size table were
   on the hinge *and* under-watered (76.17 and 85.94 m3/d); the replica is on the
   hinge and spends 137.5 m3/d, and it clears the population constraint anyway.
   The confound is water, not the hinge.

A third finding is about search budget rather than statistics: one start and 140
evals (this run) lands 28% more water than three starts and 217 evals (the
certificate), for +14% cost. Under-convergence is paid in water, not in
reliability. That is worth knowing before quoting "107 m3/d is enough for this
plume" -- 107 is what a converged search finds; a short one costs about 137.
