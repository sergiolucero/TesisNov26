THE 2001 PROBLEM: IS THE FAILURE THE SAMPLE OR THE PROBLEM?
============================================================
(2026-12-07)  full3D_colab_run.py (--cvar-margin), tests/test_cvar_margin.py,
SCRIPTS/run_detached_colab.py, DOCS/2001_capacity.md, DOCS/certification.txt

THE OPEN QUESTION
-----------------
`DOCS/certification.txt` certifies the 2001 twin at 0.8975 [0.8836, 0.9099]
over 2048 held-out scenarios, and `DOCS/2001_capacity.md` shows that no uniform
design certifies anywhere in the 90-200 m3/d envelope either.  So the 2001
problem is, on present evidence, not certifiably remediable at its design
capacity.  Two very different stories produce that outcome and they call for
opposite conclusions in the thesis:

  (A) SAMPLING.  The optimizer exploited its 64-scenario training sample.  Its
      train reliability was 0.969 and its held-out reliability 0.898 -- a 7.1
      point gap -- with train CVaR_G = +0.070 mg/L against held-out +1.41.  It
      stopped exactly on the sample constraint because the penalty is
      max(CVaR_G, 0)^2, which is zero at the boundary.  If this is the story, a
      better estimator certifies, and the 2001 problem is fine.

  (B) THE PROBLEM.  Five years of unpumped leakage put the plume where 200
      m3/d over nine wells can barely hold 94 %, whatever the sample.  If this
      is the story, the 2001 problem needs a larger capacity or a denser
      compliance lattice, and no amount of statistics will rescue it.

The capacity ladder cannot separate them: it only measures *uniform* designs,
which are a bad family anyway (uniform 90 m3/d scores 0.7197 while the
optimizer's 76.17 m3/d concentrated policy scores 0.8975).  This document is
the experiment that separates them.

ARM A -- MORE SCENARIOS (the sample-size control)
-------------------------------------------------
Nothing changes but `m_train`, 64 -> 256, four times the archive:

    preset paperGPU_2001  (64x32x16, n_kl 3936, 5 y history, 4x3 lattice)
    --m-train 256 --m-test 128 --n-starts 3 --max-evals 400 --budget 175

The search stops on the same boundary, but the boundary is now estimated from
256 scenarios instead of 64, so the *generalisation gap* should shrink roughly
with 1/sqrt(M): from 7.1 points toward ~3.5.  Starting from 0.898 that predicts
0.93-0.96 -- genuinely undecided, which is why it is worth 3 GPU-hours.  The
harness clamps max_evals against the measured per-evaluation cost, so a
175-minute budget degrades to fewer evaluations rather than overrunning; that
clamp is what makes the run safe to leave alone.

Launch (detached, so a dropped websocket cannot kill a 3-hour job):

    python SCRIPTS/run_detached_colab.py --gpu A100 --dtype float64 \
        --budget 175 --config out3d_colab/colab_a100.json --auth oauth2 \
        --commit <sha> --preset paperGPU_2001 --m-train 256 --n-starts 3 \
        --max-evals 400 --out out3d_colab/run_2001_m256 --max-wait 18000

ARM B -- A SAMPLE MARGIN (the estimator fix)
--------------------------------------------
Arm A reduces the variance of the CVaR estimate; it does not change the fact
that the optimum of an SAA problem sits *on* the estimated constraint, which is
where the estimate is optimistic by construction.  Arm B attacks that directly:
the penalty acts on `(CVaR_G + g_margin)` instead of `max(CVaR_G, 0)`, so the
sample is asked to clear the limit with room to spare.

    python SCRIPTS/run_detached_colab.py ... --cvar-margin 1.0

Why 1.0 mg/L: at the failed policy the train-to-held-out CVaR gap was 1.41
mg/L (0.070 -> 1.41), so a margin of that order is the measured price of
believing the sample.  The margin is a *bias* trade: it always costs money,
because it asks for compliance the constraint does not require.  It should
therefore be read as a bias-variance curve, not a free lunch, and the reported
number for a margin run must always be the small-sample cost it paid.

WHAT THE KNOB DID NOT CHANGE
----------------------------
`g_margin` defaults to 0.0 in `build_config`, and with 0.0 the objective is
term-for-term the historic `mean_J + rho_g * max(CVaR_G, 0)^2 + ...`.  Every run
made before the knob existed is reproduced bit for bit; `tests/test_cvar_margin.py`
pins that, along with `cvar`'s convention (worst alpha*M entries, so 10 of 200
at alpha = 0.05), the sign of the head term (`H` positive is sustainable, so the
penalty reads `cvar(-H)`), and numpy/torch agreement on both sides of the
boundary, because the two objectives are separate implementations.

AN HONEST LIMIT ON ARM B
------------------------
A margin calibrated on the gap of *one* policy assumes that gap transfers.
It is a hyperparameter chosen from eleven previous runs, not a theorem, and it
must be reported that way.  If arm B certifies at a margin and arm A does not,
the defensible claim is "the failure was estimator optimism, worth about a
point of CVaR", not "m_train = 256 was unnecessary".

HOW TO READ THE OUTCOME
-----------------------
    arm A certifies (lower Wilson bound > 0.94)  -> story (A); the 2001
        problem is fine and the twin was sample-limited.  Record the cost the
        larger sample bought (mean J should rise, since a less optimistic
        sample sees more constraint).
    neither arm certifies                        -> story (B); the 2001
        problem genuinely exceeds the design capacity, and the thesis should
        say so and pair it with the uniform ladder, which brackets how much
        more capacity would be needed.
    A fails, B certifies                         -> the failure was the
        estimator's boundary behaviour, not its variance: the useful lesson is
        about penalty design, not sample size.

RESULTS
-------
(filled in as the arms land; see DOCS/2001_capacity.md for the ladder and
DOCS/certification.txt for the certificates this builds on)
