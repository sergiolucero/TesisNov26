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
ARM A RAN, AND IT DECIDED THE QUESTION.  Story (A): the failure was the sample.

T4 float32 (the A100 was 503-unavailable for the entire window), m_train = 256,
3 starts, 203 evaluations per start at 29.45 s, 20 323 s wall:

    q* = [0, 0, 0, 0, 0, 31.946, 14.982, 41.157, 19.027]  sum 107.113 m3/d, 4 wells
    f* = 758 192      train J 757 528.06   test J 757 534.50   gap 8.5e-6

                    M     reliability   CVaR_G (mg/L)
    twin  m_train  64   0.969           +0.070    held out 0.898, +1.41
    arm A m_train 256   0.9883          +0.0258   held out 0.9766, +0.1126

The CVaR gap collapsed from 1.34 to 0.087 mg/L, the reliability gap from 7.1 to
1.2 points.  Certified on fresh seeds 609216-611263, n = 2048:

    c2001_m256_t4   2016/2048 = 0.9844   Wilson [0.9780, 0.9889]   EXCLUDES 0.94
                                                    mean J 757 597, 0.356 s/scenario
                    fresh seeds 609216-611263, disjoint from every earlier one

So the 2001 problem is remediable, and the earlier certificate was a statement
about one under-sampled optimisation.  Full write-up in the last section of
DOCS/certification.txt.

THE DIRECTION OF THE CORRECTION IS THE INTERESTING PART
-------------------------------------------------------
I expected more samples to let the optimizer find a CHEAPER certifying policy:
a less optimistic sample should see less headroom, or so the intuition went, and
the 76 m3/d basin looked already cheap.  The opposite happened.  At m_train = 256
the optimizer chose 22% MORE pumping than the m=64 twin and paid 17.5% more cost
(757 597 vs 644 960) -- because the small sample could not see the tail it was
being scored on, so it under-designed the system rather than over-spending on it.

That is the corrected reading of the original result: "0.8975 at 76 m3/d" was not
a cheap design that fell short, it was an *under-sized* design that a 64-scenario
sample declared sufficient.  Writing it up as "the 2001 problem is unremediable
at 76 m3/d" was one inference too far; writing it up as "SAA on 64 scenarios
under-pumps by ~30 m3/d here" is the claim the evidence supports.

ARM B WAS NOT RUN, AND WHY THAT IS FINE
---------------------------------------
The margin knob exists, is tested, and is committed (--cvar-margin), but the
outcome above makes it unnecessary for the 2001 question: the sample-size fix
alone moved the policy from certified-failing to certified-passing with a
9-point interval margin.  Running arm B anyway would answer a different question
-- whether a margin could have bought the same reliability at M = 64 -- which is
a question about cheap estimators, not about the 2001 problem.  It is left as
the obvious experiment for a regime where m_train cannot be raised (memory or
wall clock), which is exactly the T4 case here: m_train = 256 needs
--batch-chunk 4 on a 14.5 GB card and --batch-chunk 2 on a 39.5 GB float64
A100, because the compass evaluates 18 candidates x M scenarios in one batch.
Without chunking both cards OOM'd at m = 256, which is worth knowing before
anyone tries m = 512.

WHAT THIS DOES NOT ESTABLISH
----------------------------
One draw at one sample size, on one card, with one seed block.  The claim
"m_train = 256 suffices for the 2001 problem" is supported by a certificate at
0.9844 [0.9780, 0.9889]; the claim "m_train = 256 is necessary" is not, and the
128 rung now shows why that distinction matters.

The middle point took three attempts.  The first two did not survive:

  attempt 1  m_train 128, 3 starts, 203 evals/start, 13.9 s/eval.
             Start 1 converged to 85.94 m3/d (f = 691 785) at eval 180/203;
             the T4 session was reclaimed mid-start-2 at ~2.3 h with no zip.
  attempt 2  m_train 128, 2 starts, 170 evals/start, --batch-chunk 8.
             Start 1 converged to 87.50 m3/d (f = 694 818) at eval 147/170,
             reproducing attempt 1 to within 1.6 m3/d; the session then
             vanished at ~2 h of job time with no zip, again mid-run.

Both losses were consistent with a free-tier T4 wall-clock/usage limit rather
than a bug: the same code at m=256 ran 5.6 h on the same card two nights earlier,
and the run log shows a clean optimisation in progress at the moment the session
disappeared.

The 128 arm lands at 86-88 m3/d, between m=64's 76.17 and m=256's 107.11 --- and
that placement turned out not to predict reliability at all, which is this
document's most useful correction to itself.

A third attempt (one start, the zero start, 200 evals, 70 min) DID complete and
produced a two-well 85.94 m3/d policy (f* = 689 587), and it was certified on
fresh seeds 612352-614399 (n = 2048, T4): reliability 0.8911 [0.8769, 0.9039],
mean J 680 565.  That is REJECTED, and slightly below the m = 64 twin's 0.8975.
The sample-size curve is therefore NOT monotone:

    M_train   64       76.17 m3/d   0.8975 [0.8836, 0.9099]   train CVaR +0.070
    M_train  128       85.94 m3/d   0.8911 [0.8769, 0.9039]   train CVaR +0.095
    M_train  256      107.11 m3/d   0.9844 [0.9780, 0.9889]   train CVaR +0.0258

The discriminating variable is not M but the train CVaR at the stopping point:
the two runs that finished ON the hinge (0.070, 0.095) both failed out of sample
by 1.4-1.6 mg/L, and the one that finished with margin (0.0258) certified.  The
tail count alpha*M = 3.2 / 6.4 / 12.8 is the reading that fits -- three or six
tail draws give a CVaR estimate whose gradient is essentially noise -- but that
is a hypothesis on three points, not a measured law.  See the last section of
DOCS/certification.txt.
If the thesis needs the three-point curve, certify `c2001_m128_t4` (spec entry
already committed, seeds 612352-614399 reserved) on whatever runtime is next
available; the policy is baked in and the job needs no new run.
