THE 2001 PROBLEM: HOW MUCH PUMPING DOES IT TAKE TO CERTIFY?
============================================================
(2026-12-06)  SCRIPTS/_certify_spec.json, SCRIPTS/certify_gpu.py,
SCRIPTS/certify_ladder_report.py, tests/test_certify*.py
Results: DOCS/certification_2001_capacity.txt, FIGURES/fig_capacity_ladder.png

WHAT WAS OPEN
-------------
`DOCS/certification.txt` closes the 2001 chapter with the clearest negative
verdict in the record:

    paperGPU_2001  q* sum 76.17 m3/d, 4 active
                   pooled n = 2048  rel 0.8975  Wilson [0.8836, 0.9099]

Both ends of that interval lie below the 0.94 gate, so the *optimizer's*
cheapest policy is certified not-compliant.  What nobody had measured is the
other half of the sentence: at what capacity does the 2001 problem become
certifiable?  The level-3 feasibility probe answered it on two scenarios
(12.5 m3/d on all nine wells -> G = [-0.973, -0.964]) and the capacity start
answered it with one streamed number.  Neither is a certificate.

WHAT THE LADDER IS
------------------
Five policies that are the *certified 2001 problem unchanged* -- same grid
(64x32x16), same aquifer, same KL basis (n_kl = 3936, 95.0% variance), same
nine wells, same five-year spin-up, same 4x3 compliance lattice over
x = 45-100 m -- with `q` replaced by uniform pumping at a fixed total:

    job                    q per well   sum q*    note
    ---------------------- -----------  -------  -----------------------------
    c2001_uniform_90          10.000      90.0    just above the failed 76.17
    c2001_uniform_1125        12.500     112.5    the level-3 probe's rate
    c2001_uniform_135         15.000     135.0
    c2001_uniform_180         20.000     180.0
    c2001_capacity_200        22.222     200.0    Q_max, the design cap

Uniform on purpose.  The question is a property of the *problem*, not of a
search: "what total extraction makes the historic plume remediable?"  A
uniform policy is reproducible from its spec alone, needs no optimizer, and is
the honest comparison for the 76.17 m3/d concentrated policy.

`tests/test_certify.py::CapacityLadder` enforces that only `q` differs from
`paperGPU_2001_t4` and that each rung hits its nominal total.

THE RESULT  (pooled over four independent draws, DISJOINT seed ranges)
---------------------------------------------------------------------
    76.17   optimizer, 4 wells    n=2048  0.8975  [0.8836, 0.9099]  REJECTED
    90.00   uniform, 9 wells      n=2048  0.7197  [0.6999, 0.7388]  REJECTED
   112.50   uniform, 9 wells      n=2048  0.7979  [0.7799, 0.8147]  REJECTED
   135.00   uniform, 9 wells      n=2048  0.8711  [0.8559, 0.8849]  REJECTED
   180.00   uniform, 9 wells      n=5120  0.9252  [0.9177, 0.9321]  REJECTED
   200.00   uniform, 9 wells      n=5120  0.9463  [0.9398, 0.9521]  straddles

REJECTED = the Wilson upper bound is below 0.94, i.e. the failure is not
small-sample luck.  Every adjacent pair is distinguishable at p < 1e-4 except
none -- 180 -> 200 is the weakest at p = 1.4e-5.

THE ANSWER
----------
**Within the design capacity, nothing certifies.**  Every rung up to and
including 180 m3/d is certified non-compliant.  At the design cap of 200 m3/d
the point estimate (0.9463) clears the gate by 0.63 pt and the Wilson lower
bound (0.9398) misses it by 0.02 pt.  At 5120 scenarios the certificate cannot
separate the 2001 problem from the gate; that is the finding, not a rounding
accident to chase with more compute.

WHAT THIS OVERTURNS
-------------------
1. "Full pumping complies with room to spare."  The feasibility probe read
   G = [-0.973, -0.964] at 112.5 m3/d on two scenarios and the write-up called
   the problem non-vacuous and feasible.  On 2048 held-out scenarios that same
   policy is 0.7979 [0.7799, 0.8147] -- certified non-compliant.  Two scenarios
   could not see a 14-point shortfall; this is the same lesson as
   `certification_notes.txt`, now with the sign reversed.
2. "The problem becomes tractable as capacity rises."  It does, but slowly and
   not within the envelope: 72 -> 80 -> 87 -> 93 -> 95 percent reliability for
   90 -> 112.5 -> 135 -> 180 -> 200 m3/d.  The curve is monotone and resolved,
   and it reaches the gate only at the design cap, where it stops.
3. **Capacity is not the whole story.**  The optimizer's concentrated 76.17
   m3/d policy (0.8975) beats uniform 90 m3/d (0.7197) by 18 points on the same
   problem, with *less* water.  Design shape dominates design budget at this
   scale.  A thesis claim of the form "the plume needs X m3/d" is therefore
   false without naming the design; the correct statement is a frontier.

WHY THE LADDER IS TRUSTWORTHY
-----------------------------
Four draws on disjoint seed ranges, never reused from an earlier certificate:

    604096-605119  T4   float32   all five rungs
    605120-606143  T4   float32   all five rungs
    606144-608191  T4   float32   180 and 200 only, 2048 each
    608192-609215  A100 float64   180 and 200 only, 1024 each

Replication is exact where it can be checked: the A100 float64 and T4 float32
draws agree within overlapping intervals on both repeated rungs
(0.9219 [0.9038, 0.9368] vs 0.9307 [0.9134, 0.9447] at 180; 0.9453 vs 0.9482
at 200), with per-scenario mean costs agreeing to 1.7e-5.  The T4 draws agree
with each other to 3e-5 in cost.  Precision is therefore not the story; the
sample size is, which is why the two boundary rungs carry 5120 scenarios each.

A NOTE ON THE PREVIEW
---------------------
A 12-scenario local preview was run before spending GPU time and reported
135 m3/d at reliability 1.000.  The certified answer is 0.8711.  The preview
was optimistic by 13 points and, read alone, would have "established" a
threshold 65 m3/d too low.  The preview is kept in the git history as the
illustration of why the ladder exists; the numbers above supersede it.

WHAT THIS DOES NOT ANSWER
-------------------------
The ladder measures the reliability of *uniform* designs only.  It says nothing
about whether a *concentrated* design certifies below 135 m3/d -- and the 76.17
m3/d row is the hint that one might, since it scores 0.8975 with 18 points less
water than uniform 135.

That question was settled the next day and this section is kept as the
prediction it made: the twin's 0.969-vs-0.898 gap was SAA overfitting, and a
re-run at m_train = 256 produced a 107.11 m3/d four-well policy certifying at
0.9844 [0.9780, 0.9889] over 2048 fresh scenarios -- see the last section of
DOCS/certification.txt.  So the ladder's conclusion holds exactly as stated
("no *uniform* design certifies below 200 m3/d") and is not a statement about
the 2001 problem, which turns out to be remediable after all.

HOW TO REPRODUCE
----------------
    python SCRIPTS/certify_ladder_report.py --write --figure

reads every `out3d_colab/certify_2001_ladder_*` directory, labels each draw
from its own `run_config_certify.json` (so a directory name cannot lie about
its dtype or seed range), pools by rung, and writes
`DOCS/certification_2001_capacity.txt` plus `FIGURES/fig_capacity_ladder.png`.

The launch scripts are committed: `out3d_colab/ladder_t4.bat` (draw 1),
`ladder_t4b.bat` (draw 2), `ladder_t4c.bat` (top two rungs), `ladder_a100c.bat`
(float64, top two rungs).  Cost measured: 0.36 s/scenario on the T4 float32,
0.265 s/scenario on the A100 float64; the whole ladder is about 2.5 GPU-hours.

Footgun, third occurrence (see also `certification.txt`): a Windows-style
`--out out3d_colab\x` makes the Linux VM create one directory whose NAME
contains the backslash, and the default download path misses it.  Draw 1 lost
its zip this way and was recovered with
`colab download 'content/out3d_colab\certify_2001_ladder_t4/certify_results.zip'`;
draws 2 and 3 pass forward slashes instead.  The A100 was 503-limited for
about 45 minutes (8 consecutive provisioning attempts) before draw 4 landed.
