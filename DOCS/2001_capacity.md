CAPACITY LADDER FOR THE 2001 PROBLEM
====================================
(2026-12-06)  SCRIPTS/_certify_spec.json, SCRIPTS/certify_gpu.py,
tests/test_certify.py::CapacityLadder

WHAT WAS OPEN
-------------
`DOCS/certification.txt` closes the 2001 chapter with the clearest negative
verdict in the record:

    paperGPU_2001  q* sum 76.17 m3/d, 4 active
                   pooled n = 2048  rel 0.8975  Wilson [0.8836, 0.9099]

Both intervals lie entirely below the 0.94 gate, so the *optimizer's* cheapest
policy is certified not-compliant.  What nobody had measured is the other half
of that sentence: at what capacity does the 2001 problem become certifiable?
The level-3 feasibility probe answered it at two scenarios (12.5 m3/d on all
nine wells -> G = [-0.973, -0.964]) and the capacity start answered it at one
(all nine at Q_max/9 -> "still violates" per the streamed log).  Two scenarios
and one streamed number are not a certificate.

WHAT THE LADDER IS
------------------
Five policies that are the *certified 2001 problem unchanged* -- same grid
(64x32x16), same aquifer, same KL basis (n_kl = 3936, 95.0% variance), same
nine wells, same five-year spin-up, same 4x3 compliance lattice over x = 45-100
m -- with `q` replaced by uniform pumping at a fixed total:

    job                    q per well   sum q*    note
    ---------------------- -----------  -------  -----------------------------
    c2001_uniform_90          10.000      90.0    just above the failed 76.17
    c2001_uniform_1125        12.500     112.5    the level-3 probe's rate
    c2001_uniform_135         15.000     135.0
    c2001_uniform_180         20.000     180.0
    c2001_capacity_200        22.222     200.0    Q_max, the design cap

Uniform on purpose.  The question is a property of the *problem*, not of a
search: "what total extraction makes the historic plume remediable?"  A uniform
policy is reproducible from the spec alone, needs no optimizer, and is the
honest comparison for the 76.17 m3/d concentrated policy -- it spreads the same
kind of water over all nine wells instead of concentrating it on four.

`tests/test_certify.py::CapacityLadder` enforces that only `q` differs from
`paperGPU_2001_t4` and that each rung hits its nominal total.  A certifier that
silently evaluated a different problem would be worse than none.

WHY DISJOINT SEEDS
------------------
Every previous certifier run used a fresh range, and the ladder continues:

    600000-601023  T4   float32  five legacy policies
    601024-602047  A100 float64  five legacy policies
    602048-603071  T4   float32  both 2001 policies
    603072-604095  A100 float64  both 2001 policies
    604096-605119  T4   float32  this ladder        <- new
    605120-606143  A100 float64  this ladder        <- new

Pooled n = 2048 per rung, disjoint from training (1000+), the original test
sets (500000+) and every earlier certificate.

LOCAL PREVIEW  (12 scenarios, float32, paperGPU grid, 4.5-4.9 s/scen)
--------------------------------------------------------------------
    job                   sum q*    mean J     rel     G range
    --------------------  -------  ---------  ------  --------------------
    c2001_uniform_90         90.0    695 274   0.917   -0.95 ... +0.79
    c2001_uniform_1125      112.5    777 264   0.917   -0.97 ... +0.25
    c2001_uniform_135       135.0    859 277   1.000   -0.98 ... -0.10
    c2001_uniform_180       180.0  1 023 348   1.000   -0.99 ... -0.49
    c2001_capacity_200      200.0  1 096 280   1.000   -0.99 ... -0.60

Two things the preview already establishes:

* The 112.5 rung reproduces the level-3 probe's mean cost across grids:
  777 264 here on 64x32x16 versus 777 047 on 128x64x32.  The ladder is
  measuring the same physics the probe did.
* The two low rungs fail on the *same* scenario (seed 710004, G = +0.79 at
  90 and +0.25 at 112.5, -0.10 at 135).  The transition between "remediable"
  and "not" is therefore not a smooth capacity effect but a single hard
  realization crossing the limit -- which is precisely why the 1024-scenario
  certificates are the deliverable and a 12-scenario preview is not.

The margins at 135+ are also thin (G between -0.10 and -0.99), so the ladder
may return "straddles the gate" at more than one rung.  That is a result too:
it would say the five-year plume sits on the edge of what 200 m3/d can certify.

HOW TO RUN IT
-------------
    # both cards, fresh provisions, disjoint seeds
    colab --config out3d_colab/colab_t4.json   --auth oauth2 run --gpu T4 \
        --timeout 0 --keep SCRIPTS/certify_gpu.py \
        --card t4   --seed0 604096 --scenarios 1024 --workers 2 --dtype float32 \
        --jobs c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,c2001_uniform_180,c2001_capacity_200 \
        --out out3d_colab/certify_2001_ladder_t4

    colab --config out3d_colab/colab_a100.json --auth oauth2 run --gpu A100 \
        --timeout 0 --keep SCRIPTS/certify_gpu.py \
        --card a100 --seed0 605120 --scenarios 1024 --workers 2 --dtype float64 \
        --jobs c2001_uniform_90,c2001_uniform_1125,c2001_uniform_135,c2001_uniform_180,c2001_capacity_200 \
        --out out3d_colab/certify_2001_ladder_a100

Then `SCRIPTS/certify_report.py --write` folds them into `certification.txt`.
Cost estimate from the measured 2001 rates (0.354 s/scen on T4, 0.254 on A100):
about 30 min on the T4 and 22 min on the A100, plus ~5 min of setup each.

WHAT THIS DOES NOT ANSWER
-------------------------
The ladder measures the *cheapest uniform* compliant design.  It does not ask
whether a *concentrated* policy can certify below 135 m3/d.  The optimizer
returned 76.17 m3/d that fails, so the search is either too aggressive or the
problem is genuinely capacity-hungry.  Settling that needs a new run of the
twin with the reliability penalty warmed up and `--m-train` raised (the
in-run 0.969 -> test 0.898 gap says the SAA sample was too small), which is a
separate job and is not part of this ladder.
