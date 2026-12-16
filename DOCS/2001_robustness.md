# Is the 107 m3/d policy robust, or a property of its prior?

Stage O-6 asks for a robustness gate: under a moderate distribution shift,
reliability must stay at or above `1 - alpha - 5% = 0.90` and cost degradation
must stay under 20%. The certified 2001 policy (`c2001_m256_t4`, q* =
[0,0,0,0,0,31.95,14.98,41.16,19.03], 107.11 m3/d over 4 wells, certified 0.9844
on the nominal prior with seeds 609216-611263) had never been tested on a prior
it was not optimised for. This is that test.

## Design

The policy `q` is held fixed. One prior knob is moved per job and nothing else:
same grid, same wells, same 12-point compliance lattice, same 100 steps, same
cost model. The shifted config is a copy of `c2001_m256_t4` from
`SCRIPTS/_certify_spec.json` with one key changed; the ten jobs live in
`SCRIPTS/_shift_spec.json` (manifest with the human description in
`SCRIPTS/_shift_spec_manifest.json`). They are evaluated by the same certifier
via a runtime `--spec` hook, so the estimator is the one that produced every
other number in this file. Fresh scenario seeds (616448-616959 at n = 512, then
616960-619007 for the three refills at n = 2048).

## Result at n = 512 (all ten knobs)

| shift | moved | reliability | cost vs base | O-6 gate |
|---|---|---|---|---|
| `shift_grad_hi` | gradient +50% | 1.0000 | -1.4% | PASS |
| `shift_sigma_lo` | heterogeneity -30% | 0.9961 | +0.0% | PASS |
| `shift_source_lo` | source strength -30% | 0.9883 | -14.5% | PASS |
| `shift_ell_lo` | correlation length -40% | 0.9863 | +0.0% | PASS |
| `shift_ell_hi` | correlation length +50% | 0.9727 | -0.0% | PASS |
| `shift_days_hi` | leak duration +25% | 0.9629 | +9.6% | PASS |
| `shift_source_hi` | source strength +30% | 0.9531 | +14.4% | PASS |
| `shift_sigma_hi` | heterogeneity +30% | 0.9434 | -0.1% | PASS |
| `shift_k0_lo` | conductivity -30% | 0.9199 | +0.1% | PASS |
| `shift_grad_lo` | gradient -50% | 0.9160 | +0.1% | PASS |

Every point estimate clears the 0.90 robustness floor and no cost moves by more
than 14.5%. The three lowest had Wilson lower bounds under 0.90 at n = 512, so
they were refilled at n = 2048 on fresh seeds.

## The three hard shifts at n = 2048

| shift | reliability | Wilson | vs the 0.90 robustness floor | vs the 0.94 compliance gate | cost |
|---|---|---|---|---|---|
| `shift_grad_lo` | **0.9287** | [0.9167, 0.9391] | CLEARS (low bound 0.9167) | below | +0.1% |
| `shift_k0_lo` | **0.9307** | [0.9188, 0.9409] | CLEARS | below | +0.1% |
| `shift_sigma_hi` | 0.9448 | [0.9341, 0.9539] | CLEARS | straddles | -0.1% |

## What this says

1. **Under every ONE-KNOB shift the robustness gate is met, and the policy is
   not fragile.** Ten one-knob shifts, none below 0.92, cost essentially
   unchanged except where the source itself changes (which moves the objective
   by design, and never more than 14.5%). The remediation plan is not a property
   of the nominal prior. **But this does not survive combining the knobs** ---
   two-knob hydraulic pairs fall to 0.86-0.88, below the 0.90 floor (see
   "Joint shifts" below).

2. **It is not invulnerable either, and the two knobs that hurt are the
   hydraulic ones.** Halving the gradient (0.001 -> 0.0005) or cutting
   conductivity by 30% (k0 10 -> 7) drops reliability to ~0.93, about 5.5 points
   below the certificate, and still six points above the robustness floor. Both
   act the same way: they slow the flush, so the plume lingers longer against
   the same 10-year compliance lattice. Heterogeneity +30% costs ~4 points.

3. **The 0.94 compliance gate is stricter than the 0.90 robustness gate, and the
   hard shifts sit between them.** A halved gradient puts this policy out of
   compliance by the certification standard in force for the nominal prior
   (0.9287, interval below 0.94) while remaining robust by the O-6 standard. If
   a reader takes the 0.94 gate as unconditional, the honest statement is that
   the policy is certified for the prior it was optimised on and robust, not
   certified, under the two hydraulic shifts that matter most. What it costs to
   buy the gate back is measured in the next section. A single policy that
   clears 0.94 on BOTH priors does exist (the re-optimised one, below).

4. **The cost columns also validate the accounting.** Shifting the source
   strength or duration moves mean J by ~10-14% in the obvious direction with
   the policy fixed, while the prior knobs that do not enter the mass budget
   (sigma, ell) leave it unchanged to 0.1%. A cost model that did not respond
   to the source would have been suspect.

## Reproduce

    python SCRIPTS/certify_gpu.py --card local --spec SCRIPTS/_shift_spec.json \
        --jobs shift_sigma_hi --seed0 616448 --scenarios 512 --workers 1 \
        --out out3d_colab/certify_shift_local

Artifacts: `out3d_colab/certify_shift/` (n = 512 sweep, seeds 616448-616959) and
`out3d_colab/certify_shift2/` (n = 2048 refills, seeds 616960-619007), each with
`results.json`, the per-shard `part_*.json` (which keep the per-scenario G
vector) and `run_config_certify.json`.


## Buying the gate back: re-optimise on the shifted prior

The halved gradient (`grad` 0.001 -> 0.0005) is the hardest shift, and the one
where the certified policy lands at 0.9287, below 0.94. Two re-optimisations
were run on that prior, both with m_train = 256, one start from q = 0, 140
evaluations (~70 min of T4, the safe session length), fresh training seeds
13000..13255 / 810000..810127:

**(a) Same wells, pinned layout.** The `paperGPU_2001` well layout is placed on
the design plume, so a shifted prior *moves the nine wells* unless the layout is
pinned (`--pin-wells-json`, added for this; the design plume at grad = 0.0005
puts the wells somewhere else). With the nominal `c2001_m256_t4` layout pinned,
the optimiser returns

    q* = [0, 0, 50, 0, 0, 0, 0, 50, 26.5625] m3/d,  sum 126.56 over wells 3, 8, 9
    f* = 830 382, in-run test reliability 0.9766, train CVaR_G +0.037

Certified on the shifted prior with fresh seeds 621056-623103 (n = 2048):

    reliability 0.9771 [0.9696, 0.9827]  EXCLUDES 0.94,  mean J 829 007

**(b) Layout free to move.** The same search without pinning put the wells
where the shifted design plume wants them (a different nine-well layout) and
returned q* sum 112.5 m3/d over three of *its own* wells, f* = 781 142.
Certified on the shifted prior with fresh seeds 623104-625151 (n = 2048):

    reliability 0.9697 [0.9614, 0.9763]  EXCLUDES 0.94,  mean J 777 705

**The comparison, all on the halved-gradient prior:**

| design | total m3/d | mean J | reliability (n = 2048) | vs 0.94 |
|---|---|---|---|---|
| nominal policy, unchanged | 107.11 | 758 235 | 0.9287 [0.9167, 0.9391] | below |
| re-optimised, layout pinned | 126.56 (+18%) | 829 007 (+9.4%) | 0.9771 [0.9696, 0.9827] | EXCLUDES |
| re-optimised, layout free | 112.5 (+5%) | 777 705 (+2.6%) | 0.9697 [0.9614, 0.9763] | EXCLUDES |

So the answer to "what does compliance cost under the shift" is:

- **At fixed wells, about 18% more water and 9.4% more cost** (126.56 vs 107.11
  m3/d, +50 m3/d at wells 3 and 8 and 57% more at well 9 relative to the nominal
  split), which buys 0.9287 -> 0.9771.
- **If the layout is allowed to move with the prior, only 5% more water and 2.6%
  more cost** (112.5 m3/d, 777 705), which buys 0.9287 -> 0.9697. The cheaper
  fix is placement, the same lesson as the capacity ladder, one level down.

**A caveat that the failed first attempt earned:** the first certificate of the
re-optimised policy was run against the *nominal* spec wells, because the spec
was built from `c2001_m256_t4` and only `q` was replaced. It came back at 0.0752
(154/2048) and was discarded: the policy had been optimised for its own, moved
well layout, so evaluating it on the nominal wells put 50 m3/d into the wrong
screen. The 0.0752 run (seeds 619008-621055) is an invalid comparison and is
not used anywhere; any shifted-prior experiment must carry the run's own
`wells`, and `--pin-wells-json` exists so that the fixed-layout comparison is
itself possible.

## Joint shifts: the one-at-a-time sweep was optimistic

The ten-knob sweep moved one knob at a time. The three knobs that hurt
(`grad_lo`, `k0_lo`, `sigma_hi`) are all hydraulic, so their combinations were
tested next (`SCRIPTS/_joint_spec.json`, same policy q held fixed, same grid /
wells / lattice / cost), first at n = 512 (seeds 625152-625663) and then the
surprising ones refilled at n = 2048 (seeds 625664-627711):

| joint shift | n = 512 | n = 2048 | Wilson (n=2048) | J | vs 0.90 floor |
|---|---|---|---|---|---|
| grad_lo + k0_lo | 0.9648 | (not refilled) | --- | 757 993 | CLEARS, unexpectedly high |
| grad_lo + sigma_hi | 0.8340 | **0.8618** | [0.8462, 0.8761] | 758 307 | **BELOW** |
| k0_lo + sigma_hi | 0.8691 | **0.8765** | [0.8615, 0.8900] | 758 236 | **BELOW** |
| all three | 0.8945 | **0.9111** | [0.8980, 0.9227] | 758 119 | point clears, bound straddles |

The interactions are strongly non-additive and not monotone in the number of
knobs: `grad_lo + k0_lo` is *better* than either alone (0.965 vs 0.929/0.931),
while either pair containing `sigma_hi` collapses to 0.86-0.88 and the triple
comes back up to 0.911. Cost is flat to 0.1% in every case, so this is purely a
failure-probability effect: higher heterogeneity plus slower flushing makes
hard realizations cross the compliance limit.

**Revision of the stage O-6 verdict:** the robustness floor is met for every
single-knob shift, but NOT for two-knob combinations of the hydraulic knobs
(0.8618 and 0.8765, both Wilson intervals wholly below 0.90). The policy is
robust to one prior perturbation at a time; it is not robust to a joint
hydraulic prior shift. Whether such a joint shift counts as the "moderate
distribution shift" of the gate is a definition call; reported as measured, the
honest sentence is "robust to any one knob, not to the hydraulic pairs".

## One policy for both priors?

The re-optimised pinned-layout policy of the previous section (q sum 126.56
m3/d, trained ON the grad = 0.0005 prior) was also scored on the NOMINAL prior
(job `gradlo_pin_on_nominal`, seeds 627712-629759, n = 2048):

    nominal prior  : reliability 0.9878 [0.9820, 0.9917], mean J 828 475
    halved-gradient: reliability 0.9771 [0.9696, 0.9827], mean J 829 007

So this single policy clears 0.94 on both priors, with the nominal-optimal
policy (107.11 m3/d, 0.9844 on nominal) failing the shifted one (0.9287). The
price of a policy that is compliant under either prior is +18% water and +9.4%
cost on the nominal prior. Note it does NOT automatically cover the joint
shifts above; those were not re-tested with it.

## Does the cross-prior policy fix the joint shifts?

The pinned-layout policy re-optimised on the halved-gradient prior (126.56
m3/d) clears 0.94 on both priors. Scored on the four joint hydraulic shifts
with fixed q (`SCRIPTS/_joint_cross_spec.json`, n = 1024, seeds 631808-632831,
T4 float32):

| joint shift | nominal policy (107.11 m3/d) | cross-prior policy (126.56 m3/d) |
|---|---|---|
| grad_lo + k0_lo | 0.9648 (n=512) | **0.9902** [0.9821, 0.9947] |
| grad_lo + sigma_hi | 0.8618 [0.8462, 0.8761] (n=2048) | **0.9277** [0.9102, 0.9420] |
| k0_lo + sigma_hi | 0.8765 [0.8615, 0.8900] (n=2048) | **0.9277** [0.9102, 0.9420] |
| all three | 0.9111 [0.8980, 0.9227] (n=2048) | **0.9619** [0.9484, 0.9720] |

Mean J is ~829k in every row, flat to 0.1%. So the fix repairs the O-6
robustness failure: every joint shift now clears the 0.90 floor (Wilson lower
bounds >= 0.9102) and three of four clear 0.94; but the two sigma-containing
pairs stay below the 0.94 compliance gate at 0.9277, so robustness to the
joint hydraulic shift is bought at +9.4% cost, not a second certificate.

## The float64 re-score, a GPU test, and the reproducibility bug it caught

The 0.9844 certificate is T4 float32 only (A100 quota-blocked). A fleet-free CPU
float64 re-score of the same policy (`--card local --dtype float64 --scenarios
512 --seed0 612352`, ~2.5 h at 17.6 s/scenario) gave

    reliability 0.9883 (506/512), Wilson [0.9747, 0.9946], mean J 757 616

against the float32 certificate's 757 597 (+2.5e-5). Then an L4/T4 float64 test
of the SAME 512 seeds came back **0.9766 (500/512), mean J 757 603**, with ten
per-scenario compliance flips and per-scenario G differences up to 1.7 mg/L.
That looked like a precision problem, and it was not:

* CPU float32 and CPU float64 on the local machine agreed per scenario
  (G = -0.74428 vs -0.74422 for seed 612423);
* on the Colab VM, CPU float64 and CUDA float64 agreed exactly
  (G = +0.891692 both);
* but local CPU float64 and Colab CPU float64 DISAGREED (+0.8917 vs -0.7442).

The cause: `np.linalg.eigh` leaves the sign of an eigenvector arbitrary, and
numpy 2.5.3 (local) and numpy 2.4.6 (the Colab image) return opposite signs
for some 1D modes. `_eig_1d` passed those signs into the KL expansion, so the
same seed sampled a *different random field* on the two machines. (The
eigenvalues, and every coefficient drawn from the RNG, were identical across
versions; the distribution of fields is unchanged because the coefficients are
i.i.d. symmetric -- which is why every aggregate result above, and all the
certificates, remain valid; only seed-to-seed reproduction was broken.)

**Fix** (commit `37b56fd`, test `tests/test_kl3d_reproducibility.py`):
`_eig_1d` now fixes each mode's sign with a deterministic asymmetric
functional, `sign(phi @ w)` where `w = default_rng(12345).standard_normal(n)`
(an entry- or max-abs-based sign rule is not usable because Neumann cosine
modes tie). After the fix the local and Colab fields agree to 1e-13, and a
2-scenario float64 check matches to 13 decimals:

    local  G = [-0.9613044628615665, -0.9643824814561797]
    colab  G = [-0.9613044628615629, -0.9643824814561783]

Pre-fix certificates and sweeps were produced on the same Colab numpy 2.4.6
environment and are mutually consistent; their seeds just no longer reproduce
byte-for-byte on a machine with a different LAPACK.

## A canonical GPU float64 certificate

With the sign fix pinned, the m_train = 256 policy was re-certified in float64
on a T4 (the L4 measured 0.46 s/scenario float64; T4 float64 0.93 s/scenario),
n = 2048 on fresh seeds 629760-631807, output
`out3d_colab/certify_f64_gpu/`:

    reliability 0.9790 (2005/2048), Wilson [0.9718, 0.9844], mean J 757 513

It excludes the 0.94 gate and sits within sampling error of the float32
certificate 0.9844 [0.9780, 0.9889] (different scenario draws; intervals
overlap). The float32-only caveat is now closed with a full-length GPU float64
certificate.


## Buying the 0.94 gate back on the sigma pairs: re-optimise on grad_lo + sigma_hi

The cross-prior 126.56 m3/d policy fixed the 0.90 robustness floor but left the
two sigma-containing joint shifts at 0.9277 [0.9102, 0.9420], just below the
0.94 gate. The remedy was the same recipe one step further: re-optimise on the
joint shift itself, with the nominal nine-well layout pinned
(`SCRIPTS/_nominal_wells.json`).

Protocol: `full3D_colab_run.py --preset paperGPU_2001 --backend torch --dtype
float32 --m-train 256 --n-starts 1 --max-evals 140 --batch-chunk 4 --seed-train
14000 --seed-test 820000 --prior grad=0.0005 --prior sigma=0.65
--pin-wells-json SCRIPTS/_nominal_wells.json` at commit `01e86c7` (T4 float32,
4188 s wall, 140 evals). Two earlier launches were lost to Modern Standby on
the local laptop: the driver froze and the Colab assignment was pruned while
the job was still running (see `SCRIPTS/keep_awake.py`); the completion kept
running under a display-request keep-awake.

Result: `q* = [0, 0, 0, 0, 0, 43.75, 0, 50, 50]` m3/d, total 143.75 m3/d over
three wells (wells 6, 8, 9 in 1-based indexing), f* = 892 006. In-run archive
scores: train M=256 mean_J 891 446.9, CVaR_G +0.0236, reliability 0.984375;
test M=128 mean_J 891 418.7, CVaR_G +0.1292, reliability 0.96875, mean tau
1715.5 d. Artifacts: `out3d_colab/run_2001_gradlo_sigma/`.

Certification, `SCRIPTS/_joint_opt_spec.json`, T4 float32:

| shift | n | seeds | reliability | Wilson 95 | mean J | mean tau |
|---|---|---|---|---|---|---|
| grad_lo + sigma_hi (own shift) | 2048 | 632832-634879 | 0.9839 | [0.9775, 0.9885] | 891 432 | 1735 d |
| k0_lo + sigma_hi | 1024 | 634880-635903 | 0.9814 | [0.9712, 0.9881] | 891 479 | 1819 d |
| grad_lo + k0_lo + sigma_hi | 1024 | 634880-635903 | 0.9941 | [0.9873, 0.9973] | 891 251 | 1555 d |
| nominal | 1024 | 634880-635903 | 0.9990 | [0.9945, 0.9998] | 890 950 | 1645 d |

The three n=1024 jobs shared one seed0 block (paired draws); the own-shift run
took 699 s. All four clear both the 0.90 floor and the 0.94 gate, so both sigma
pairs are now compliant under a single fixed policy.

Cost: 143.75 m3/d is +34.2% water against the nominal 107.11 m3/d policy and
mean J 891 432 is +17.7% higher (757 513 nominal), and +7.5% cost over the
126.56 m3/d cross-prior policy. The non-monotonicity reappears: the triple
(0.9941) is more reliable than either sigma pair, so the policy is not merely
grey-zone compliant but comfortably clear on the hardest of the four. The
grad_lo + k0_lo joint shift was not re-run for this policy (the earlier policy
scored 0.9902 there and the triple 0.9941).

Seed ledger after this work: 632832-634879 and 634880-635903 consumed; next
free 2001 fresh-seed block is 635904.

## The full robustness matrix of the 143.75 m3/d policy

The sigma-pair fix was certified on its own shift, the two sigma pairs, the
triple and the nominal prior. To give it the same robustness audit as the
nominal 107.11 m3/d policy, the complete eleven-job sweep was run on fresh
seeds 635904-636415 (`SCRIPTS/_gradsig_shift_spec.json`, n=512 each, T4
float32, one shared seed0 block, 1810 s, artifacts under
`out3d_colab/certify_gradsig_shift/`):

| one knob moved / joint shift | reliability (n=512) | Wilson 95 | mean J |
|---|---|---|---|
| heterogeneity sigma_hi | 0.9922 | [0.9801, 0.9970] | 890 205 |
| heterogeneity sigma_lo | 1.0000 | [0.9926, 1.0000] | 891 120 |
| correlation length hi | 0.9922 | [0.9801, 0.9970] | 890 487 |
| correlation length lo | 1.0000 | [0.9926, 1.0000] | 891 144 |
| source strength hi | 1.0000 | [0.9926, 1.0000] | 1 000 304 |
| source strength lo | 1.0000 | [0.9926, 1.0000] | 781 386 |
| leak duration hi | 1.0000 | [0.9926, 1.0000] | 963 893 |
| gradient hi | 1.0000 | [0.9926, 1.0000] | 880 756 |
| gradient lo | 0.9980 | [0.9890, 0.9997] | 891 324 |
| conductivity lo | 0.9980 | [0.9890, 0.9997] | 891 414 |
| grad_lo + k0_lo | 1.0000 | [0.9926, 1.0000] | 891 100 |

Every row clears both the 0.90 O-6 floor and the 0.94 compliance gate; the
minimum point estimate is 0.9922 (8 misses in 512). Mean J moves only where
the source budget moves (-12.3% for source_lo, +12.2% for source_hi, -1.2% for
grad_hi and leak-duration hi) and is flat (±0.1%) for every hydraulic and
geometric knob. The 143.75 m3/d policy is therefore not merely repaired on the
two sigma pairs: its entire one-knob neighbourhood is compliant.

## Why combined shifts are non-additive: paired failure sets

The non-monotone ordering (triple > both sigma pairs; grad_lo + k0_lo easiest)
was already visible in the point estimates. Because the shifts in each sweep
share one seed0 block they are paired scenario-for-scenario, so the failure
sets can be compared directly with `SCRIPTS/joint_pairs_report.py` (part shards
carry the per-scenario G array). Three findings survive across the three
certified policies:

| policy (paired seeds, n) | triple vs pair | failures triple / pair | shared | triple-only | other-only | mean dG | corr |
|---|---|---|---|---|---|---|---|
| nominal 107.11 (625152-625663, 512) | grad_lo+k0_lo vs sigma pairs | 54 / 67 (k0sig) | 26 | 28 | 41 | -0.091 | 0.544 |
| nominal 107.11 | triple vs grad_sigma | 54 / 85 | 47 | 7 | 38 | -0.135 | 0.830 |
| pinopt 126.56 (631808-632831, 1024) | triple vs grad_sigma | 39 / 74 | 33 | 6 | 41 | -0.107 | 0.838 |
| pinopt 126.56 | triple vs k0_sigma | 39 / 74 | 21 | 18 | 53 | -0.105 | 0.526 |
| gradsig 143.75 (634880-635903, 1024) | triple vs k0_sigma | 6 / 19 | 4 | 2 | 15 | -0.078 | 0.743 |

1. The failure sets are not nested. For the gradsig policy the five tiny
   violations among the 15 k0_sigma-only scenarios are 0.005-0.050 mg/L, while
   the two triple-only failures are 0.274 and 0.188 mg/L and are negative under
   k0_sigma; adding grad_lo lifts 15 of the 19 k0_sigma failures above the line
   while turning 2 cleaner scenarios into failures.
2. Adding grad_lo on top of k0+sigma improves G in 87.7% of paired scenarios
   (mean difference -0.078 mg/L, correlation 0.743), whereas the triple vs
   nominal correlation is only 0.434 because both the K scaling and the
   velocity field differ. The pairwise antagonism is a property of the paired
   fields, not of the marginal rates.
3. grad_lo+k0_lo is a strict subset of the triple failures in both the nominal
   policy (18 vs 54, other-only 0) and the pinopt policy (10 vs 39), which is
   the cleanest statement of the non-monotonicity: the individually mildest
   pair is contained in the worst failures of the harder shifts.

Seed ledger after this sweep: 635904-636415 consumed (11 jobs sharing one
seed0, n=512 each); next free 2001 fresh-seed block is 636416.
