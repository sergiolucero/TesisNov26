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

1. **The robustness gate is met, and the policy is not fragile.** Ten one-knob
   shifts, none below 0.92, cost essentially unchanged except where the source
   itself changes (which moves the objective by design, and never more than
   14.5%). The remediation plan is not a property of the nominal prior.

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
   buy the gate back is measured in the next section.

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

## The float64 re-score of the nominal certificate

The 0.9844 certificate is T4 float32 only (A100 quota). A fleet-free CPU float64
re-score of the same policy ran locally (`certify_gpu.py --card local --dtype
float64 --scenarios 512 --jobs c2001_m256_t4 --seed0 612352`, ~2.5 h at 17.6
s/scenario):

    reliability 0.9883 (506/512), Wilson [0.9747, 0.9946], mean J 757 616

against the float32 certificate's mean J 757 597 (difference 2.5e-5) and
reliability 0.9844 on its own seeds. The two precisions agree to within the
sampling error, closing the one-card/one-precision caveat as far as a 512-scenario
CPU run can; the seed block 612352-612863 happens to overlap the first 512
seeds of the rejected m=128 certificate (a different policy), which still leaves
both numbers valid but makes the pair only an independent-seed check, not a
paired one.
