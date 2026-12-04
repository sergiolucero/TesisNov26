# Contributions to the broader scientific community

This project is a study of **stochastic optimization in a PDE-constrained
setting**: designing a pump-and-treat groundwater remediation policy under
hydraulic-conductivity uncertainty (a log-normal field represented by a
Karhunen–Loève expansion [8]), subject to a CVaR chance constraint [3] on the
compliance-point concentration. The immediate object of study is an aquifer, but
the phenomena uncovered are not specific to aquifers. This note distils the
effort into transferable lessons for the community that works on optimization
under uncertainty with expensive, physics-based forward models.

The structure is: what we learned about the *optimization* (Section 1), what we
learned about the *computation* (Section 2), and where the open questions point
(Section 3).

---

## 1. Methodological contributions: the reliability of a stochastic optimum

### 1.1 A small SAA sample prices the tail with almost no draws — and the optimizer exploits it

A CVaR constraint at level $\alpha$ [3] is estimated from $\alpha M$ scenarios
in a sample-average approximation (SAA) [4,5]. In
this work, a `size_mid` run used $M_{\text{train}}=24$, giving **1.2 draws** in
the 5% tail; even the headline `paper` preset at $M=64$ gives only **3.2
draws**. The optimizer therefore prices the violation it is buying from
approximately one scenario, and every scenario slightly worse than that one is
free. The result is a policy that is optimal *for its sample* and unsafe *for
the aquifer*: reliability $0.875$ out of sample against a $0.95$ target.

The general lesson is that **CVaR/SAA constraints are not binding in the way the
formulation intends once $\alpha M$ is small**, regardless of how smooth or
well-posed the forward model is. This is a property of the sample, not the PDE.
Any PDE-constrained SAA study should report $\alpha M$ explicitly and treat a
result certified at $\alpha M < 5$ as provisional.

### 1.2 Multimodality is real, and which basin you find depends on the search

At the *same* grid, with *identical* random-field realizations and wells, a
serial pattern search and a batched pattern search landed in **two different,
genuine local minima**:

| solution | train objective | train reliability | test objective | test reliability |
|---|---:|---:|---:|---:|
| four wells, 50 m³/d | 547 606 | 1.000 | 557 559 | 0.969 |
| one well, 25 m³/d | 455 747 | 0.984 | 639 489 | 0.914 |

(Measured on the 128-scenario test set. At 2048 held-out scenarios the same two
policies score 0.9727 [0.9647, 0.9789] and 0.9604 [0.9511, 0.9681]: the basins are
genuine, but the reliability gap between them is sampling noise — see the
certification lesson below.)

The cheaper-in-sample solution is the one that overfits. The batched search
minimizes the training objective *more* aggressively and finds the fragile
basin; the serial search stops in the robust one. This is a general warning:
**for nonconvex stochastic objectives, "better" optimization (lower in-sample
cost) can mean *worse* generalization**, and a single multi-start run is not a
certificate. Out-of-sample re-scoring is not optional.

### 1.3 Separate numerical error from modelling error with an independent reference

When the two optima above diverged, the first suspicion was float32 arithmetic
in the GPU backend. The decisive test re-scored both policies on an independent
float64 reference (a sparse-LU solver with no shared code). The reference agreed
with the float32 GPU backend to $\sim 10^{-6}$ in objective and reproduced the
documented baseline to the cent — so the divergence was *not* a precision bug.

This is a reusable protocol for the community: **before attributing a surprise
in a mixed-precision or accelerated pipeline to numerics, re-score the solution
on an independent high-precision reference.** A single re-scoring table
separates "the solver lied" from "the problem is genuinely multimodal / the
sample is genuinely too small". We found the latter.

### 1.4 Reliability is a binomial statistic, not a real number

Reliability (fraction of compliant scenarios) moves by $1/M$ per scenario. A
difference of one scenario out of 128 is a *sign flip*, not a measurement. A
point estimate of $0.969$ on 128 scenarios has a Wilson interval [7]
$[0.922, 0.988]$, which does **not** clear a $0.94$ gate. The lesson: **chance
constraints certified from small out-of-sample sets must be reported with
intervals**, and a gate that only clears as a point estimate should be labelled
"encouraging", not "certified".

### 1.5 A chance constraint monitors a set of locations, not a point

Moving the plume's history changes where the constraint has to be evaluated, and
nothing in the optimizer notices if that is wrong. In the "2001" problem a
contaminant spreads for five unpumped years and the source is then removed; the
compliance point inherited from the point-source chapter sits at $x=185$ m, which
this plume never reaches --- the measured un-pumped profile peaks at
$x\approx87.5$ m and is numerically zero beyond $x\approx100$ m --- so doing
nothing complies and $\mathbf{q}^*=\mathbf{0}$ is the correct answer to a badly
posed problem. The *same* defect made a full level-3 run's compliance record read
zero in every scenario. Replacing the point with a $4\times3$ lattice over the
measured footprint ($x\in[45,100]$ m, $y\in[10,90]$ m) turns the identical
instance into one where no pumping violates by $\mathcal{G}\approx150$.

What the properly posed problem yields is a policy of $76.17$ m$^3$/d --- $38\%$
of plant capacity, one well at its limit, treatment dominating the cost, a factor
of $4.3$ in expected cost over doing nothing --- that converts reliability
$0.102$ into $0.898$. Re-scored on $2048$ fresh scenarios the policy is
*certified below* the gate: $0.8975$ with interval $[0.8836, 0.9099]$ for one
card's policy and $0.8994$ with $[0.8856, 0.9117]$ for the other's, the only
pumping design in this record whose failure is settled rather than merely
observed. Two lessons: **a constraint evaluated where the plume is not is not a
constraint**, and where the plume is must be *measured* --- an extent probe, not
an assumption --- whenever the source is removed or the history is extended. Also
worth noting: here the $128$-scenario point estimates happened to be accurate to
half a point. A small sample can be lucky; that is why the interval, not the
point, is the deliverable.

---

## 2. Computational contributions: where the wall actually is

### 2.1 Batch the *search*, not just the solve

The naive hope — "put the PDE solve on a GPU" — is often wrong for
single-realization forward models. The 3D sparse-LU solve here is
fill-in-bound ($t \propto n^{1.9}$) and a GPU buys nothing on it. The real
speedup came from **batching the derivative-free search**: $2n_{\text{wells}}$
compass candidates $\times M$ scenarios into one matrix-free Krylov solve. The
bottleneck is then *batch size / latency amortization*, not FLOPs. This is a
portable pattern for any derivative-free or multi-scenario PDE optimization:
**treat the search as a batched linear algebra problem, and size the batch to
amortize fixed solver overhead**, rather than refining the single solve.

### 2.2 A cost taxonomy: solver-bound vs search-bound

The same method passes through two regimes. At small-to-mid grids the forward
solve is the cost. At fine grids the *search* becomes the binding constraint:
a "certified" mid-size 3D policy needs $M_{\text{train}}\approx 100$ scenarios
and $\sim$300 evaluations per start, i.e. **~18 hours on one CPU** — the first
point at which the optimizer, not the PDE, is the wall. Naming which regime one
is in (solve-bound vs search-bound) before choosing hardware or an algorithm is
a transferable piece of engineering judgment: it decides whether to invest in a
faster solver, more scenarios, or a cheaper evaluation.

### 2.3 Mixed precision is safe for the objective, delicate for the constraint

float32 Krylov solves settle at a residual floor of $\sim 10^{-5}$ (an order
looser than float64), yet the *objective* still agrees with the float64
reference to $\sim 10^{-4}$ relative — well inside any engineering tolerance.
The place where float32 *matters* is the **reliability gate**, which flips by a
single scenario. Guidance for the community: **mixed precision is fine for
optimization; certify feasibility/constraint quantities in high precision** (or
on a reference solver), because those are boundary statistics.

### 2.4 The accelerator advantage is regime-dependent

The batched search runs on any card, and the card that wins depends on where
the workload sits between FLOP-bound and memory-bound. Holding the grid fixed
($128\times64\times32 = 262{,}144$ cells, a $1216$-wide candidate$\times$scenario
batch) and moving only the accelerator: the A100 in float64 beats the T4 in
float32 by $3.7\times$ on archive building ($19.9$\,s vs $73.9$\,s for $64+128$
scenarios) but by only $1.38\times$ per full-archive evaluation
($93.4$\,s vs $129.1$\,s). The same pairing showed a $6.4\times$ A100 advantage
at a $17\times$-smaller grid. At the large grid each matvec streams gigabytes,
float64 doubles the traffic, and both cards wait on bandwidth and launch
latency instead of FLOPs --- so the expensive card buys almost nothing.
The transferable lesson: **measure the workload regime before renting the
accelerator.** A card's advantage is not a property of the card; it is a
property of where the problem sits on the memory curve, and the same 90-minute
budget that is deep enough on one card ($57$ evaluations, $7$ pattern-search
iterations on the A100) runs out on the other mid-contraction ($41$, $5$
iterations on the T4) --- which changes the *result*, not just the bill.
(A corollary nobody documents: check the *entitlement* before designing the
experiment --- H100 was rejected outright by the backend, and a day of design
would have been wasted on it.)

### 2.5 A cheap optimum can be a boundary artifact — quadruple the dimension it leans on

The `paperGPU` optimum looked like the best result in the chapter: 35.16 m3/d,
two active wells, test reliability 0.961. It was leaning on a wall. 34.57 of
those 35.16 m3/d sat in *one* well at y = 1.56 m --- the first cell row against
the y = 0 no-flow face, where the face confines the cone of depression. A
boundary that helps a well is not physics; it is the model's edge.

The test costs one preset. `paperGPU_big` quadruples the transverse extent
(ly 100 -> 400 m, ny 32 -> 128, dy held at 3.125 m, source and compliance
translated to y = 200), so discretization, horizon, costs and scenario regime
are unchanged and only the box moves. Result, on both cards and in both dtypes:
the search pins **all nine wells at Q_max = 200 m3/d** and reaches test
reliability **0.070** (T4 f32, 9/128, Wilson [0.037, 0.128]) and **0.102**
(A100 f64, 13/128, [0.060, 0.166]) on the 128-scenario test set, and **0.196**
[0.180, 0.214] when the same policy is re-scored on 2048 held-out scenarios ---
still a factor of five below the 0.94 gate, and 5.7x the pumping of the policy it
is testing. Reliability 0.961 -> 0.196 is not a harder optimization; it is a
different aquifer.

Four lessons:

1. **Boundary-adjacent optima need a geometric control, not a finer grid.**
   Refinement sharpened the artifact (level 3 reproduced the same face effect at
   a different scale); only widening the box dissolved it.
2. **"The search found a cheap policy" is not evidence of a policy.** The
   objective improved over no-pumping and the constraint still fails, because
   capacity --- not the search --- is the binding limit. Report which one binds.
3. **Sampling noise cannot explain a factor of ten.** float32 and float64 land on
   the same corner with overlapping Wilson bands, and their J agrees to
   2.5e-5, so the failure is structural. The dtype question never arises.
4. **A negative result is the cheapest available evidence.** One preset, two
   cards, 90 minutes each turned "35 m3/d suffices" into "200 m3/d does not",
   and it also located the feasibility edge (mean cleanup 3279-3393 d against a
   3650 d horizon). Publishing 0.961 from the box containing the face would have
   been a false positive with no defence.

Caveat stated in the thesis: the well hexagon is sized from the domain area, so
the wide box also spreads the cluster (36 m vs 22.5 m nearest-neighbour), and
the KL basis changes with the domain (15 292 modes vs 3 936). The claim is
therefore about the *box*, not about the face alone.

The level-3 comparison delivered a third lesson, and it is about the search
design rather than the hardware: **both cards returned the degenerate
$\mathbf{q}^*=\mathbf{0}$ corner.** To fit both runs into one budget the
comparison pinned $n_{starts}=1$, and the single start is the origin. A
compass pattern search started at $\mathbf{q}_0=\mathbf{0}$ sees only
step-sized candidates; a few m$^3$/d of pumping costs more than it recovers in
$\mathcal{G}$, so every iteration re-commits to zero, the step contracts, and
the optimizer *certifies do-nothing*. The true optimum sits across a barrier
no local pattern can climb from zero --- the successful runs reached it only
via nonzero starts ($q_0$ sums $\{0,225,160\}$). Two operational rules fall
out: (i) never budget-clamp $n_{starts}$ to 1 from the zero start, whatever
the eval pressure --- you pay for a run that can only certify the trivial
policy; (ii) even the degenerate point carries a dtype datum --- the T4's
float32 unpumped objective is $365\,005.12$ against the A100's float64
$365\,000.00$ ($1.4\times10^{-5}$ relative), the noise floor that is invisible
at the objective and decisive at a marginal reliability gate.

### 2.6 A gradient finds a cheaper design than the search — and a less reliable one

The 3D results were all obtained derivative-free, so the obvious next move is to
supply the derivative. It can be supplied exactly and cheaply: because the
transport operator is time-independent and affine in the well rates, one backward
sweep with its transpose yields every gradient component for about the cost of one
extra forward run, *independent of the number of wells*. Verified against central
differences to $10^{-4}$ in the cost and $10^{-3}$ in the CVaR constraint (the
upwind pattern must be frozen at the operating point to get this right; building
the stencil derivative from each well's own rate mispredicts it by up to 75%).

On the cheap grid it buys nothing: SLSQP with that exact gradient needs 46
gradients (each ~3 evaluations) to reach $f=403\,549$ while a compass reaches
$403\,424$ in 121 evaluations, both landing in the same one-well basin at
identical held-out reliability ($0.992$). On the paper grid the same comparison
goes the other way, and that is the informative case:

| paper grid | calls | wall | penalised $f$ | test $\bar J$ | test rel |
| :--- | ---: | ---: | ---: | ---: | ---: |
| compass, $M_{\text{train}}=40$ | 200 evals | 2167 s | 539 311 | 538 903 | **0.953** |
| SLSQP, $M_{\text{train}}=40$ | 15 grad | 2064 s | **449 434** | 449 705 | 0.875 |
| SLSQP, $M_{\text{train}}=128$ | 9 grad | 2780 s | 457 882 | **457 918** | 0.945 |

Matched wall clock, $17\%$ better on the objective, $4.7$ points worse where it is
measured. The gradient finds the cheap single-well basin that the compass's
$4\times12.5$\,m$^3$/d lattice cannot express; the compass finds a six-well design
that generalises. **The gradient optimises the sample's tail exactly, and at
$\alpha M=2$ the sample's tail is two fields.** A coarse search is not smarter, it
is protected by its own resolution from a constraint that forty scenarios cannot
define.

The third row is the diagnosis tested. Re-run with $\alpha M=6.4$ (six tail draws
instead of two), the same gradient lands on $25.60$\,m$^3$/d in one well for
$457\,918$ at reliability $0.945$ $[0.891,0.973]$: $15\%$ cheaper than the
compass, $0.8$ points less reliable, intervals overlapping. The $4.7$-point gap at
$M_{\text{train}}=40$ was the sample, not the method.

Four lessons, in order of how much they cost to learn:

1. **Derivative-free is not a handicap in low dimension; step granularity is.**
   The compass's failure on the paper grid is not that it lacks a gradient, it is
   that it can only offer multiples of the step it is testing and halves that step
   only after a fruitless sweep. Fixing the step schedule buys the cheap design and
   costs the evaluations an adaptive one saves — a trade, not a win.
2. **A linear surrogate fails on non-separability, not on nonlinearity.** The
   Pyomo/HiGHS LP is 8x cheaper per evaluation, within 3.4% of a 200-evaluation
   compass on the quick grid, and fails outright on the paper grid: it predicted
   zero slack for eight wells at $5$\,m$^3$/d, a step that violates in 95% of
   scenarios (CVaR $+5.57$). Pumping a little everywhere is worse than pumping a
   lot at a few — a property no one-well-at-a-time perturbation can see.
3. **The wall is the sample that defines feasibility.** At $M_{\text{train}}=40$
   and $\alpha=0.05$ the chance constraint is a maximum over two scenarios, so any
   method that descends it exactly descends two numbers. The cheap basin is
   perfectly reliable once the sample prices it (0.9604 at $M_{\text{train}}=64$,
   0.9722 at $1024$, both on 2048 held-out scenarios) — which is an argument for
   spending the budget on scenarios, not on optimiser sophistication.
4. **The constrained gradient needs a feasible seed, and the search is the best
   seed-maker.** At $\alpha M=6.4$ the unpumped CVaR is $+22.4$\,mg/L and
   constrained SLSQP started from $q=0$ *retreats* --- $4.4$, then $0.44$, then
   $0.04$\,m$^3$/d over six gradients, each ~$300$\,s --- instead of
   crossing to the feasible set (at $\alpha M=2$ it bootstrapped from zero
   without difficulty). The working recipe is therefore hybrid: compass for a
   feasible seed, adjoint to polish it. Neither half does that alone --- the
   compass cannot express the $25.6$\,m$^3$/d single-well design, and the
   gradient cannot find it from cold.

Where the adjoint does pay immediately is pricing and scale. It gives the marginal
cost of pumping at every well for one forward run: $+2.27\times10^{4}$ per
$6.25$\,m$^3$/d step on any inactive well, essentially the pumping cost alone,
which is the flatness that makes the search slow stated quantitatively. And it is
what made a paper-grid run possible at all: the whole-ensemble transpose sweep
holds $131$\,MB of fields before any solver workspace, which is why it died twice
in the allocator on an 8\,GB machine; the adjoint now walks scenarios in chunks of
eight in two passes — tail statistics over all forty scenarios first, then
frozen-weight gradients per chunk — for $154$\,MB peak and gradients unchanged to
$10^{-5}$.

---

## 3. Where this points

- **Adaptive / two-stage decisions.** A here-and-now design cannot adapt; a
  two-stage recourse formulation (re-tune rates after observing the plume)
  quantifies the *value of the stochastic solution* (VSS) and the *value of
  perfect information* (EVPI) [6]. This project implements the two-stage model
  (`stoch/recourse.py`: transport spliced at `t_obs`, physics and cost model
  shared with the one-stage path) and two solvers: progressive hedging
  (`stoch/pha.py`) and a coupled block-coordinate reference. Three facts, all
  measured at smoke scale (12x6, 4 wells, 5 scenarios, T = 730 d, observation at
  40% of the horizon): (i) with `q2 = q1` the spliced transport reproduces the
  single segment exactly (rel. difference 0, ledger ~1e-17), so segmentation
  adds no error; (ii) on the *one-stage* model PH is a parity harness - it
  converges to consensus and lands 3.5% above the direct optimum, more expensive
  because the direct point sits exactly on the constraint boundary - and by
  construction it cannot do better, since there is nothing to decompose;
  (iii) VSS = 3.3% (78 287 vs 80 948), EVPI = -0.3%, i.e. wait-and-see is not
  resolvable at this sample size. Sweeping the configuration
  (`SCRIPTS/pha_sweep.py`, table in `DOCS/pha_sweep_summary.txt`) adds two
  lessons that outlive the number. First, the value of adaptation is a property
  of the **monitoring plan**, not of the aquifer: it doubles when the observation
  moves from 20% to 40% of the horizon (2.14% -> 3.29%) and saturates there
  (3.24% at 60%), because early on the plume carries little information about
  which realization is running. Second, at M=5 the rows for alpha=0.05 and
  alpha=0.20 agree to the last digit, and that is arithmetic, not a bug: for
  `alpha*M <= 1` the empirical CVaR *is* the worst scenario (the
  Rockafellar-Uryasev weights collapse onto a single sample), so every
  `alpha <= 1/M` poses the same worst-case problem. A "95% confidence" claim on
  five or ten scenarios is therefore a statement about the worst scenario in the
  ensemble, not about a quantile - and it is the same degeneracy that defeats the
  decomposition, whose tail is one scenario wide. The open item is a decomposition that
  converges for `alpha*M < 1`, where the empirical CVaR is a single-scenario
  maximum: the frozen-weight augmented Lagrangian oscillates there (CVaR ~ +35,
  kappa escalating), which is why the reported VSS comes from the coupled
  reference. The benchmark-scale VSS remains the natural next experiment, and it
  is the quantity operators actually care about.

- **Larger samples and variance reduction.** Every overfitting failure above
  traces to $\alpha M$ being small. The fix is more scenarios or
  variance-reduced tail estimators [5]; either is a change to the *estimation*, not
  the optimizer. Our own experiment confirms the direction and its limit: quadrupling
  $M_{\text{train}}$ from 64 to 256 (αM from 3.2 to 12.8 tail draws) moves the
  one-well policy from 0.914 to 0.945 on the 128-scenario test set, but does *not*
  switch the optimizer to the robust 4-well basin, and at 2048 scenarios the two
  designs are 0.9604 and 0.9731 — overlapping intervals. More data sharpens the
  tail estimate; it did not close a reliability gap that existed.

- **A reliability gate needs a test set big enough to resolve it.** The 0.94 gate
  was checked against 128 scenarios, where a Wilson interval spans about ±5 points —
  wider than the two-point margin being tested. Re-scoring five policies on 2048
  held-out scenarios each (T4 f32 and A100 f64 in parallel, disjoint seed ranges,
  40 min per card) certified four of them and refuted the arithmetic of three
  published claims: the "fragile" one-well policy is 0.960 not 0.914, the wide-box
  capacity policy is 0.196 not 0.070, and the M=256 "lift" compares two overlapping
  intervals. Only the four-well 0.969 held (0.973). Certification is an evaluation
  pass, not a longer search: an hour of GPU per claim. The same test on the coarse
  3D presets (12, 24 and 48 test scenarios, 6 minutes of CPU) moved `full` from
  0.979 to 0.949 and `quick` from 0.958 to 0.945 — both now straddling the gate.
  The coarse grids are the *marginal* end of the ladder, not the safe end.

- **"Robust" is a claim about the objective, and it must be scored on the
  objective.** The four-well basin was called robust because a 128-scenario test
  made the one-well basin look fragile. Recompute the optimizer's own penalized
  objective f = mean J + rho_g*max(CVaR,0)^2 on 2048 held-out scenarios and the
  four-well policy is *dominated*: the M=256 one-well policy is 88k cheaper, has a
  smaller tail violation (CVaR 0.089 vs 0.103) and the same reliability to four
  places (0.9731 vs 0.9727). The inter-basin preference was never about sample
  size; it is set by the relative scale of the penalty. At rho_g = 1e6 a tail
  violation of 0.21 costs 4.4e4 against a 9.2e4 cost gap, so the reliability term
  is worth half the money it is meant to arbitrate, and the four-well basin would
  only win for rho_g >~ 2.6e6. One line of arithmetic checks whether a penalty can
  reorder anything; that line was never run.

- **The trajectory, not just the policy, is invariant to sample size.** Re-running
  the search at M_train=1024 (16x) with the same grid, wells and three starts lands
  on the same structure as at 64 and at 256: one dominant well at ~26 m3/d near the
  southern boundary plus a token well, certified 0.9722 [0.9641, 0.9785] on 2048
  held-out scenarios. What changes with M is the optimizer's estimate of its own
  cost (455 -> 459 -> 464 thousand): in-sample optimism, not a different basin. And
  the zero start, which was the sole cause of the degenerate level-3 result when it
  was the only start, is the one that finds the good basin here in twelve
  iterations — a single start is the mistake, not a zero start.

- **An artifact that cannot be re-scored is uncertified, not established — and
  re-running is cheap.** The 8000-cell `size_mid` failure reported 0.875 on 48
  test scenarios and its policy file died with its VM, so it could not go through
  the 2048-scenario test that moved three of the four coarse-grid figures. The
  fix was not a caveat but a rerun: 70 minutes of one T4, 400 evaluations, then
  two parallel CPU shards for 22 minutes. The new policy measures **0.9204**
  (1885/2048, Wilson [0.9079, 0.9314]) — nine points above its own 48-scenario
  reading, and the *upper* bound is still below 0.94. It is the one row of the 3D
  ladder whose gate is rejected with confidence, which is a stronger claim than
  the original "fails" ever was.

- **Two dtypes, one answer.** The same policies scored on float32 (T4) and float64
  (A100) agree within sampling noise on all five, with relative differences in mean
  cost at most 1.6e-4. Double precision buys fidelity in the transport solve, not a
  different optimization result — so the A100-vs-T4 timing comparisons are the only
  place dtype really matters here.

- **Verification gates as a public standard.** The project runs every result
  through explicit gates (mass balance to $10^{-9}$, reproducibility, 2D/3D
  agreement, an independent re-score). Making such gates a published, reusable
  standard — not an appendix — would raise the reproducibility bar for
  PDE-constrained stochastic optimization as a whole.

---

**Summary.** The effort's contribution to the community is less "a faster
solver" and more a set of *disciplines* for a field where the expensive part is
trust, not compute: report $\alpha M$, re-score the optimum on an independent
reference before blaming numerics, quote intervals for reliability, separate
solve-bound from search-bound regimes, and batch the search rather than the
solve. Those disciplines are what turned a confusing "the GPU found a different
answer" into a clean, generalizable result about SAA overfitting.

---

## References

1. R. T. Rockafellar and R. J.-B. Wets. *Scenarios and policy aggregation in
   optimization under uncertainty.* Mathematics of Operations Research,
   16(1):119–147, 1991. — Progressive hedging algorithm.
2. J.-P. Watson and D. L. Woodruff. *Progressive hedging innovations for a class
   of stochastic mixed-integer resource allocation problems.* Computational
   Management Science, 8(4):355–370, 2011.
3. R. T. Rockafellar and S. Uryasev. *Optimization of conditional value-at-risk.*
   Journal of Risk, 2(3):21–41, 2000. — CVaR (Rockafellar–Uryasev).
4. A. Shapiro, D. Dentcheva, and A. Ruszczyński. *Lectures on Stochastic
   Programming: Modeling and Theory.* SIAM, Philadelphia, 2009.
5. A. J. Kleywegt, A. Shapiro, and T. Homem-de-Mello. *The sample average
   approximation method for stochastic discrete optimization.* SIAM Journal on
   Optimization, 12(2):479–502, 2002.
6. J. R. Birge and F. Louveaux. *Introduction to Stochastic Programming.*
   Springer, New York, 2nd edition, 2011.
7. E. B. Wilson. *Probable inference, the law of succession, and statistical
   inference.* Journal of the American Statistical Association, 22(158):209–212,
   1927.
8. R. G. Ghanem and P. D. Spanos. *Stochastic Finite Elements: A Spectral
   Approach.* Springer-Verlag, New York, 1991.


Three lessons, in order of how much they cost to learn:

1. **Derivative-free is not a handicap in low dimension; step granularity is.**
   The compass's failure on the paper grid is not that it lacks a gradient, it is
   that it can only offer multiples of the step it is testing and halves that step
   only after a fruitless sweep. Fixing the step schedule buys the cheap design and
   costs the evaluations an adaptive one saves — a trade, not a win.
2. **A linear surrogate fails on non-separability, not on nonlinearity.** The
   Pyomo/HiGHS LP is 8x cheaper per evaluation, within 3.4% of a 200-evaluation
   compass on the quick grid, and fails outright on the paper grid: it predicted
   zero slack for eight wells at $5$\,m$^3$/d, a step that violates in 95% of
   scenarios (CVaR $+5.57$). Pumping a little everywhere is worse than pumping a
   lot at a few — a property no one-well-at-a-time perturbation can see.
3. **The wall is the sample that defines feasibility.** At $M_{\text{train}}=40$
   and $\alpha=0.05$ the chance constraint is a maximum over two scenarios, so any
   method that descends it exactly descends two numbers. The cheap basin is
   perfectly reliable once the sample prices it (0.9604 at $M_{\text{train}}=64$,
   0.9722 at $1024$, both on 2048 held-out scenarios) — which is an argument for
   spending the budget on scenarios, not on optimiser sophistication.

Where the adjoint does pay immediately is pricing and scale. It gives the marginal
cost of pumping at every well for one forward run: $+2.27\times10^{4}$ per
$6.25$\,m$^3$/d step on any inactive well, essentially the pumping cost alone,
which is the flatness that makes the search slow stated quantitatively. And it is
what made a paper-grid run possible at all: the whole-ensemble transpose sweep
holds $131$\,MB of fields before any solver workspace, which is why it died twice
in the allocator on an 8\,GB machine; the adjoint now walks scenarios in chunks of
eight in two passes — tail statistics over all forty scenarios first, then
frozen-weight gradients per chunk — for $154$\,MB peak and gradients unchanged to
$10^{-5}$.

---

## 3. Where this points

- **Adaptive / two-stage decisions.** A here-and-now design cannot adapt; a
  two-stage recourse formulation (re-tune rates after observing the plume)
  quantifies the *value of the stochastic solution* (VSS) and the *value of
  perfect information* (EVPI) [6]. This project implements the two-stage model
  (`stoch/recourse.py`: transport spliced at `t_obs`, physics and cost model
  shared with the one-stage path) and two solvers: progressive hedging
  (`stoch/pha.py`) and a coupled block-coordinate reference. Three facts, all
  measured at smoke scale (12x6, 4 wells, 5 scenarios, T = 730 d, observation at
  40% of the horizon): (i) with `q2 = q1` the spliced transport reproduces the
  single segment exactly (rel. difference 0, ledger ~1e-17), so segmentation
  adds no error; (ii) on the *one-stage* model PH is a parity harness - it
  converges to consensus and lands 3.5% above the direct optimum, more expensive
  because the direct point sits exactly on the constraint boundary - and by
  construction it cannot do better, since there is nothing to decompose;
  (iii) VSS = 3.3% (78 287 vs 80 948), EVPI = -0.3%, i.e. wait-and-see is not
  resolvable at this sample size. Sweeping the configuration
  (`SCRIPTS/pha_sweep.py`, table in `DOCS/pha_sweep_summary.txt`) adds two
  lessons that outlive the number. First, the value of adaptation is a property
  of the **monitoring plan**, not of the aquifer: it doubles when the observation
  moves from 20% to 40% of the horizon (2.14% -> 3.29%) and saturates there
  (3.24% at 60%), because early on the plume carries little information about
  which realization is running. Second, at M=5 the rows for alpha=0.05 and
  alpha=0.20 agree to the last digit, and that is arithmetic, not a bug: for
  `alpha*M <= 1` the empirical CVaR *is* the worst scenario (the
  Rockafellar-Uryasev weights collapse onto a single sample), so every
  `alpha <= 1/M` poses the same worst-case problem. A "95% confidence" claim on
  five or ten scenarios is therefore a statement about the worst scenario in the
  ensemble, not about a quantile - and it is the same degeneracy that defeats the
  decomposition, whose tail is one scenario wide. The open item is a decomposition that
  converges for `alpha*M < 1`, where the empirical CVaR is a single-scenario
  maximum: the frozen-weight augmented Lagrangian oscillates there (CVaR ~ +35,
  kappa escalating), which is why the reported VSS comes from the coupled
  reference. The benchmark-scale VSS remains the natural next experiment, and it
  is the quantity operators actually care about.

- **Larger samples and variance reduction.** Every overfitting failure above
  traces to $\alpha M$ being small. The fix is more scenarios or
  variance-reduced tail estimators [5]; either is a change to the *estimation*, not
  the optimizer. Our own experiment confirms the direction and its limit: quadrupling
  $M_{\text{train}}$ from 64 to 256 (αM from 3.2 to 12.8 tail draws) moves the
  one-well policy from 0.914 to 0.945 on the 128-scenario test set, but does *not*
  switch the optimizer to the robust 4-well basin, and at 2048 scenarios the two
  designs are 0.9604 and 0.9731 — overlapping intervals. More data sharpens the
  tail estimate; it did not close a reliability gap that existed.

- **A reliability gate needs a test set big enough to resolve it.** The 0.94 gate
  was checked against 128 scenarios, where a Wilson interval spans about ±5 points —
  wider than the two-point margin being tested. Re-scoring five policies on 2048
  held-out scenarios each (T4 f32 and A100 f64 in parallel, disjoint seed ranges,
  40 min per card) certified four of them and refuted the arithmetic of three
  published claims: the "fragile" one-well policy is 0.960 not 0.914, the wide-box
  capacity policy is 0.196 not 0.070, and the M=256 "lift" compares two overlapping
  intervals. Only the four-well 0.969 held (0.973). Certification is an evaluation
  pass, not a longer search: an hour of GPU per claim. The same test on the coarse
  3D presets (12, 24 and 48 test scenarios, 6 minutes of CPU) moved `full` from
  0.979 to 0.949 and `quick` from 0.958 to 0.945 — both now straddling the gate.
  The coarse grids are the *marginal* end of the ladder, not the safe end.

- **"Robust" is a claim about the objective, and it must be scored on the
  objective.** The four-well basin was called robust because a 128-scenario test
  made the one-well basin look fragile. Recompute the optimizer's own penalized
  objective f = mean J + rho_g*max(CVaR,0)^2 on 2048 held-out scenarios and the
  four-well policy is *dominated*: the M=256 one-well policy is 88k cheaper, has a
  smaller tail violation (CVaR 0.089 vs 0.103) and the same reliability to four
  places (0.9731 vs 0.9727). The inter-basin preference was never about sample
  size; it is set by the relative scale of the penalty. At rho_g = 1e6 a tail
  violation of 0.21 costs 4.4e4 against a 9.2e4 cost gap, so the reliability term
  is worth half the money it is meant to arbitrate, and the four-well basin would
  only win for rho_g >~ 2.6e6. One line of arithmetic checks whether a penalty can
  reorder anything; that line was never run.

- **The trajectory, not just the policy, is invariant to sample size.** Re-running
  the search at M_train=1024 (16x) with the same grid, wells and three starts lands
  on the same structure as at 64 and at 256: one dominant well at ~26 m3/d near the
  southern boundary plus a token well, certified 0.9722 [0.9641, 0.9785] on 2048
  held-out scenarios. What changes with M is the optimizer's estimate of its own
  cost (455 -> 459 -> 464 thousand): in-sample optimism, not a different basin. And
  the zero start, which was the sole cause of the degenerate level-3 result when it
  was the only start, is the one that finds the good basin here in twelve
  iterations — a single start is the mistake, not a zero start.

- **An artifact that cannot be re-scored is uncertified, not established — and
  re-running is cheap.** The 8000-cell `size_mid` failure reported 0.875 on 48
  test scenarios and its policy file died with its VM, so it could not go through
  the 2048-scenario test that moved three of the four coarse-grid figures. The
  fix was not a caveat but a rerun: 70 minutes of one T4, 400 evaluations, then
  two parallel CPU shards for 22 minutes. The new policy measures **0.9204**
  (1885/2048, Wilson [0.9079, 0.9314]) — nine points above its own 48-scenario
  reading, and the *upper* bound is still below 0.94. It is the one row of the 3D
  ladder whose gate is rejected with confidence, which is a stronger claim than
  the original "fails" ever was.

- **Two dtypes, one answer.** The same policies scored on float32 (T4) and float64
  (A100) agree within sampling noise on all five, with relative differences in mean
  cost at most 1.6e-4. Double precision buys fidelity in the transport solve, not a
  different optimization result — so the A100-vs-T4 timing comparisons are the only
  place dtype really matters here.

- **Verification gates as a public standard.** The project runs every result
  through explicit gates (mass balance to $10^{-9}$, reproducibility, 2D/3D
  agreement, an independent re-score). Making such gates a published, reusable
  standard — not an appendix — would raise the reproducibility bar for
  PDE-constrained stochastic optimization as a whole.

---

**Summary.** The effort's contribution to the community is less "a faster
solver" and more a set of *disciplines* for a field where the expensive part is
trust, not compute: report $\alpha M$, re-score the optimum on an independent
reference before blaming numerics, quote intervals for reliability, separate
solve-bound from search-bound regimes, and batch the search rather than the
solve. Those disciplines are what turned a confusing "the GPU found a different
answer" into a clean, generalizable result about SAA overfitting.

---

## References

1. R. T. Rockafellar and R. J.-B. Wets. *Scenarios and policy aggregation in
   optimization under uncertainty.* Mathematics of Operations Research,
   16(1):119–147, 1991. — Progressive hedging algorithm.
2. J.-P. Watson and D. L. Woodruff. *Progressive hedging innovations for a class
   of stochastic mixed-integer resource allocation problems.* Computational
   Management Science, 8(4):355–370, 2011.
3. R. T. Rockafellar and S. Uryasev. *Optimization of conditional value-at-risk.*
   Journal of Risk, 2(3):21–41, 2000. — CVaR (Rockafellar–Uryasev).
4. A. Shapiro, D. Dentcheva, and A. Ruszczyński. *Lectures on Stochastic
   Programming: Modeling and Theory.* SIAM, Philadelphia, 2009.
5. A. J. Kleywegt, A. Shapiro, and T. Homem-de-Mello. *The sample average
   approximation method for stochastic discrete optimization.* SIAM Journal on
   Optimization, 12(2):479–502, 2002.
6. J. R. Birge and F. Louveaux. *Introduction to Stochastic Programming.*
   Springer, New York, 2nd edition, 2011.
7. E. B. Wilson. *Probable inference, the law of succession, and statistical
   inference.* Journal of the American Statistical Association, 22(158):209–212,
   1927.
8. R. G. Ghanem and P. D. Spanos. *Stochastic Finite Elements: A Spectral
   Approach.* Springer-Verlag, New York, 1991.
