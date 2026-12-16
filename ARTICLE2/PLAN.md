# ARTICLE2/PLAN.md — Stochastic Chance-Constrained Pump-and-Treat Remediation with Physics-Informed Neural Networks

**Status:** first full draft built (2026-12-15): 40-page PDF, 5 parts + appendix,
0 undefined references/citations, 0 overfull boxes over 10 pt. See `README.md`,
`EVIDENCE.md`, `SOURCE_MAP.md`.
**Working title:** *Physics-Informed Stochastic Optimization of Pump-and-Treat
Groundwater Remediation: Formulation, Verified Simplifications and Certified
Policies*
**Author:** S. Lucero
**Form:** one self-contained article in classical PhD-chapter style, five numbered
parts, self-contained bibliography.
**Length target:** ~11,000 words main text, 32–38 pages, 12 figures, 10 tables,
2 algorithm boxes, 1 appendix (optional).

**One-sentence thesis.** A chance-constrained pump-and-treat design is only as
defensible as the evidence that produced it: we state the stochastic
PDE-constrained program, verify every approximation against an explicit gate,
and certify on fresh held-out scenarios the cheapest compliant policy found
(107.11 m³/d, reliability 0.9844 [0.9780, 0.9889] on n = 2048), while showing
that the PINN path is verified in 1-D and its operator-learning extension fails
its 2-D gate.

---

## 1. Editorial brief

### 1.1 Style: what "classical PhD style" means here

- Five numbered parts exactly as requested: (1) hydrological problem, PDEs and
  optimisation criteria; (2) solution approaches and relevant simplifications;
  (3) stochastic solver approach using PINNs; (4) simulation plots and results;
  (5) conclusions and references.
- Formal monograph voice: numbered sections/subsections, numbered equations,
  explicit *Assumption*, *Definition* and *Problem* statements, a standing
  notation paragraph, algorithm boxes (`Algorithm 1`), propositions only where
  they carry a real fact (e.g. the residual floor of the hard-BC ansatz, the
  Wilson interval definition).
- No separate introduction or literature-review chapter. Motivation opens §1;
  related work is folded into §2.1 (model hierarchy) and §2.5 (solution
  approaches), where it does work. This keeps the requested five-part shape.
- Results are tables and figures with a source line under every float, in the
  house style already used in `TEX/` and `SLIDES/`.
- No AI-collaboration narrative: that is `ARTICLE/` ("Reusable by
  Construction"). This article is the scientific/methodological paper.

### 1.2 Audience and venues

Computational hydrogeology, stochastic optimisation, scientific machine
learning. Candidate venues: *Advances in Water Resources*, *Journal of
Contaminant Hydrology*, *Water Resources Research*, *Computational Geosciences*
(the article is venue-neutral; only §3/§4 balance changes with the venue).

### 1.3 One claim per part

| Part | Claim the article must earn |
|---|---|
| §1 | The remediation problem is a well-posed, non-vacuous chance-constrained PDE optimisation problem, and the compliance geometry (the 4×3 lattice) is part of the problem statement, not a detail. |
| §2 | The finite-volume simplification, the KL truncation, the well regularisation and the SAA/CVaR reformulation are each defensible simplifications with a stated cost, and every one sits behind a verification gate. |
| §3 | The PINN-based stochastic solver is stated completely (loss, hard BCs, sampling, risk measure, differentiation path) and its measured status is reported: 1-D verified (median 1.61e-2); 2-D spectral FNO failed (flat 4.10 / 0.198 / 15.7×; conditioned 0.443-0.502 / 0.068-0.089 / ~25×), while a delta-baseline pointwise record surrogate passes the configured O3 (0.0246 / 0.0161 / 131.7×) with the q=0-dominated field norm, coarse compliance rows, and excluded calibration-cost caveats stated. |
| §4 | The certified numbers: cheapest certifiably compliant 2001 design 107.11 m³/d at 0.9844; every rung up to 180 m³/d rejectable; the archive-size curve is non-monotone; the replica certifies 0.9873; the policy survives ten prior shifts at the 0.90 floor. |
| §5 | What is established, what is not, and the precise programme a PINN 3-D solver must pass before its policies could be certified. |

### 1.4 Honesty rule (non-negotiable)

The repository's certified 3-D results were produced by the **finite-volume**
solver with SAA + CVaR. The PINN path is a verified **1-D** primitive
(`SCRIPTS/solve_1d_pinn.py`) and a failed **2-D** operator gate
(`DOCS/surrogate.md`, stage O-5). Therefore §3 is written as *the PINN-based
stochastic solver approach and its measured admissibility*, not as a claim that
PINNs produced the 3-D certificate. Every paragraph that could be read as the
latter carries the status matrix of §3.4. If a fully PINN-produced 3-D result
is wanted, that is a new, pre-registered, gated Colab campaign (see §11, open
decision D1), not a writing task.

Second honesty rule (inherited): no number without a row in `EVIDENCE.md`
naming artifact, seed count and source `DOCS/` file. Negative results are
reported, not omitted (FNO gate failure, level-3 twin withdrawal, level-3
zero-start degeneracy, small-sample optimism).

---

## 2. Structure at a glance

| Part | Title | Words | Pages | Figures | Tables |
|---|---|---:|---:|---:|---:|
| — | Abstract, keywords, notation | 400 | 1.5 | — | — |
| 1 | The hydrological problem: governing PDEs and optimisation criteria | 2,300 | 7 | 2 | 1 |
| 2 | Solution approaches and relevant simplifications | 2,500 | 8 | 3 | 3 |
| 3 | Stochastic solver approach using PINNs | 2,400 | 8 | 2 | 2 |
| 4 | Simulation plots and results | 2,800 | 10 | 5 | 4 |
| 5 | Conclusions and references | 1,000 + bib | 4 | — | — |
| A | Appendix: gates, seed bands, reproducibility commands | 800 | 3 | — | 2 |

---

## 3. Detailed outline

### Part 1 — The hydrological problem: governing PDEs and optimisation criteria

**Job:** make the reader accept the physical and mathematical problem before
any algorithm appears. Ends with the boxed stochastic program and the statistical
definition of a valid answer.

- **1.1 Physical setting and geometry.** Confined, constant-density, saturated
  aquifer; 3-D box Ω = (0,200)×(0,100)×(0,20) m; reference grid 64×32×16
  (dx = 3.125 m, dz = 1.25 m), thesis paper grid 32×16×8, 2-D benchmark
  200×120 m on 160×96 cells. Porosity φ = 0.3, conductivity log-normal
  (k0 = 10 m/d, σ = 0.5, K_v/K_h = 0.1), regional gradient 0.001. Source at
  (30, 50, 10) m, q_s = 10 m³/d, C₀ = 100 mg/L for 365 d. Nine screened wells
  (z = 7–13 m) at x = 64.44–133.56 m, y = 27.84/51.78/75.72 m. The "2001"
  scenario: 5-year unpumped spin-up (50 steps of 36.5 d), source removed at
  t = 0, then the 3650 d remediation horizon. *(State clearly that "2001" is a
  codename for "let a plume expand for years, then try to remove it", not a
  published benchmark.)*
- **1.2 Flow model.** Storage-and-flow equation with extraction wells
  (eq:flow), Darcy flux and pore velocity (eq:darcy), boundary conditions,
  steady-state reduction, linear superposition in q: h = h⁽⁰⁾ + Σ q_i h⁽ⁱ⁾,
  v = v⁽⁰⁾ + Σ q_i v⁽ⁱ⁾ (eq:superposition, eq:vsuper); regularised well kernel
  δ_ε (ε = 1.5 cells) and screened interval; drawdown constraint H.
- **1.3 Transport model.** Advection–dispersion–reaction equation (eq:transport)
  with R, λ; dispersion tensor (eq:D2, α_L = 5 m, α_TH = 0.5 m,
  α_TV = 0.05 m); boundary and initial conditions (eq:transportbc); the
  conservative baseline used in the thesis (R = 1, λ = 0); the mass-balance
  identity (eq:massbalance) as the primary solver diagnostic; why the well sink
  must be consistent in conservative form.
- **1.4 Observation, compliance and chance constraints.** The violation index
  G(q,ω) = max over the compliance set and the last-fifth window
  [0.8T, T] of (C − C_reg), C_reg = 1 mg/L (eq:G); cleanup time τ_c
  (eq:cleanuptime); drawdown violation H (eq:H); chance constraints
  P(G ≤ 0) ≥ 1 − α with α = 0.05 and P(H ≥ 0) ≥ 1 − α_h (eq:chance,
  α_h = 0.01, h_min = −10 m). **The compliance-lattice lesson**: on the
  level-3 grid the unpumped plume peaks near x = 87.5 m and the original
  single monitor at x = 185 m reads exactly zero, so q = 0 complied; fix
  COMPLIANCE_2001 = 4×3 lattice over x ∈ [45, 100] m, y ∈ [10, 90] m,
  z = 10 m. State as a proposition-like observation: a chance constraint is
  only as meaningful as the locations it is evaluated at.
- **1.5 Cost functional and the stochastic program.** J = J_pump + J_treat +
  J_res + J_time (eq:cost, eq:Jpump, eq:Jtreat, eq:Jres, eq:Jtime); baseline
  weights c_e = c_w = c_m = c_τ = 1, c_fail = 10 (verify against the spec
  before printing); admissible set Q_ad = {0 ≤ q_i ≤ 50 m³/d,
  Σ q_i ≤ 200 m³/d}; reduced-space vs full-space statement of the state
  constraint; the boxed stochastic program (eq:stochprogram); risk-averse
  variant CVaR_α (Rockafellar–Uryasev variational form) and the smooth squared
  hinge penalty ρ_g max(CVaR_G, 0)², ρ_g = 10⁶, actually minimised.
- **1.6 What counts as an answer.** Reliability, Wilson 95% interval, the
  distinguishability rule (an interval that clears the gate certifies; one that
  straddles does not; Wilson-upper below the gate rejects with confidence); the
  fresh disjoint seed bands (train 1000+, 9000+, 12000+, 13000+, 14000+; test
  500000+, 700000+, 800000+, 810000+, 820000+; certification 600000+; 2001
  bands 604096–636415, next free 636416); the
  three-tier evidence vocabulary (single / multi-seed / certified).
- **1.7 Notation table** (one compact table).

Tables/figures: `tab:notation`; fig 1.1 geometry + wells + compliance lattice
(adapt `TEX/figs/well_layout_3d.png` or `t2001_*_well_layout.png`);
fig 1.2 the 2001 plume at t = 0 / the compliance lattice (from
`out3d_colab/run_2001_m256_b1/movies/fields.npz` or the existing
`FIGURES/fig2_field_layout.png`).

### Part 2 — Solution approaches and relevant simplifications

**Job:** justify the numerical hierarchy and list every simplification with
its cost; show that alternatives were considered and why the chosen ones won.
This is where the literature belongs (Ogata–Banks, Bear, Zheng & Bennett,
Gorelick, Wagner, Mayer et al., Raissi et al., Li et al., Rockafellar &
Uryasev, Shapiro et al., Kleywegt et al., Birge & Louveaux, Nocedal & Wright,
Conn et al., Audet & Dennis, Hansen).

- **2.1 Model hierarchy and the verification-first strategy.** 1-D ADE sandbox
  (Ogata–Banks analytic reference) → 2-D FV benchmark → 3-D paper/paperGPU →
  level-2/3 boxes. Each level exists to validate the next; a level is accepted
  only by gates, never by "looks right". Include the 1-D dimensionless ADE and
  the Ogata–Banks solution (eq:ade_nd, eq:ogata_nd) as the analytic anchor.
- **2.2 Forward discretisation.** Cell-centred finite volumes, seven-point
  stencil, harmonic face conductivities; steady Darcy flow with Dirichlet heads
  on the x faces and no-flow y/z faces; implicit-Euler transport, first-order
  upwind advection, frozen diagonal dispersion tensor; regularised Gaussian
  well kernel (screened interval via narrow eps_z); linear solve (sparse
  LU on small grids, Krylov/BiCGSTAB on large grids); 100 steps of 36.5 d,
  50-step spin-up for 2001; mass-balance residual as the O0 gate.
- **2.3 Stochastic inputs.** Log-normal K, Karhunen–Loève expansion
  (eq:KL), n_KL = 3936 (cap 4096; 95% variance at 1529 modes on the 160×96 2-D
  grid), random source strength/location, leak duration, correlation lengths
  (20/20/6 m), hydraulic gradient, conductivity, heterogeneity σ; Gaussian
  prior; scenario archives with M_train ∈ {64, 128, 256, 1024} and held-out
  test/certification draws.
- **2.4 Simplifications: table with a cost column.** One table, rows:
  (i) conservative solute R = 1, λ = 0; (ii) saturated single-phase flow,
  constant density; (iii) quasi-steady flow per scenario, rate vector q
  constant in time (here-and-now); (iv) Fickian dispersion with frozen diagonal
  tensor; (v) log-normal K truncated at n_KL; (vi) regularised well kernel
  width ε = 1.5 cells; (vii) compliance checked at the 12 point lattice, not
  everywhere; (viii) no boundary-condition uncertainty; (ix) single aquifer
  geometry/prior family. For each: what it buys, what it excludes, and the
  measured consequence where one exists (e.g. level-3 zero-start degeneracy;
  non-separable compliance response on the paper grid; the 2001 geometry fix).
- **2.5 Solution approaches and why simplified.** Survey and selection:
  full stochastic program vs SAA; exact MIQP chance reformulation, CVaR
  linearisation, smooth sigmoid approximation and the hinge penalty actually
  used; optimisation algorithms: (a) pattern/compass search with trust-region
  step halving (the operational choice — derivative-free, noise-tolerant),
  (b) pyomo LP-over-sensitivities + trust-region polish (24 evals on the quick
  grid, within 3.4 % of a 200-eval compass run, 126/128 held-out, but
  **fails** on the paper grid: compliance is not separable in pumping pattern,
  four wells at 12.5 m³/d pass while eight wells at 5 m³/d fail, first
  trust-region step predicted compliant yet violated in 95% of training
  scenarios, CVaR +5.57 mg/L), (c) SLSQP over the exact discrete-adjoint
  gradient (verified against finite differences, ≤1e-4; not used in the
  certified 3-D search), (d) PHA/decomposition and metaheuristics (surveyed,
  not adopted). Why the paper's answer was sought with a derivative-free
  method, and what that implies about the wall-clock cost.
- **2.6 Verification and acceptance gates O0–O7.** Gate table: O0
  deterministic forward regression; O1 adjoint vs finite differences
  (rel err ≤ 1e-4); O2 SAA convergence; O3 surrogate vs FV on held-out (field
  rel L2 ≤ 5 %, cost error ≤ 2 %, cleanup-time error ≤ 5 %); O4 out-of-sample
  optimality; O5 robustness under distribution shift; O6 speedup ≥ 100×;
  O7 reproducibility. Rule: solved requires O0–O4 and O7; a
  production/reporting claim requires O5–O6. State the compute regime that
  shaped the choices (T4 16 GB, batch-chunk/flow-chunk, no heavy local runs;
  one reference solver `full3D_colab_run.py`).
- **2.7 Reproducibility contract.** One solver, run manifests
  (`run_config.json`, `policy.json`, `metrics.json`), disjoint seed bands, one
  machine-readable certification record (`DOCS/certification*.txt`).

Figures: `FIGURES/fig1_1d_verification.png` or
`TEX/figs/slices1d_*.png` (hierarchy anchor);
`TEX/figs/opt_paths.png` (approach comparison); `TEX/figs/big_well_layout.png`
or `TEX/figs/well_layout_3d.png` (discretisation/wells).
Tables: `tab:simplifications`, `tab:gates`, `tab:presets`.

### Part 3 — Stochastic solver approach using PINNs

**Job:** present the PINN-based stochastic solver completely and honestly: the
PINN primitive, how it is embedded in SAA/CVaR, what the differentiation path
is, and what has and has not passed its gate.

- **3.1 The stochastic solver loop.** Formal algorithm: (1) draw an archive of
  M scenarios from the prior (KL truncation, sources, hydrogeology);
  (2) solve the forward model for candidate q in each scenario; (3) evaluate
  J, G, τ_c, H and the risk measure; (4) minimise the SAA + hinge objective in
  q; (5) score the returned policy on a fresh, disjoint test set and certify
  on a further disjoint band with a Wilson interval. Distinguish the training
  archive, the test archive and the certification band. State the Monte Carlo
  error (O(M^{-1/2})) and why SAA is the practical route for a nonsmooth
  chance constraint.
- **3.2 The PINN primitive.** 1-D ADE as the verified primitive: MLP with tanh
  hidden layers and sigmoid output; PDE residual (eq:residual); composite loss
  λ_PDE L_PDE + λ_IC L_IC + λ_BC L_BC + λ_data L_data (eq:loss);
  non-dimensionalisation (ξ, τ, Pe); soft vs hard boundary conditions; the
  hard-BC ansatz u_θ = (1−ξ)s(τ) + ξ(1−ξ)s(τ) NN_θ(ξ,τ), s(τ) = 1−e^{−τ/ε},
  ε = 1e-3 (eq:hardbc); Proposition: structural residual floor
  max|R_θ| ≳ 1/ε independent of weights (eq:residual_floor), so pointwise
  residual maxima are not a training diagnostic — band-limited metrics are.
  Training: Adam 10⁴–2×10⁴ steps with resampled collocation + L-BFGS polish.
  Verification metric (eq:metric) and the corner-excluded interior metric
  (eq:metric_int); median-over-seeds reporting policy.
- **3.3 Embedding the PINN in the stochastic program.** Formal statement of
  the PINN-SAA-CVaR objective:
  min_q F̂_M(q) = (1/M)Σ_m J(q, ω_m) + ρ_g max(CVaR_α^M(G(q,·)), 0)²
  + ρ_h max(CVaR_αh^M(H(q,·)), 0)²,
  with the CVaR variational form and the hinge smoothness caveat; two roles a
  PINN can play: (a) per-scenario solver with shared parameters taking the
  realised field/parameters as input (parametric PINN); (b) operator surrogate
  (FNO) replacing the transport map entirely. State the gradient path: exact
  discrete adjoint of the FV reference (O1), versus autodiff through the
  network loss (the tangent/adjoint of a trained network), versus
  derivative-free pattern search on the noisy penalised objective. State the
  three requirements a PINN must meet to substitute the FV inside the loop:
  accuracy on the cost-relevant functionals (not just the field), consistency
  of J/G/τ with the exact recorder (the 71 % treatment-term and 60 %
  residual-term bugs found by the exact-record test are the motivating
  example), and the speedup gate O6 (100× implies the forward model must cost
  ≥ 1.32 s/sample against a 13 ms surrogate call; the 3-D boxes at
  93–129 s per 64-scenario archive are the regime where this can clear, the
  2-D 0.15 s solve cannot).
- **3.4 Measured status (the honesty subsection).** What is measured:
  1-D PINN median full-grid rel-L2 1.61e-2 (IQR 2.18e-2, min 1.17e-2, max
  8.14e-2, 7.0× spread, five seeds; interior median 1.42e-2, 12.3× spread);
  1-D FNO with coordinate channels 1.99e-2 median at 120 epochs (best 1.46e-2
  at 250 epochs), the original FNO 0.973 (constant-input failure);
  complexity: 1-D sandbox only. 2-D surrogate gate: the spectral FNO failed
  (flat 4.10 / 0.198 / 15.7×; conditioned 0.443-0.502 / 0.068-0.089 / ~25×;
  conditioned SAA policy sum q=56.42, FV J 570924, rel 1.000, 13.4% gap), but
  the delta-baseline pointwise record surrogate passes the configured O3:
  field 0.0246, cost 0.0161, cleanup/compliance 0.000, head 0.021 m,
  speedup 131.7× (0.69 ms vs 91.32 ms). Caveats: global field norm is
  99.9635% q=0 energy (q=0-only 0.0141, pumped-only 1.052); compliance p=0.9630
  on 6/162 violating samples; speed excludes 90.5 ms/scenario q=0 calibration
  (amortised ~57× at N=100, ~117× at N=1000). Trust-region/active-learning
  helpers implemented and tested; no fresh record-surrogate policy reported.
  3-D: certified policies from FV; no 3-D PINN result exists. Include the
  status matrix (table: method × dimension × gate result × verdict).
- **3.5 Computational budget.** Batching the compass sweep: 18 candidates
  evaluated in one batched solve, 47× over NumPy at 80×40 float32 on a T4;
  compiled Krylov 2.2–2.8× at 160×96 on an A100; float32 vs float64 runs
  428,592 vs 433,945 (1.2 % apart) in 1.67 h vs 4.14 h; level-3 archive cost
  73.9 s (T4) vs 19.9 s (A100 float64), total wall 9170.8 vs 8193.5 s — the
  binding constraint at 262,144 cells is memory bandwidth, not solver choice.
  Also state the Colab/no-local-simulation constraint and the reproducibility
  implication (pinned commit, drivers).

Figures: a new TikZ flow diagram of the PINN-stochastic-solver loop (the one
new drawing); reuse `TEX/figs/t2001_replica_search.png` or a new diagnostic
panel if needed. Tables: `tab:pinn-status`, `tab:gates-pinn`.

### Part 4 — Simulation plots and results

**Job:** the empirical chapter. Every number traceable to `DOCS/`; every
figure captioned with its source artifact; negative results included.

- **4.1 1-D PINN/FNO verification.** Figures from
  `FIGURES/fig1_1d_verification.png` (or `TEX/figs/slices1d_*.png`), the
  five-seed table (from `TEX/formulation.tex`),
  hard-BC vs soft-BC, residual floor, Ogata–Banks profiles; the FNO
  constant-output failure and coordinate-channel fix.
- **4.2 2-D benchmark.** Certified two policies float32 428,592 vs float64
  433,945 (1.2 % apart, different well sets), 400-scenario certificate 0.978
  [0.958, 0.988] (matched to the accepted policy) and the overfit 16-scenario
  policy 1.000 in-run → 0.912 [0.881, 0.936] out of sample; CVaR tail across
  three disjoint 400-scenario draws +0.616/+0.254/+0.334 (SE 0.21–0.47) vs
  in-sample +0.005; what transports (reliability yes, tail no).
  Figures: `FIGURES/fig3_plume.png` (+3b), `fig4_convergence.png`,
  `fig5_chance.png`, `fig6_certificate.png`, `fig8_tail_spread.png`,
  `fig7_compute.png`.
- **4.3 3-D solver verification and baseline preset.** Paper preset:
  32×16×8, q* = [12.5×4, 0×5], test cost 547,665.31, reliability 0.96875,
  cleanup 110.6 d, mass balance ≈1e-15, identical on three machines; gates
  O0–O7 table; dtype parity (dJ 1e-5…1e-4 across T4 float32 vs A100 float64);
  the size_mid 8000-cell 6-well policy 34.45 m³/d re-scored 0.9204
  [0.9079, 0.9314] (first REJECTED with confidence); the level-3 architecture
  cost table (T4 vs A100); the big box 0.1963.
- **4.4 The 2001 remediation problem and the capacity ladder.**
  - Problem restated briefly (5-year spin-up, 4×3 lattice).
  - Capacity ladder table (all n = 2048 except 180/200 at n = 5120; pooled
    across a100@608192 and t4@604096/605120/606144): 76.17 → 0.8975
    [0.8836,0.9099] REJECTED (J 644,960); 85.94 → 0.8911 [0.8769,0.9039]
    REJECTED (680,565); 90.00 → 0.7197 [0.6999,0.7388] REJECTED (695,732);
    **107.11 → 0.9844 [0.9780,0.9889] EXCLUDES (757,597)**; 112.50 → 0.7979
    (777,722); 135.00 → 0.8711 (859,732); 137.50 replica → 0.9873
    [0.9815,0.9913] (868,470); 180.00 → 0.9252 [0.9177,0.9321] (1,023,812);
    200.00 → 0.9463 [0.9398,0.9521] straddles (1,096,735).
  - Adjacent-rung pooled two-proportion tests: only 76.17 → 85.94 fails to
    separate (p = 0.509); every other adjacent pair separates (p from
    1.35e-05 to 1e-125).
  - Archive-size ladder 64/128/256 → 0.8975/0.8911/0.9844, non-monotone;
    discriminating variable is train CVaR at the stopping point, not M; the
    m_train = 256 run detail (3 starts, 203 evals/start, 29.45 s/eval, q*
    four wells, J_train 757,528 vs test 757,534).
  - Replica: 1 start, 140 evals, 137.50 m³/d, f* 881,305 (mean J 868,594;
    +14 % over the 3-start certificate, +28 % water), certified 0.9873
    (2022/2048) on fresh 614400–616447; landed on pre-registered row 2 of
    `DOCS/2001_replica.md` (reliability reproduces, cost does not; hinge
    diagnostic has no positive predictive value, negative use only);
    objective decomposition check J_train 868,594 = 501,875 + 363,843 +
    824 + 2,052 and hinge 12,711.7 = 1.44 % of f*; interior optimum (last
    accepted move cuts 143.75 → 137.5 m³/d while best J improves
    892,401 → 881,305).
  - Search diagnostics and plume: replica figures
    `TEX/figs/t2001_replica_search.png` and `t2001_replica_plume.png`
    (box peak 25.5 → 4.5 mg/L, 986 d below gate, final peak 40.5 → 0.067,
    3008× less final mass, caveat untreated box mean also decays to 3.35).
  - Figures: `TEX/figs/t2001_capacity_ladder.png`,
    `t2001_replica_search.png`, `t2001_replica_plume.png`; optionally the
    plume contact sheet.
- **4.5 Robustness under prior shift (O-6).** Ten one-knob shifts, q held
  fixed, floor 0.90, cost degradation ≤ 20 %; table + bar figure
  (`SLIDES/figs/shift_bars.png` or regenerate in article style); the three
  hard shifts refilled at n = 2048: gradient −50 % 0.9287 [0.9167,0.9391],
  conductivity −30 % 0.9307 [0.9188,0.9409], heterogeneity +30 % 0.9448
  [0.9341,0.9539]; hydraulic knobs cost ~5.5 points; source shifts move cost
  (±14.4/14.5 %) by design; the 0.94 compliance gate is stricter than the 0.90
  robustness floor, so the policy is robust but not certified under hydraulic
  shifts.
- **4.6 Negative and withdrawn results (short subsection).** Spectral FNO
  stage O-5 failed (flat 4.10 / 0.198 / 15.7×; conditioned 0.443-0.502 /
  0.068-0.089 / ~25×); the later delta-record surrogate passes the configured
  gate but with q=0-dominated field norm, coarse compliance rows and excluded
  calibration cost; level-3 2001 twin withdrawn as infrastructure
  failure (six launches, zero artifacts); the level-3 zero-start degeneracy;
  small-sample
  optimism (e.g. size_mid 0.833 on 48 draws vs 0.920 on 128, final 0.9204 on
  2048; smoke q* = 0 "certified" at n = 2048 because 1/2048 fails, which is a
  plumbing check not a science result); what the simulations do not establish.
- **4.7 If new plots are needed:** one clean plume snapshot at the 2001
  compliance lattice, one capacity-ladder-with-tests figure, one architecture
  cost table; everything else exists and is regenerated from artifacts.

Tables planned: `tab:1d-pinn`, `tab:2d-cert`, `tab:3d-paper`, `tab:2001-ladder`,
`tab:2001-mtrain`, `tab:o6-shifts`, `tab:o5-gate`, `tab:negative`.
Figures planned: fig 1.1 geometry, 1.2 plume/2001, 2.1 hierarchy/opt paths,
2.2 well layout, 3.1 solver loop, 3.2 PINN vs reference, 4.1 2-D plume,
4.2 convergence, 4.3 chance/certificate, 4.4 compute, 4.5 capacity ladder,
4.6 replica search, 4.7 replica plume, 4.8 tail spread, 4.9 shift bars.

### Part 5 — Conclusions and references

- **5.1 What is established** (numbered, each with its number): (i) the
  stochastic chance-constrained problem with the 4×3 lattice is well posed and
  feasible; (ii) the cheapest certifiably compliant 2001 design found is
  107.11 m³/d at 0.9844 [0.9780, 0.9889] (mean J 757,597), and every rung up
  to 180 m³/d is certifiably non-compliant; (iii) the archive-size response is
  non-monotone (0.8975 → 0.8911 → 0.9844), and the m_train = 256 recipe
  replicates (0.9873) at +14 % cost; (iv) certification is a sample-size
  question (n = 2048) and reliability transports while the CVaR tail does not;
  (v) the PINN path is verified in 1-D (median 1.61e-2); the 2-D spectral FNO
  failed (flat 4.10 / 0.198 / 15.7×; conditioned 0.443-0.502 / 0.068-0.089 /
  ~25×), while the delta-record surrogate passes the configured O3 (0.0246 /
  0.0161 / 131.7×) with the q=0-dominated field norm, coarse compliance rows
  and excluded calibration cost; (vi) O-6
  robustness meets the 0.90 floor on ten one-knob shifts.
- **5.2 Limitations** (mirror of §4.6 and §2.4): one geometry/prior family,
  finite-sample tails, no 3-D PINN result, adjoint unused in the 3-D search,
  level-3 twin withdrawn, shifted-prior re-optimisation and joint-shift
  robustness completed (`DOCS/2001_robustness.md`), compliance lattice not
  optimised, static q(t).
- **5.3 Programme for the PINN path:** the exact gates a 3-D PINN/operator
  must pass (field L2 ≤ 0.05, cost error ≤ 0.02 on exact forward records,
  mass balance, near-constraint test set, speedup ≥ 100× against the
  denominator measured on the target grid, autodiff gradients verified against
  the adjoint, certification on fresh seeds), plus the 2001 lattice as the
  natural test bed.
- **5.4 Data and code availability:** repository, pinned commit, key DOCS
  records, rebuild commands.
- **5.5 References.** Single `.bib`, natbib/plainnat. Reuse the existing keys
  from `TEX/*.tex` (`ogata1961solution`, `li2020fourier`, `raissi2019pinn`,
  `li2021fno`, `kovachki2023neural`, `lu2021deeponet`, `karniadakis2021piml`,
  `wang2021gradient`, `jagtap2020xpinn`, `krishnapriyan2021failure`,
  `rockafellar2000`, `rockafellar1991`, `shapiro2009`, `kleywegt2002`,
  `nemirovski2009`, `birge2011`, `benders1962`, `vanslyke1969`,
  `watson2011`, `peherstorfer2018`, `nocedal2006`, `conn2009`, `hansen2016`,
  `audet2006mesh`, `bear1972`, `freeze1979`, `zheng2002applied`,
  `gorelick1983`, `wagner1995`, `mayer2002`, `ahlfeld2000`, `thiem1906`,
  `leveque2002`, `wilson1927probable`). About 25–35 citations total.

---

## 4. Equation inventory (what each part must define)

| Label | Part | Content |
|---|---|---|
| eq:flow, eq:darcy | 1.2 | flow with wells, Darcy and pore velocity |
| eq:superposition, eq:vsuper | 1.2 | linear superposition in q |
| eq:transport, eq:D2 | 1.3 | ADE with R, λ; dispersion tensor |
| eq:transportbc, eq:massbalance | 1.3 | BCs; mass-balance diagnostic |
| eq:G, eq:H, eq:cleanuptime | 1.4 | compliance violation, drawdown, cleanup time |
| eq:chance | 1.4 | chance constraints |
| eq:cost, eq:Jpump..eq:Jtime | 1.5 | cost functional and its four terms |
| eq:stochprogram | 1.5 | boxed stochastic program |
| eq:cvar, eq:hinge | 1.5 | CVaR variational form; squared hinge penalty |
| eq:wilson | 1.6 | Wilson interval (define or cross-ref standard formula) |
| eq:ade_nd, eq:ogata_nd | 2.1 | 1-D dimensionless ADE and Ogata–Banks reference |
| eq:KL | 2.3 | Karhunen–Loève expansion of log K |
| eq:residual, eq:loss | 3.2 | PINN residual and composite loss |
| eq:hardbc, eq:residual_floor | 3.2 | hard-BC ansatz and residual floor |
| eq:metric, eq:metric_int | 3.2 | rel-L2 and corner-excluded metric |
| eq:saa-pinn, eq:cvar-est | 3.3 | PINN-SAA-CVaR objective and estimators |
| eq:gate-thresholds | 2.6 | O0–O7 thresholds |

Verify each against the source in `TEX/` when lifting; do not re-derive what
`TEX/optimization.tex` already has.

---

## 5. Evidence ledger and seed bands

`ARTICLE2/EVIDENCE.md` (create before drafting) has one row per printed
number:

| Number | Value | n / seeds | Source |
|---|---|---|---|
| 1-D PINN full-grid median | 1.61e-2 (IQR 2.18e-2, 7.0×) | 5 seeds | `TEX/formulation.tex` Table, `runs/sweeps/baseline_n5` |
| 1-D FNO coordinate channels | 1.99e-2 median (120 ep), 1.46e-2 best (250 ep) | 5 seeds | `DOCS/Conclusions.md` §5 |
| 2-D policies | 428,592 / 433,945 (1.2 %) | 400 test | `out/certified_20261120-111849`, `TEX/results_2d.tex` |
| 2-D overfit policy | 1.000 in-run → 0.912 [0.881,0.936] | n=400 | `DOCS/Conclusions.md` |
| 2-D CVaR tails | +0.616 / +0.254 / +0.334 vs +0.005 | 3×400 | `FIGURES/fig8_tail_spread.png` / `DOCS/Results.md` |
| Paper preset | J 547,665.31, rel 0.96875, 3 machines | 128 | `DOCS/3D_results.md` |
| Size_mid | 0.9204 [0.9079,0.9314] | 2048 | `DOCS/certification.txt` |
| 2001 ladder | table above | 2048 (5120 for 180/200) | `DOCS/certification_2001_capacity.txt` |
| 107.11 policy | 0.9844 [0.9780,0.9889], J 757,597 | 2048 | same |
| Replica | 0.9873 [0.9815,0.9913], J 868,470, q 137.5 | 2048 @ 614400+ | `DOCS/2001_replica.md` |
| m_train sweep | 0.9604/0.9731/0.9722 | 2048 | `DOCS/certification.txt` |
| O-6 shifts | table above | 512, refills 2048 | `DOCS/2001_robustness.md` |
| Surrogate gate | spectral FNO flat 4.10 / 0.198 / 15.7×; cond 0.443-0.502 / 0.068-0.089 / ~25×; record delta 0.0246 / 0.0161 / 131.7× pass with q0-field, coarse-compliance, calibration caveats | 162 samples | `DOCS/surrogate.md` |
| Compute | 47×, 2.2–2.8×, 6.4×; 9170.8 vs 8193.5 s | measured | `DOCS/GPU.md`, `DOCS/3D_results.md` |

Seed bands (never reuse; current 2001 ledger including the next free block):
train 1000+, 9000+, 12000+, 13000+, 14000+; test 500000+, 700000+, 800000+,
810000+, 820000+; generic cert 600000+; 2001 bands 604096–609215 (ladder),
609216–611263 (m256), 612352–614399 (m128), 614400–616447 (replica),
616448–616959 (O-6 n=512), 616960–619007 (O-6 refills), 619008–621055
(discarded), 621056–623103 / 623104–625151 (shifted-prior pinned/free),
625152–625663 / 625664–627711 (joint n=512/refill), 627712–629759 (cross-prior
126.56 on nominal), 629760–631807 (T4 float64), 631808–632831 (pinopt joint),
632832–634879 (gradsig own), 634880–635903 (gradsig other priors),
635904–636415 (gradsig matrix); next free 636416.

---

## 6. File layout, build and conventions

```
ARTICLE2/
  PLAN.md            # this file
  EVIDENCE.md        # number -> artifact -> DOCS source (build first)
  SOURCE_MAP.md      # which TEX/DOCS paragraph each section lifts/rewrites
  article.tex        # master: preamble, title, inputs, bibliography
  refs.bib           # one bibliography, natbib plainnat
  sections/
    00-abstract.tex
    01-problem.tex          # Part 1
    02-approaches.tex       # Part 2
    03-pinn-solver.tex      # Part 3
    04-results.tex          # Part 4
    05-conclusions.tex      # Part 5
    appendix.tex
  figs/              # article-owned copies (see below)
  Makefile           # latexmk -pdf; check target
```

- Build: `cd ARTICLE2 && make` (MiKTeX 25.12 + latexmk already installed; same
  pattern as `ARTICLE/Makefile`). `make check` = build + fail on undefined
  references/citations + overfull boxes > 10 pt.
- One master preamble, one bibliography, body-only section files. Labels
  prefixed `art2:` to avoid collision with `TEX/`/`ARTICLE/`. `\graphicspath`
  points to `figs/` first, but article-owned copies of the figures are copied
  into `ARTICLE2/figs/`; never `\includegraphics` from `TEX/figs` or
  `out3d_colab/` directly.
- `.gitignore`: `*.pdf` is ignored except `TEX/*`, `ARTICLE/*`, `SLIDES/*`;
  add `!ARTICLE2/*.pdf` when the PDF is first built, or leave the PDF
  untracked until the draft is ready. Stage by explicit path (dual-agent rule).
- `TEX/` and `ARTICLE/` are not edited; `TEX/build/` untouched.
- Every float gets a source line: `Source: DOCS/..., seed band, n=...`.
- Numbers are copied from `EVIDENCE.md`, never retyped from memory.

---

## 7. Writing order and milestones

| Pass | Deliverable | Exit criterion |
|---|---|---|
| 0 | `EVIDENCE.md` + `SOURCE_MAP.md` + seed-band table | every planned number has an artifact and a DOCS source |
| 1 | Skeleton `article.tex` + `Makefile` + section stubs | `make check` builds with 0 errors |
| 2 | §1 (problem, equations, stochastic program) | no equation without a label; notation table complete |
| 3 | §2 (approaches, simplifications table, gate table) | every simplification has a cost column; gates O0–O7 match `TEX/optimization.tex` |
| 4 | §3 (PINN solver, algorithm box, status matrix) | status matrix has no unlabelled claim; all gates cited |
| 5 | §4 (figures, tables, negative results) | every float referenced in text; every number in ledger |
| 6 | §5 (conclusions, limitations, references) | claims map 1:1 to §4; bibliography compiles clean |
| 7 | Adversarial read + visual QA + rebuild PDF | a reader can answer "what would falsify each claim?"; no overfull > 10 pt; page-by-page visual check |

Article-level gates: (i) evidence gate (every number in EVIDENCE.md);
(ii) caveat gate (each headline result carries its sample size and interval
within one paragraph); (iii) honesty gate (PINN vs FV provenance in §3
explicit); (iv) build gate (`make check` clean); (v) length gate
(≤ 12,000 words main text).

---

## 8. Decisions needed from the human before writing

- **D1 (scope of §3).** Recommended: the honest status-matrix version (1-D
  PINN verified, 2-D operator gate failed, 3-D certificates from FV). The
  alternative — a new gated Colab campaign to produce a 3-D PINN/operator
  result — is a separate compute project with a pre-registration. Choose one
  before §3 is drafted.
- **D2 (title / venue).** Classical hydrogeology journal vs methods venue; the
  title can either lead with the problem ("Certified pump-and-treat capacity")
  or with the method ("Physics-informed stochastic optimization").
- **D3 (length).** 32–38 pages as planned, or a shorter 20-page paper.
- **D4 (include the 1-D FNO algebra?)** The coordinate-channel fix and the
  constant-input proof are instructive but may belong to a short appendix.
- **D5 (shifted-prior re-optimisation).** Recent commits (`b3b0877`, `f883915`,
  `7f0158b`) price a shifted-prior re-optimisation (+18 % water at fixed
  wells, +5 % if the layout may move). Include it as a forward-looking
  subsection only if it is documented in `DOCS/` before drafting; otherwise
  list it as open.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| §3 reads as if PINNs produced the 3-D certificates | status matrix + provenance sentence in the abstract and at the first mention of each result |
| Numbers drift between article and `DOCS/` | EVIDENCE.md single source; regenerate tables, never retype |
| Simplifications look arbitrary | table with assumption → what it buys → what it excludes → measured consequence |
| The compliance-lattice story is buried | it is a named subsection in §1 and a result in §4.4 |
| Over-long article | word budget per part; §2 and §4 are trimmable, §3 status matrix is not |
| Venue mismatch | D2 before Pass 2; §2/§3 ratio is the only thing that changes |
