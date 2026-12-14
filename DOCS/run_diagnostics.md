# Diagnostics: what a policy does to the plume, and how the search found it

Two questions are left over when a 3D run finishes and its certificate is
written, and neither is answered by a number:

* **what did the policy do to the plume?**  The certificate says the policy is
  compliant 98.4% of the time; it says nothing about whether the plume shrank,
  where it went, or how much of the reduction came from pumping versus waiting.
* **how did the search get there, and why did it stop?**  `f*` is one point.  The
  path to it is what tells a reader whether the stopping point is an optimum, a
  budget cut-off, or a constraint boundary the search bumped into.

`SCRIPTS/plot_run_diagnostics.py` answers both **from artifacts only** — it never
calls the solver, so it runs on the laptop while a certification job owns the
Colab GPU.  It reads the per-iteration `[opt]` lines out of a detached driver
log, the four terms of `eq:cost` out of `metrics.json`, and the captured frames
out of `movies/fields.npz`.

```
python SCRIPTS/plot_run_diagnostics.py \
    --run out3d_colab/run_2001_m256_b1 \
    --driver-log out3d_colab/m256b1.driver.log
```

| artifact | content |
|---|---|
| `figures/obj_evolution.png` | best penalised objective per iteration (log) and the design that produced it (`sum q`, active wells) |
| `figures/obj_terms.png` | waterfall of `eq:cost` at `q*`, then the hinge penalty |
| `figures/plume_slices.png` | untreated vs `q*`, on the compliance plane and on a section through a well, at four times |
| `figures/plume_trace.png` | compliance-box and domain mean concentration vs time |
| `movies/plume_slices.gif` | the same planes animated, with the trace as a clock (mp4 when an encoder exists) |
| `diagnostics.json` | every number the figures draw, so a caption can quote it |

## The first run it was built for: `run_2001_m256_b1`

The m=256 sampling replica (pre-registered in `DOCS/2001_replica.md`, launched
2026-12-11 00:57, train seeds 9000–9255, test seeds 700000–700127, 1 start,
140 evaluations, T4 float32).  **Certified 0.9873 (2022/2048), Wilson
[0.9815, 0.9913], mean J 868 470** on fresh seeds 614400–616447
(`DOCS/certification.txt`, "The m_train = 256 sampling replica").  It is **not**
the recipe as registered: the pre-registration asked for 3 starts and 217
evaluations, and the run that actually completed used one start and 140, so the
"recipe reproduces" row it landed on is about the *archive size* holding up, not
about the recipe as written.  The cost is the visible price: 137.5 m³/d against
107.11, +14% objective, because of the reduced search.

### The search

| | |
|---|---|
| evaluations | 140 in 4531 s, 27.6 s per full-archive evaluation |
| objective | 3.31e8 → **8.81e5** over 14 iterations, two decades |
| design | 0 → 137.5 m³/d over 4 wells, all of it accepted by iteration 14 |
| last accepted move | **−6.25 m³/d** at 137.5, i.e. the search *removed* pumping and still improved |
| step | 12.5 m³/d for 11 iterations, then 6.25 from evaluation 124 |

Three readings, in order of how much they matter:

1. **The stopping point is a constraint boundary, not a budget cut-off.**  The
   hinge penalty is `rho_g * max(CVaR_G, 0)^2 = 1e6 * 0.1127^2 = 12.7e3`, i.e.
   **1.4% of `f*`**, and `J_pump` is 58% of it.  The search is paying a residual
   violation, not converging to an interior optimum.  Note what this does *not*
   mean: the hinge value predicts nothing out of sample — the replica certified
   at 0.9873 while sitting on the hinge, and `DOCS/certification.txt` records the
   diagnostic's refutation.  It is a symptom of a search that stopped at the
   constraint, and the quantity that does contain it (the replica went to the
   boundary and still certified because it spends 137.5 m³/d) is the water.
2. **The design is interior in pumping.**  Iteration 13 held 143.75 m³/d at
   `f = 892 401`; iteration 14 kept 137.5 and improved to 881 305.  Cost is not
   monotone in `sum q`, so `Q_max = 200` is not the binding constraint — the
   chance constraint is.
3. **Doing nothing is cheap and illegal.**  No pumping costs `J = 160e3` against
   881e3 and is compliant 11.7% of the time (`no_pump_test`), which is why the
   curve does not stop at the bottom left.

### The plume

Scenario 0 of the 128 held-out draws, 24 frames over 3650 d.

| | untreated | under `q*` |
|---|---|---|
| peak concentration, any cell | 12 267 mg/L | 5 877 mg/L |
| final peak | 40.5 mg/L | **0.067 mg/L** |
| peak mean in the compliance box | 25.5 mg/L | **4.5 mg/L** |
| final mean in the compliance box | 3.35 mg/L | 0.0003 mg/L |
| day the box mean falls below the 1 mg/L gate | never (3.35 at the end) | **986 d** |
| domain mean mass, final frame | — | **3008× less** |

The untreated plume is not merely larger, it is *leaving the box downstream*: its
box mean decays from 25.5 to 3.35 mg/L with no pumping at all, because the natural
gradient carries the 5-year source history past x = 100 m.  That is the honest
reading of the left panel and the reason the chance constraint is about the whole
trajectory rather than the final field: the policy's job is to take the box mean
down **before** advection does it, and 986 d is where it gets there.

### Three ways these figures could mislead, and what was done about it

* **Colour.**  Concentrations span five decades (12 267 → 0.067 mg/L).  One
  logarithmic scale is used for every panel of an artifact, with the saturation
  limit printed on the colourbar; a per-frame or per-case scale would make a
  decaying plume look stationary and a controlled plume look as bright as an
  uncontrolled one.
* **The box mean is taken on the compliance plane**, not averaged through the
  aquifer's depth: the constraint is evaluated at 12 lattice points at z = 10 m,
  so a depth average would dilute the very quantity the certificate constrains
  by the thickness of the aquifer (25.5 → 10.3 mg/L, a 2.5× understatement).
* **The movie is one scenario.**  It is scenario 0, and scenario 0 is a draw, not
  the reliability.  The policy is *violating* in 3.1% of the training draws
  (8 of 256) and the frames do not show those; `DOCS/certification.txt` does.

## In the thesis

Promoted once the certificate existed: `TEX/results_3d.tex`, subsection
"Raising the training archive" (`sec:3d-2001-m256`), carries the prose paragraph
and two figures —

| thesis file | source panels |
|---|---|
| `TEX/figs/t2001_replica_search.png` | `obj_evolution` over `obj_terms` (`fig:3d-2001-replica-search`) |
| `TEX/figs/t2001_replica_plume.png` | `plume_slices` over `plume_trace` (`fig:3d-2001-replica-plume`) |

They are stacked vertically at a common print width by `plot_run_diagnostics.py
--montage TEX/figs --tag t2001_replica`, so the thesis figures are regenerated by
the same command that regenerates the run figures (no hand-cropped copies):

```
python SCRIPTS/plot_run_diagnostics.py --run out3d_colab/run_2001_m256_b1 \
    --driver-log out3d_colab/m256b1.driver.log --no-movie \
    --montage TEX/figs --tag t2001_replica
```

The movie (`movies/plume_slices.gif|mp4`) is not in the thesis and is not
included in `TEX/figs/`; a static figure keeps the artifact in the PDF.
