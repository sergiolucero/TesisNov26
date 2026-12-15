# GPU runs on Colab — the batched torch backend and `paperGPU`

This document records the first GPU runs of the batched PyTorch backend that is
now inlined in `full3D_colab_run.py` (`--backend torch`), and the `paperGPU`
preset that was added for it.  It is the 3D counterpart of `DOCS/GPU.md`
(which covers the 2D batched backend) and the run log that complements
`DOCS/3D_results.md` (which covers the NumPy/splu presets).

Everything below ran through the `colab` CLI from
[`google-colab-cli`](https://pypi.org/project/google-colab-cli/) on a **T4**
runtime, `torch 2.14.1+cu130`, `float32`.

---

## 1. What changed

`full3D_colab_run.py` gained a second backend without touching the validated
NumPy path:

| backend | solver | what it does |
| :--- | :--- | :--- |
| `--backend numpy` (default) | SciPy `splu` | exact reference; factorizes the TPFA Darcy matrix and the implicit-Euler transport matrix once each |
| `--backend torch` | batched CG / BiCGSTAB | same seven-point discretisation, matrix-free, batched over `S` candidates × `M` scenarios on one device |

The torch path keeps the same physics and the same SAA/CVaR objective; the only
difference is that one kernel launch advances `S*M` PDE solves instead of `S*M`
separate sparse LUs.  Darcy (SPD) uses batched CG; the implicit-Euler transport
(nonsymmetric) uses batched BiCGSTAB with warm starts and Jacobi
preconditioning.  The pattern search evaluates a whole `2*n_wells` compass sweep
in a single batched call.

New CLI surface: `--backend {numpy,torch}`, `--device auto|cuda|cpu`,
`--dtype float32|float64`, `--krylov-rtol`, `--krylov-maxiter`.
Krylov tolerances are `1e-11` in `float64` and `1e-5` in `float32`
(the float32 residual floor sits near `1e-6`, so `1e-5` is the honest choice).

---

## 2. How a run is sent to Colab

`full3D_colab_run.py` is single-file and self-contained (numpy/scipy/matplotlib
are preinstalled on Colab, as is a CUDA torch), so it can be sent as one file.

### Is the fleet actually available?

Two failures look identical to a retry loop and need opposite responses:
`Service Unavailable` (the pool is empty *now*, wait and retry) and
`may not have quota or entitlement` (the account will not be given that card,
waiting is pointless).  The probe does one attempt per accelerator class,
classifies the answer, and stops whatever it creates:

```bash
python SCRIPTS/colab_gpu_probe.py                      # T4, L4, A100
python SCRIPTS/colab_gpu_probe.py --gpus T4 --json out3d_colab/probe.json
python SCRIPTS/colab_gpu_probe.py --sessions           # just list live sessions
```

Verdicts: `available`, `capacity-503`, `no-entitlement`, `stale-session`
(`Allocation refused`), `auth`, `timeout`, `launcher`.  Exit code 0 if any card
answered, 2 if none, 3 on an auth failure (the sweep stops there).  18 tests in
`tests/test_colab_probe.py` pin every real message observed so far.

Two rules it encodes, both learned by breaking them:

* a probe **must** stop its session — a live `--keep` session occupies the only
  free GPU slot and every later launch fails `Allocation refused`;
* `colab stop` needs the **same `--config`** that created the session, otherwise
  it answers `Session not found` while the runtime keeps running.  The probe
  passes the config and falls back to a config-scoped `stop` if the named one
  misses.

Measured on 2026-12-10: T4 available in 13 s, L4 in 134 s, A100 timing out past
200 s and later answering "may not have quota or entitlement" — i.e. the T4 pool
was back while the A100 entitlement was not, which no single failed launch could
have told us.

```bash
# one-time setup
pip install google-colab-cli
gcloud auth application-default login          # ADC, no keyring
# or, if ADC is unavailable (this machine):  colab auth
colab sessions --auth oauth2                    # smoke-test the auth

# the wrapper (T4, float32, 60 min, retrieves results + tears down)
python SCRIPTS/run_papergpu_colab.py --auth oauth2 --gpu T4 --budget 60
```

The wrapper expands to the reference one-liner:

```bash
colab --auth oauth2 run --gpu T4 --timeout 0 full3D_colab_run.py \
    --preset paperGPU --backend torch --dtype float32 --budget 60 --zip
```

`--timeout 0` is essential: `colab run` otherwise fails after 30 s *without
output*, and a quiet pattern-search sweep exceeds that.  On completion the CLI
retrieves the files the script wrote and stops the VM.

> Auth note: `SCRIPTS/run_papergpu_colab.py` defaults to `--auth adc`.  The
> runs here used `--auth oauth2` because this machine has no Application
> Default Credentials; the wrapper accepts `--auth` (or `COLAB_AUTH`).

---

### 2b. Telling you when a run ends (Telegram, optional)

A Colab run takes 1-2 hours, so the driver can ping Telegram when it finishes.
Two pieces, both local-only (the bot token never goes to the VM):

| piece | what it does |
| :--- | :--- |
| `SCRIPTS/notify.py` | sends one message; reads `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` or `.telegram.json` |
| `SCRIPTS/notify_runs.py` | tails driver logs, sends once on `results ->` / `zipped ->`, and once on a failure marker |

`run_papergpu_colab.py` calls the notifier itself when the CLI returns (so a
normal launch needs nothing extra) and the retry `.bat` files report a
give-up. `--no-notify` turns it off.

The same channel can also *start* runs: `SCRIPTS/telegram_bot.py` (stdlib, runs on the workstation) answers `/launch`, `/jobs`, `/runs`, `/status`, `/logs`. A second implementation, `SCRIPTS/telegram_bot_do.py`, hosts the identical command surface on a VPS with python-telegram-bot and a systemd unit -- see DOCS/telegram_bot_digitalocean.md. Only one process may poll a bot token at a time.

Setup (once, ~2 minutes):

1. In Telegram talk to **@BotFather** -> `/newbot` -> copy the token.
2. Send your new bot any message, then open
   `https://api.telegram.org/bot<TOKEN>/getUpdates` and read `result[0].chat.id`.
3. Write `.telegram.json` in the repo root (git-ignored):
   `{"bot_token": "...", "chat_id": "..."}`.
4. Check it: `python SCRIPTS/notify.py --test`.

Watching a run that is already in flight (started before you set it up)::

    python SCRIPTS/notify_runs.py         --watch "T4=out3d_colab/big_t4.driver.log"         --watch "A100=out3d_colab/big_a100.driver.log"

The watcher only reads bytes written after it starts, retries an undeliverable
message until it lands, and records what it already sent in
`.notify_state.json`. Without credentials everything is a quiet no-op, so the
repo stays runnable for anyone: a notification failure can never break a run.

### 2c. Starting a run *from* Telegram (optional)

`SCRIPTS/telegram_bot.py` is the opposite direction: a long-polling bot that
accepts a small, fixed set of commands and can start a run.

```bash
python SCRIPTS/telegram_bot.py --once                 # drain one poll
python SCRIPTS/telegram_bot.py --dry-run --command "/launch paperGPU A100 float64 90 3"
python SCRIPTS/telegram_bot.py                        # long-poll (detach this)
```

Detach it like a launcher (`Start-Process ... -WindowStyle Hidden`); a foreground
bot dies with the terminal, and the bot is the thing holding the conversation.

| command | what happens |
| :--- | :--- |
| `/launch <preset> [gpu] [dtype] [budget] [n_starts]` | validates against the whitelist, then runs the supervisor |

The bot passes `--auth oauth2` explicitly, because `run_papergpu_colab.py`
defaults to `adc`, which is not configured on this workstation: omitting the
flag makes every attempt die in `google.auth.default()` before a session is
even requested (that is what happened to all three chat launches on
2026-11-30). The supervisor also stops after the first attempt when the
attempt's stderr contains a known-fatal signature (`DefaultCredentialsError`,
`unrecognized arguments`, `ModuleNotFoundError`, `No such file or directory`)
instead of retrying six times: waiting cannot fix credentials, and against a
shared GPU queue a retry loop on a broken command is other people's capacity.

| `/presets` | the grids you may ask for |
| `/jobs` | only what is live: minutes in, budget left, attempt, and how long the log has been silent (quiet for 15 min is reported `STALE`) |
| buttons | every reply to `/help`, `/start`, `/jobs` or `/runs` carries an inline keyboard (Help / Jobs / Runs); a tap is answered with `answerCallbackQuery` and dispatched through the same handler as the typed command, and `callback_data` is checked against a three-element whitelist, so a button can carry no text at all |
| `/runs` | every registered run, one line, with age and attempt count |
| `/status <label>` | calibration, budget clamp, `-> f=`, `q*`, reliability, gates |
| `/logs <label> [n]` | last `n` lines of that run's driver log |
| `/ping`, `/help` | liveness, usage |

It is **not a shell**. There is no free-form argument and no shell interpolation:
a message can name a preset plus bounded numbers, all checked before anything is
executed (`PRESETS`, `GPUS`, `DTYPES`, `BUDGET_RANGE` 10-180 min,
`N_STARTS_RANGE` 1-4). `n_starts=3; rm -rf /` is rejected at the integer parse.
Chat ids are checked *before* the message is parsed, and a stranger gets silence
rather than an error message that would describe the bot. The worst case a
compromised chat can do is burn GPU quota on a preset the repo already contains.

What `/launch` builds, exactly:

```text
python SCRIPTS/run_papergpu_colab.py --gpu A100 --dtype float64 --budget 90        --config out3d_colab/colab_a100.json --out out3d_colab/<label>        --notify-label <label> --no-notify -- --preset paperGPU --n-starts 3 --keep
```

One colab state file per card, so a bot-launched run does not clobber a
hand-launched T4 session. The **supervisor** re-invokes that command up to
`attempts` times (default 6, `attempts=` up to 20) with a 90 s pause, which is the
`.bat` retry-loop logic in Python so the chat can report it; each attempt appends
to `out3d_colab/bot/<label>.bot.log` / `.bot.err`. State is
`out3d_colab/bot/runs.json` (a `queued`/`running` row found on restart is marked
`interrupted`, because the thread that owned it cannot survive the process) and
the poll offset is `out3d_colab/bot/offset.json`, so a restart does not replay
old commands.

Rate/cost bounds worth stating: a `/launch` of `paperGPU_level3` costs roughly
3 compute units on a T4 and ~20 on an A100, and the bot has no daily budget —
the guard is the preset list and the fact that duplicate labels are refused
while a run is live. `/stop` deliberately does not exist: the VM is released by
the driver, and killing from the chat would leave a half-run with no artifacts.

Tests: `tests/test_telegram_bot.py` (26 cases, no network, launcher injected) —
parsing, whitelist rejections, injection attempts, authorisation silence,
supervisor retry/give-up/`OSError`, log tailing, orphan marking.

## 3. Validation: `quick` on a T4 vs local CPU

Before spending an hour on `paperGPU`, the torch path was verified end-to-end on
the small `quick` preset (20×10×5, 1000 cells, M=12/24, 6 wells):

| run | backend / device | wall clock | f\* | test reliability |
| :--- | :--- | ---: | ---: | ---: |
| local | numpy / splu | 48.1 s | 399 221 | 0.958 |
| local | torch / cpu float64 | 86.5 s | 391 581 | 0.958 |
| **Colab** | **torch / T4 float32** | **7.9 s** | ≈ 3.92e5 | 0.958 |

All five gates pass in every row.  The GPU is **~6× faster than local numpy**
at this (tiny, latency-bound) size; the gap widens as the grid grows because
the batched stencil scales linearly in `nnz` while `splu` fill-in grows
superlinearly (see `DOCS/GPU.md`).

---

## 4. The `paperGPU` run on a T4

`paperGPU` is `paper` (32×16×8) refined 2× per axis: **64×32×16 = 32 768 cells**,
the same SAA size (M=64/128), the same 9 wells, the same 100 time steps.

| field | value |
| :--- | :--- |
| preset | `paperGPU` (64×32×16, nsteps=100, M=64/128, 9 wells, 3 starts) |
| backend | torch, `cuda`, Tesla T4, float32 |
| per-eval (calibrated) | 7.88 s |
| budget clamp | 3600 s → `max_evals` 400 → 152 per start |
| evaluations | 456 (batched compass sweeps) |
| wall clock | 4305 s (≈72 min; ~60 min optimizer + preamble/plots) |
| transport Krylov | converged, ~12.2 iterations/solve, no stalls |

**Policy and certificate**

| quantity | value |
| :--- | :--- |
| q\* | `[0, 0, 0.59, 0, 0, 0, 0, 34.57, 0]` m³/d (2 wells, 35.16 m³/d total) |
| train J | 492 896 |
| test J | 492 973 (train–test gap 1.6e-4) |
| test reliability | **0.961** (gate ≥ 0.94) |
| mean cleanup time | 141.2 d (no-pump: 3650 d) |
| mass-balance error | ≤ 1 % gate (torch float32) |

All five gates pass: KL retained variance ≥ 0.95, reproducible, mass balance,
test reliability, and improvement over no-pumping.

Two things stand out against `paper` on the NumPy path:

* On the refined grid the optimum moves from **4 equal wells** (`paper`:
  `q* = [12.5, 12.5, 12.5, 12.5, 0, …]`, total 50 m³/d) to **2 unequal wells**
  (35.16 m³/d).  More cells resolve the plume asymmetry, so the optimizer can
  concentrate the same work in fewer wells.
* `paperGPU` finishes an 8×-larger grid in ~72 min on a T4, while `paper`
  needed ~20 min for 4096 cells on a 4-core laptop — the crossover where the
  batched backend earns its keep.

---

## 5. Plume movies

Every run renders a rotating maximum-intensity projection of the plume
(specification in `DOCS/3D_movie.md`).  The frames show the same held-out
scenario under **no pumping** (left panel) and **q\*** (right panel).

### 5.1 `paperGPU` (re-rendered from the Colab run)

![paperGPU plume movie](assets/plume3d_papergpu.gif)

![paperGPU plume contact sheet](assets/plume3d_papergpu_contact.png)

| final frame (scenario 0 of 128) | untreated | under q\* |
| :--- | ---: | ---: |
| peak concentration | 43.31 mg/L | **2.34 mg/L** |
| mean concentration | 2.865 mg/L | **0.074 mg/L** |
| cells above the 1 mg/L limit | 36.05 % | **1.51 %** |
| max fraction above the limit (over time) | 36.25 % | 5.21 % |

The movie matches the certificate: two wells (mostly one at 34.57 m³/d) pull
the plume back from the compliance point at x = 185 m, and the residual that
reaches it on the violating scenarios is the 3.9 % the certificate reports.

> **Colab render limitation.**  When `colab run` executes the script, the code
> runs with no `__file__`, so the in-run movie renderer fails with
> `NameError: name '__file__' is not defined` and only `movie3d_error.txt` is
> written.  The fix is the re-render path, which needs only the artifacts that
> were retrieved:
>
> ```bash
> python SCRIPTS/movie3d_from_policy.py --run out3d_colab/run_paperGPU --stride 2
> ```
>
> That is how the movie above was produced (two numpy re-solves on the same
> policy and geometry, ~20 s on a laptop).

### 5.2 numpy vs torch produce the same plume (`quick`)

The batched backend was built to reproduce the NumPy path, not to draw a
different picture.  Same policy geometry, same scenario:

| untreated / q\* — NumPy | untreated / q\* — torch (CPU float64) |
| :--- | :--- |
| ![quick numpy plume](assets/plume3d_quick_numpy.gif) | ![quick torch plume](assets/plume3d_quick_torch.gif) |

The two are visually identical to float64 tolerance (objective agreement was
~1e-12 on the parity tests in `tests/test_fv3d_torch_colab.py`).

---

## 6. Cross-preset summary

| run | backend | grid | wall | f\* | q\* (m³/d) | test reliability |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| quick | numpy | 20×10×5 | 48 s | 399 221 | 1.56 / 9.38 / 12.5 | 0.958 |
| quick | torch cpu | 20×10×5 | 87 s | 391 581 | 17.97 (1 well) | 0.958 |
| quick | **torch T4** | 20×10×5 | 8 s | ≈ 3.92e5 | 17.97 (1 well) | 0.958 |
| full | numpy | 24×12×6 | 879 s | 511 576 | 12.89 / 12.74 / 11.87 / 12.5 | 0.979 |
| paper | numpy | 32×16×8 | 1188 s | 547 606 | 12.5 ×4 | 0.969 |
| size\_mid | **torch T4** (rerun) | 40×20×10 | 210 s | 491 143 | 34.06 / 0.39 (2 wells) | 0.833 on 48 → **0.9204 certified** (gate **fails**, upper Wilson 0.9314) |
| **paperGPU** | **torch T4** | 64×32×16 | 4305 s | 493 551 | 0.59 / 34.57 (2 wells) | 0.961 |
| paperGPU\_level2 | torch T4 | 96×48×24 | --- | --- | interrupted (connection loss at calibration) | --- |
| paperGPU\_big | torch T4 f32 | 64×128×16 (ly=400 m) | 6445 s | 1 098 284 | 9 wells, 200.0 m3/d (**at cap**) | **0.070** (gate **fails**) |
| paperGPU\_big | torch A100 f64 | 64×128×16 (ly=400 m) | 5566 s | 1 098 259 | 9 wells, 200.0 m3/d (**at cap**) | **0.102** (gate **fails**) |
| paperGPU\_level3 | **torch T4 f32** | 128×64×32 | 9171 s | 365 005 | q\* = 0 (n\_starts=1) — policy withdrawn | 1.000 (record defective) |
| paperGPU\_level3 | **torch A100 f64** | 128×64×32 | 8194 s | 365 000 | q\* = 0 (n\_starts=1) — policy withdrawn | 1.000 (record defective) |

Artifacts: `out3d_colab/run_<preset>/` holds `metrics.json`, `policy.json`,
`run_config.json`, `movies/`, and (with `--zip`) `colab3d_results.zip`.
The `paperGPU` Colab run is at `out3d_colab/run_paperGPU/`.

---

## 7. Level-3 architecture comparison (2026-11-28)

Same job (128×64×32 = 262 144 cells, M 64/128, same seeds, 90 min budget) on
T4/float32 and A100/float64. Full write-up in `RUNTIMES.txt` (LEVEL3
ARCHITECTURE COMPARISON) and TEX/results_3d.tex §"The largest grid, and what
the accelerator buys".

| metric | T4 f32 | A100 f64 |
| :--- | ---: | ---: |
| archives (64+128) | 73.9 s | 19.9 s |
| calibration / eval | 129.114 s | 93.442 s (1.38×) |
| evals in budget | 41 | 57 |
| optimization | 5611 s | 5303 s |

**Outcome: both searches returned q\* = 0.** With `--n-starts 1` the single
start is the origin, and a compass pattern search from $\mathbf{q}_0=\mathbf{0}$
can only re-certify the no-pumping corner (step 6.25 → 0.098 over 7 iterations
on the A100; 6.25 → 0.391 over 5 on the T4 when the budget ran out). The cost
comparison stands; the policies are degenerate. Lesson: never budget-clamp
`n_starts` to 1 from the zero start — the successful runs used q0 sums
{0, 225, 160}. Recommended rerun: A100 f64, `--n-starts 3` (57 evals ≈ 3×19).
Both VMs were reclaimed before the zips were fetched; all numbers above are
from the streamed driver logs (`out3d_colab/a100_f64.driver.log`,
`out3d_colab/t4_f32_relaunch.driver.log`).

## 8. `paperGPU_big`: the second dimension quadrupled (2026-11-29)

`paperGPU`'s optimum is a single dominant well at y = 1.56 m — the first cell row
against the y = 0 no-flow face — and that one-well basin is the fragile one
(test reliability 0.961; 0.945 at M_train = 256; it never switches to the robust
four-well basin at 0.969). A well pressed against a symmetry face is a boundary
artifact, so `paperGPU_big` removes the face.

| field | `paperGPU` | `paperGPU_big` |
| :--- | :--- | :--- |
| grid | 64×32×16 = 32 768 | **64×128×16 = 131 072** (4×) |
| domain | 200×100×20 m | **200×400×20 m** (ly ×4) |
| cells | dx = dy = 3.125, dz = 1.25 m | dx = dy = 3.125, dz = 1.25 m (unchanged) |
| source / compliance | (30, 50, 10) / (185, 50, 10) | (30, 200, 10) / (185, 200, 10) |
| KL modes for 95 % | 3 936 | **15 292** (cap 16 384) |
| chunking | none | batch_chunk 2 (B = 128), flow_chunk 8 |

Extent, not refinement: `ly` and `ny` both scale 4×, so `dy` is unchanged and the
box grows to 1.6×10⁶ m³. `build_config` now centres source, compliance point and
observation well on `ly/2`, which is backward compatible (ly = 100 → y = 50).

The larger box needs ~4× the KL modes for the same retained-variance gate, and
`KL3D.log_field`'s einsum cost 16–19 s per scenario at that mode count (~30–60
min of K-field construction per run). It is now a blocked BLAS contraction
(~24× faster, identical to 2.6×10⁻¹⁴); see `RUNTIMES.txt`.

Two runs in parallel, each with its own `--config` state file:

| run | session | accel / dtype | calibration | evals allowed | started (GMT) |
| :--- | :--- | :--- | ---: | ---: | --- |
| A | `run-50453d` | T4 / float32 | 27.215 s | 66 / start | 19:44:52 |
| B | `run-9b7cfe` | A100 / float64 | 18.656 s | 96 / start | 19:49:29 |

The A100 advantage at this size is 1.46× per evaluation (archives 2.1× faster),
matching the level-3 finding that the float64 advantage collapses once the
batched Krylov solve is memory-bound. Run A is the controlled comparison to
`paperGPU` (same accelerator and dtype, grid the only change); run B is the
architecture twin. Both keep the three starts (q0 sums 0 / 225 / 160) — never
clamp `n_starts` to 1 from the zero start.

**Level-3 policy withdrawn (2026-12-02).** The level-3 job was re-run with
`--n-starts 3` (run_level3_ns3: 96 evaluations, 129.3 s/eval, 15 443 s wall) and
returned q* = 0 again, this time reporting `mean_G = cvar_G = -1.000` in all 192
scenarios — a compliance record that says the concentration at the monitoring
cell was exactly zero. Rebuilding the identical preset locally contradicts it:
one unpumped scenario gives peak-in-window C = 26.2 mg/L at the monitoring cell
(G = +25.2), and the run's own training seeds 1000/1001 give G = +20.9/+14.9.
So the plume does reach x = 185 m at this grid and the constraint binds by a
factor of twenty; the level-3 *policy* column is withdrawn pending a re-run, and
only the architecture measurement stands. The discriminant is the historical-
plume level-3 job, which runs the same grid with a 12-point monitoring lattice.

### Outcome: capacity-pinned, and still not certifiable

| metric | T4 f32 | A100 f64 |
| :--- | ---: | ---: |
| q\* (m3/d) | 200.0 (= Q\_max), 9/9 wells | 200.0 (= Q\_max), 9/9 wells |
| evaluations (× starts) | 198 (3) | 288 (3) |
| per-eval | 27.215 s | 18.656 s |
| wall clock | 6445 s | 5566 s |
| train reliability | 0.1875 [0.111, 0.300] | 0.2344 [0.147, 0.351] |
| **test reliability** | **0.0703** [0.037, 0.128] | **0.1016** [0.060, 0.166] |
| test mean J | 1 098 284 | 1 098 259 |
| test mean G | 1.878 | 1.742 |
| mean cleanup | 3393 d | 3279 d |
| no-pump test J / G | 307 887 / 18.00 | 307 889 / 18.00 |
| gate `reliability ≥ 0.94` | **FAIL** | **FAIL** |

Wilson 95 % intervals from the exact counts (9/128, 13/128, 12/64, 15/64).

What this settles:

1. **The `paperGPU` optimum is a boundary artifact.** Its 35.16 m3/d optimum
   puts 34.57 m3/d in one well at y = 1.56 m, in the first row against the
   y = 0 no-flow face, where the face confines the cone of depression.
   Quadrupling `ly` removes the face, and 5.7× more pumping returns 0.070
   instead of 0.961.
2. **Neither search nor budget is the limiter.** The compass search does reduce
   violation (mean G 18.0 → 1.74) and both runs pin every well at capacity; the
   remaining failure is the physics of a 200 m box with a 3 650 d horizon.
   The capacity policy also costs 3.57× the do-nothing cost in raw J — paying
   more and still failing.
3. **dtype is irrelevant to the conclusion.** 0.070 (f32) vs 0.102 (f64) is
   inside the sampling noise of 128 scenarios, and J agrees to 2.5 × 10⁻⁵.
   The A100 keeps its 1.46× per-eval advantage (memory-bound Krylov, as at
   level 3), nothing more.
4. **Artifacts survived this time.** Both VMs were still alive under `--keep`
   after the drivers exited, so `colab3d_results.zip` was downloaded for both
   runs (metrics, policy, run\_config, three figures each). The in-run movie
   still fails (`__file__` undefined on Colab); re-render locally with
   `SCRIPTS/movie3d_from_policy.py`.

## 9. Re-scoring policies on ten times the test set (parallel, both cards)

The gate `reliability >= 1 - alpha - 1% = 0.94` was being applied to a number
computed from 128 test scenarios, where the Wilson interval spans about +/-5
points. `SCRIPTS/certify_gpu.py` re-scores the five most-cited policies on 2048
fresh held-out scenarios each (seeds 600000+, disjoint from training 1000+ and
from the original test seeds 500000+), rebuilding each policy's exact problem
from its own `run_config.json`, `policy.json` and `metrics.json`.

It ran on both cards at once -- T4 float32 on seeds 600000-601023 and A100
float64 on 601024-602047, 5 jobs x 1024 scenarios per card, 2467 s and 1676 s
respectively -- launched by `out3d_colab/cert_t4.bat` / `cert_a100.bat`, each
with its own colab state file, and merged by `SCRIPTS/certify_report.py` into
`DOCS/certification.txt`.

| policy | sum q* | reported (n=128) | measured (n=2048) | Wilson 95% | verdict |
|---|---|---|---|---|---|
| `paper_4well` | 50.00 | 0.969 | 0.9727 | [0.9647, 0.9789] | certified |
| `paper_1well_m256` | 26.05 | 0.945 | 0.9731 | [0.9652, 0.9793] | certified |
| `paper_1well_m64` | 24.96 | 0.914 | 0.9604 | [0.9511, 0.9681] | certified |
| `paperGPU_2well` | 35.16 | 0.961 | 0.9565 | [0.9468, 0.9646] | certified (by 0.7 pt) |
| `big_capacity` | 200.0 | 0.070 / 0.102 | 0.1963 | [0.1797, 0.2141] | fails |

Both cards agree on every policy within sampling noise (mean-cost differences
<= 1.6e-4), so dtype is not what distinguishes them. Three published numbers do
not survive the larger ensemble: the "fragile" one-well policy is 0.960 rather
than 0.914, the wide-box capacity policy is 0.196 rather than 0.070/0.102, and the
`M_train` 64 -> 256 "lift" of 0.914 -> 0.945 was measuring a bad draw. Only the
four-well 0.969 held (0.973). The wide-box negative result is unaffected in
substance: 200 m3/d still buys one fifth of the required reliability.

Operational notes: `colab run` uploads exactly one .py file, so
`certify_gpu.py` git-clones the repo at a pinned commit and carries its job specs
inline (generated by `SCRIPTS/make_certify_gpu.py` from the run artifacts); a
multiprocessing pool fails on the VM with `BrokenProcessPool` because the kernel
has no importable `__main__`, so sharding is done across jobs and cards; and a
Windows-style `--out` path becomes one oddly named directory on Linux.


## 10. The 2001 problem on GPUs: two twins, one abandoned (2026-12-03)

The "2001 problem" replaces the point-source plume with a plume that has already
spread: a 5-year unpumped history defines remediation t = 0
(`history_years` in `build_config`), the source is then removed, and the
compliance constraint is measured over a 4x3 lattice covering the measured
plume footprint (`COMPLIANCE_2001 = (45, 100, 4, 10, 90, 3)`) because the single
x = 185 m point is never violated at fine resolution. Full description:
`DOCS/2001_problem.txt`.

| run | grid | card | f* | q* (m3/d) | test rel |
| :--- | :--- | :--- | ---: | :--- | ---: |
| `paperGPU_2001` | 64x32x16 | A100 f64 | 649 731 | 76.17, 4 active | 0.8984 |
| `paperGPU_2001` | 64x32x16 | T4 f32 | 651 202 | 76.17, 3 active | 0.8984 |
| `paperGPU_2001_level3` | 128x64x32 | T4 f32 | — | — | abandoned |

Both twins pin at least one well at the 50 m3/d cap, need ~76 of the 200 m3/d
capacity budget, convert the no-pump 0.10 into 0.898 test reliability, and still
miss the 0.94 gate — identically on the two cards, to five figures. So dtype is
not the story here; the policy is.

The level-3 twin is a **documented infrastructure failure**, not a result. Six
launches, zero artifacts, ~12-14 GPU-hours, three distinct mechanisms:

1. the long streaming `colab run` connection dropping, which releases the VM
   (fixed by `run_detached_colab.py`: launch detached, poll separately);
2. our own collector treating 8 consecutive 300 s poll timeouts as fatal and
   abandoning a live job (fixed: timeouts are transient; the VM job also runs
   single-threaded so the kernel can answer at all);
3. the backend reclaiming a session that was polling normally — outside our
   control on a 2-vCPU T4 whose spin-up and 100-step transports saturate both
   cores in ~6-minute bursts.

The last attempt reached `archives ready: 64 train / 128 test in 341.9 s`
(14:17 local), timed out on one poll, and found the session purged on the next;
all five `colab download` retries answered `No active sessions found`.

What the streamed logs still established about level 3: the 12-point lattice
makes it non-vacuous where the single point was not (zero start reports G of
order 150 mg/L), and a capacity start reached f = 1.07e6 at 175 m3/d with all
nine wells active — the same "capacity still violates" regime as the paperGPU
twin. What they did *not* establish is anything about the level-3 basin, which
is why the run is withdrawn rather than reported.

Retry rules, if it is ever attempted again: split per start
(`--n-starts 1` with an explicit nonzero `q0`) so a loss costs ~70 min rather
than ~4 h; keep the single-threaded launch; and treat only a downloaded zip as a
result — a streamed `f` value is a note. Also expect the budget clamp to be
optimistic: calibration said 84.9 s/eval (400 -> 49 evals per start) while
sweeps actually ran at 116-152 s/eval once wells were active.

### 9b. Re-scoring the 2001 policies (2026-12-03)

The 2001 problem (initial field from a five-year history, twelve-point compliance
lattice) reported `0.8984` on 128 test scenarios on both cards, with a Wilson
upper bound of exactly `0.940` — an interval that could not decide. Its two
policies were added to the GPU certifier's baked SPEC and re-scored on 1024 fresh
scenarios per card (T4 seeds 602048+, A100 603072+, disjoint from the earlier
600000-602047 range):

| policy | card | rel (n=1024) | Wilson 95% | s/scen | mean J |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `paperGPU_2001_t4` | T4 f32 | 0.8945 (916) | [0.8742, 0.9119] | 0.354 | 644 949 |
| `paperGPU_2001_t4` | A100 f64 | 0.9004 (922) | [0.8805, 0.9173] | 0.254 | 644 971 |
| `paperGPU_2001_a100` | T4 f32 | 0.8965 (918) | [0.8763, 0.9137] | 0.357 | 644 940 |
| `paperGPU_2001_a100` | A100 f64 | 0.9023 (924) | [0.8826, 0.9190] | 0.252 | 644 963 |

Pooled over both cards (n=2048): `0.8975 [0.8836, 0.9099]` and
`0.8994 [0.8856, 0.9117]`. Both intervals lie **entirely below 0.94**, which makes
the 2001 policy the one pumping design in this record whose failure is certified
rather than merely observed. It is also the rare case where the 128-scenario
point estimate was accurate to half a point — the small sample was lucky, not
wrong; what it could not do was resolve a four-point margin.

Launched by `out3d_colab/cert2001_t4.bat` and `cert2001_a100.bat` (8 attempts each,
120 s apart); both provisioned on the first try this time (T4 `run-6c7dcb`,
A100 `run-93743b` — a real A100 was granted) and finished in 732 s and 522 s.
dtype is again not the story: the cards differ by 0.6 pt with overlapping
intervals, and mean cost agrees to `2e-5`.

Footgun (third variant of the Windows-path class): a Windows-style `--out` makes
the VM create ONE directory whose name contains the backslash, so the download
path must keep that backslash and use forward slashes after it —
`colab download 'content/out3d_colab\certify_2001_t4/certify_results.zip' …` —
and the local destination directory must already exist or the CLI fails locally
with `[Errno 2] No such file or directory`.


## Seed portability and float64 on GPU (2026-12-15)

- **The same seed samples the same K field only on the same LAPACK build.**
  `np.linalg.eigh` leaves eigenvector signs to the implementation, so
  numpy 2.4.6 (Colab image) and 2.5.3 (local) gave opposite signs for some
  modes of `_eig_1d` and the same seed produced a different random field.
  Fixed in `_eig_1d` (commit 37b56fd) by canonicalising each sign with
  `sign(phi @ w)`, `w = np.random.default_rng(12345).standard_normal(n)`.
  Runs before that commit reproduce per-scenario only on the Colab numpy 2.4.6
  image; their aggregate statistics are unaffected (same prior distribution).
- **float64 is not CPU-only.** The 2001 twin runs at 0.46 s/scenario in float64
  on an L4, 0.93 s/scenario on a T4, and 17.6 s/scenario on local CPU float64.
  A 2048-scenario GPU float64 certificate therefore costs ~32 min on a T4
  (or ~16 min on an L4 if it provisions; L4 had 503s too).
- Same instruction, two precisions, same seeds: local CPU float64 and Colab
  T4 float64 agreed to 13 decimals after the sign fix, which is the check to
  run before trusting any cross-machine seed comparison.


## Keep the laptop awake while a detached run is in flight (2026-12-15)

A detached Colab job lives in the VM, but `run_detached_colab.py` is what keeps
the assignment alive by polling it. If the host sleeps, the driver freezes and
the Colab assignment is pruned server-side (the grad_lo+sigma_hi re-optimisation
was lost this way: driver silent 14:06-15:28, `session_terminated` reason
`pruned`, no artifacts). The laptop uses Modern Standby (S0): ES_SYSTEM_REQUIRED
alone does not stop it, so the helper also requests ES_DISPLAY_REQUIRED and
re-asserts every 30 s. Launch `python SCRIPTS/keep_awake.py <hours>` hidden
before a long job and keep tool-call sleeps shorter than the job.
