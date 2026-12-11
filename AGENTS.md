# AGENTS.md — read this before touching anything

Thesis repo: stochastic 3D groundwater pump-and-treat optimization + PINN/FNO
surrogates. Compute is **paid for on Google Colab**. The laptop you are running
on has ~8 GB of RAM and typically **1–2 GB free**. That combination is the
single most expensive mistake available in this repo, so it is rule 0.

---

## Rule 0 — never run a heavy simulation locally

**All simulation work happens on a Colab runtime. Never on this machine.**
Not "small", not "just to check it starts", not "one evaluation". The laptop
thrashes for an hour and dies, or finishes slowly enough to look like a result.

Heavy means any of:

| knob | local cap | why |
| :--- | ---: | :--- |
| grid cells | **8,192** | `paper` = 4,096; `paperGPU` = 32,768; `level3` = 262,144 |
| `m_train` | **16** | `full` = 24, `paper` = 64 |
| scenarios scored | **256** | certification is 1,024–2,048 per part |
| search starts | **1** | multi-start is 3 on every paper preset |

Local is allowed only for: `--preset smoke` (216 cells, seconds), `--preset
quick` (1,000 cells, ~1 min), unit tests, import/CLI checks, plotting from
artifacts already on disk, and `SCRIPTS/certify_gpu.py --card local
--scenarios 128` (scoring, not searching).

This is enforced in code, not by good intentions: `local_guard.py` exits with
status **3** and prints a BLOCKED banner. It is wired into
`full3D_colab_run.run`/`.main`, `run_full3d.py`, `SCRIPTS/pyomo_opt.build`
(hence `nlp3d`), `SCRIPTS/certify_all.py` and `SCRIPTS/certify_gpu.py`.
`tests/test_local_guard.py` pins the thresholds.

- Do **not** edit the thresholds to make a local run pass. That is the bug.
- `TESIS_ALLOW_LOCAL_HEAVY=1` is a deliberate one-shot exception for a watched,
  measured launch. Needing it twice means the job belongs on Colab.
- If a task looks like it needs a heavy run, say so and hand over the launch
  command instead of running it.

Check any job before launching:

```bash
python local_guard.py --preset paperGPU_2001   # verdict + reason
```

Launch it on a runtime instead:

```bash
python colab_runner.py full3D_colab_run.py --gpu T4 -- --preset <preset>
python SCRIPTS/run_detached_colab.py --gpu T4 --dtype float32 \
    --preset <preset> --budget 175 --out out3d_colab/run_<tag>
```

Detached is the norm for anything over ~10 min: a dropped websocket kills a
streamed run, and the VM keeps burning the session for nothing. Pass
`--batch-chunk` / `--flow-chunk` on `paperGPU` and above — the T4 has 16 GB and
the compiler does not warn you before the OOM.

## Cheap things that are fine locally

- `python -u tests/run_tests.py` — the suite; no simulation. `--strict` to make
  skips fail, `--min-tests 250` for the CI gatekeeper's bar.
- `python -m compileall -q .`, `python script.py --help`, argparse checks.
- Reading `out3d_colab/**/metrics.json`, `results.json`, zips already downloaded.
- Regenerating figures/tables from artifacts (`SCRIPTS/certify_ladder_report.py`,
  `SCRIPTS/build_tex.py`, `make fig`).

## Exit codes

`0` ok · `2` usage/preflight · **`3` blocked by `local_guard`** · `124` timeout ·
`143` SIGTERM (a wall-clock cap, not a crash). A "no output" run is stdout
buffering: use `python -u`.

## House rules

1. **Every result is written down.** A number that matters goes into a
   `DOCS/*.md` (with the seeds, the card, the dtype and the held-out interval)
   and, if it belongs in the thesis, into `TEX/*.tex`. An artifact with no doc
   entry is a note, not a result.
2. **Held-out seeds are disjoint.** Bands are recorded per certificate; never
   reuse a seed range that already appears in `DOCS/certification*.txt`.
3. **Never commit `.telegram.json`**, tokens, or `out3d_colab/` (gitignored
   scratch). Commits are small and message-per-claim; `git log` is the record.
4. **`full3D_colab_run.py` is the single solver.** Don't fork a copy for a
   quick experiment — scripted entry points import it.
5. **Don't "simplify" chunking away.** `--batch-chunk`, `--flow-chunk` and the
   residual chunking in `inspect_residual.py` are what make the runs fit.

## Two agents may be running at once — assume one already is

This repo is worked on by more than one agent session, sometimes within the
same hour. The failure mode is not a merge conflict; it is a commit that hides
the other session's half-finished edit under your message.

1. **Stage by path, never `git add -A` / `git add .`** while another session is
   live. Name your files:

   ```bash
   git add local_guard.py tests/test_local_guard.py DOCS/HUMAN.md
   git commit -m "..."
   ```

   `git add -A` is only safe when `git status` shows nothing but your own files.
   Check that line before you stage.
2. **Check for commits you did not make** before and after committing
   (`git log --oneline -5`). If your files landed under someone else's message,
   say so in a follow-up commit rather than rewriting history — the other
   session may already reference those objects.
3. **Never rebase, amend, reset or squash history** while another session is
   live. No `git push --force`. A confused `git log` is cheaper than a lost run.
4. **One file, one owner at a time.** If you must edit a file another session is
   likely inside (`full3D_colab_run.py`, `DOCS/certification.txt`), re-read it
   immediately before writing and keep the edit minimal.
5. **Don't disturb a live job.** An in-flight run is named in the doc that
   pre-registers it (`DOCS/2001_replica.md` and friends). Don't edit its preset,
   its seed band, or the flags it was launched with while it is in flight.

## Where to catch up

`DOCS/HUMAN.md` (orientation + gotchas) → `DOCS/certification.txt` (what is
certified and at what interval) → `DOCS/GPU_runs_Colab.md` (launch history,
failure modes) → `ARTICLE/SOURCE_MAP.md` (claim → source) → `BRANCHING.md`.
