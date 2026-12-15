# SOURCE_MAP.md — where each ARTICLE2 part comes from

`TEX/` is the archival thesis set and is not edited by this article;
`DOCS/` holds the machine-readable evidence records. This map names the
primary source of each section and what was rewritten.

| ARTICLE2 file | Primary source | Action | Notes |
|---|---|---|---|
| `sections/00-abstract.tex` | new | written | ~300 words; carries the PINN-vs-FV provenance sentence |
| `sections/01-problem.tex` | `TEX/optimization.tex` S2.1-2.5, S5-S6; `DOCS/2001_problem.txt` | lifted + condensed | equation forms kept; 2001 compliance-lattice story rewritten from the 2001 record |
| `sections/02-approaches.tex` | `TEX/optimization.tex` S2, S5-S7, S10, S11; `TEX/formulation.tex` S1-S4; `TEX/results_3d.tex` S"Model, discretization" and optimiser subsections | lifted + rewritten | simplifications table is new; gate table lifted from `tab:optgates` |
| `sections/03-pinn-solver.tex` | `TEX/formulation.tex` S4-S8; `DOCS/surrogate.md`; `DOCS/Conclusions.md` S5; `DOCS/3D_results.md`; `DOCS/GPU.md` | rewritten around the solver loop | status matrix and O-5 gate table are new compositions of existing numbers |
| `sections/04-results.tex` | `TEX/results_2d.tex`; `TEX/results_3d.tex` (results and tables); `DOCS/certification.txt`; `DOCS/certification_2001_capacity.txt`; `DOCS/2001_replica.md`; `DOCS/2001_robustness.md`; `DOCS/run_diagnostics.md`; `DOCS/Results.md`; `DOCS/3D_results.md` | lifted + rewritten | every float carries its source line; numbers matched against EVIDENCE.md |
| `sections/05-conclusions.tex` | `TEX/abstract.tex`, `TEX/conclusions.tex`, `DOCS/Conclusions.md` | new synthesis | claims mapped to §4 evidence |
| `sections/appendix_certification.tex` | `DOCS/certification.txt`; `DOCS/certification_notes.txt`; `DOCS/certification_2001_capacity.txt`; `DOCS/2001_robustness.md`; `SCRIPTS/certify_gpu.py`; `SCRIPTS/certify_ladder_report.py` | new | Appendix A: what is certified, Wilson rule and verdicts, certifier + two-card protocol, two-proportion test, limits |
| `sections/appendix.tex` | `DOCS/certification*.txt`; `DOCS/USAGE.md`; `TEX/formulation.tex` Table params | new | Appendix B: seed-band table, commands, notation |
| `refs.bib` | `TEX/*.tex` `\bibitem` blocks + `ARTICLE/refs.bib` | converted to BibTeX | 36 entries; one bibliography |
| `figs/` | `FIGURES/`, `TEX/figs/`, `SLIDES/figs/` | copied | article-owned copies; 20 PNGs |

## Deliberate differences from `TEX/`

- The article is five parts, not the thesis chapter order; the related work is
  folded into §2.1/§2.5 rather than a separate chapter.
- The PINN status is stated explicitly in §3.4/§5: 1-D verified, 2-D operator
  gate failed, 3-D certificates from the finite-volume path.
- Equations are numbered once here; `TEX/` remains the derivation archive.
- No number is introduced that is not in `EVIDENCE.md`.

## Label conventions

- Labels are unprefixed within ARTICLE2; if merged with `TEX/` or `ARTICLE/`,
  apply the `art2:` prefix first.
- Every `\ref`/`\cite` is checked by `make check`.
