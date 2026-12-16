# ARTICLE2 — Physics-Informed Stochastic Optimization of Pump-and-Treat Groundwater Remediation

Second article (classical five-part PhD style), separate from `ARTICLE/`
("Reusable by Construction"). Built from the repository's committed results.

## Build

```
cd ARTICLE2
make          # latexmk -pdf article.tex (requires a TeX toolchain, MiKTeX works)
make check    # build + fail on undefined refs/citations or overfull hbox > 10pt
make clean
```

The compiled draft is committed as `article.pdf` (43 pages).

## What is here

| Path | Contents |
|---|---|
| `PLAN.md` | The five-part plan, word budget, evidence gates, open decisions |
| `EVIDENCE.md` | Every number in the article: value, class, n/seeds, source |
| `SOURCE_MAP.md` | Which TEX/DOCS record each section lifts or rewrites |
| `article.tex` | Master: preamble, title, five `\input`s + appendix, bibliography |
| `sections/00-abstract.tex` | Abstract and keywords |
| `sections/01-problem.tex` | Part 1: hydrological problem, PDEs, chance constraints, cost, stochastic program |
| `sections/02-approaches.tex` | Part 2: model hierarchy, FV discretisation, KL expansion, simplifications table, optimisers, gates O0-O7 |
| `sections/03-pinn-solver.tex` | Part 3: PINN-based stochastic solver loop, PINN primitive, SAA-CVaR embedding, measured status |
| `sections/04-results.tex` | Part 4: 1-D, 2-D, 3-D, 2001 capacity ladder, replica, robustness, negative results |
| `sections/05-conclusions.tex` | Part 5: established claims, limitations, PINN gate programme, reproducibility |
| `sections/appendix_certification.tex` | Appendix A: how a policy is certified (Wilson rule, certifier, two-card protocol, limits) |
| `sections/appendix.tex` | Appendix B: seed bands, reproduction commands, notation |
| `refs.bib` | Single bibliography (natbib/plainnat) |
| `figs/` | Article-owned copies of the figures |

## Status

- Five parts + two appendices, 40 pages, 14 figures, 24 tables, 31 references.
- Every quantitative statement is tracked in `EVIDENCE.md`; the provenance of
  the certified 3-D results (finite-volume solver) versus the PINN path
  (verified in 1-D; 2-D spectral FNO failed, while a delta-baseline record surrogate passes the configured O3 with q=0-field, coarse-compliance and calibration caveats) is stated in the abstract, §3.1 and §5.
