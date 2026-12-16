# EVIDENCE.md — every number in ARTICLE2

Rule: no quantitative sentence in the article without a row here. Each row
names the value, the evidence class (`single`, `multi`, `derived`, `certified`,
`measured`), the sample size or seed count, and the artifact or record it
comes from.

| Claim | Value | Class | n / seeds | Source |
|---|---:|---|---:|---|
| 1-D PINN full-grid median | 1.61e-2 | multi | 5 seeds | `TEX/formulation.tex` Table `tab:baseline_seeds`; `runs/sweeps/baseline_n5` |
| 1-D PINN full-grid IQR / min / max | 2.18e-2 / 1.17e-2 / 8.14e-2 | multi | 5 | same (spread 7.0x) |
| 1-D PINN interior median | 1.42e-2 | multi | 5 | same (IQR 2.59e-2, min 6.64e-3, max 8.16e-2, spread 12.3x) |
| 1-D PINN mean full-grid | 3.19e-2 | multi | 5 | same |
| 1-D PINN soft-penalty baseline | 2.43e-2 | single | 1 | `DOCS/Results.md` S1 |
| 1-D FNO coordinate channels | 1.99e-2 median at 250 ep (IQR 1.68e-2-2.14e-2; seed values 1.46/1.99/1.68/2.14/4.59e-2); 3.02e-2 median at 120 ep | multi | 5 | `DOCS/Conclusions.md` S5 |
| 1-D FNO original (constant input) | 0.973; output spatial std ~2e-10 | single | 1 | `DOCS/Conclusions.md` S5 |
| 1-D FNO modes 4/12/24 at 120 ep | 4.06 / 3.02 / 2.47e-2 medians | multi | 5 | `DOCS/Conclusions.md` S5 |
| 1-D FNO mean-field baseline | 0.221 | derived | — | `DOCS/Conclusions.md` S5 |
| 2-D certified policies | float64 J 433,945/434,008; float32 J 428,592/428,579; 1.2% apart | certified | 400 test each | `TEX/results_2d.tex` Table `tab:certified-policies`; `DOCS/Results.md` S2.1 |
| 2-D certificate (own continuation) | float64 1/400=0.998 [0.986,1.000]; float32 7/400=0.983 [0.964,0.991] | certified | 400 | `DOCS/Results.md` S2.2 |
| 2-D independent draw (seed 900000) | 9/400=0.978 [0.958,0.988], J 428,509 | certified | 400 | `DOCS/Results.md` S2.2 |
| 2-D independent ladder | M=100 0.960 [0.902,0.984]; M=200 0.975 [0.943,0.989]; M=400 0.978 [0.958,0.988] | certified | 100/200/400 | `DOCS/Results.md` S2.2 |
| 2-D five-policy ladder | M16: 423,041, +1.865, 0.912 [0.881,0.936] fail; accepted: 428,509, +0.616, 0.978; float64: 433,924, +0.251, 0.980; six wells: 577,917, -1.000, 1.000; nine wells: 821,250, -1.000, 1.000 | certified | 400 common draw | `TEX/results_2d.tex` Table `tab:policy-ladder` |
| 2-D three tail draws | J 428,509/428,605/428,579; CVaR +0.616/+0.254/+0.334; rel 0.978/0.975/0.978 | certified | 3x400 | `TEX/results_2d.tex` Table `tab:tail-draws` |
| 2-D plume effect (80 held-out) | peak 35.81 -> 0.433 mg/L; compliance point 17.23 -> 0.026; 1/80 -> 78/80 compliant | multi | 80 | `TEX/results_2d.tex`; `DOCS/Results.md` |
| 3-D solver gates | extrusion 1.9e-13; Thiem 8.1e-3; front 1.2% low, 0.8 dx lag; D_eff 0.24-0.31; mass ledger 1e-15 | measured | — | `TEX/results_3d.tex` Table `tab:3d-gates` |
| Paper preset policy | q*=[12.5 x4, 0 x5], sum 50 m3/d; train J 547,605.9 vs test 547,665.3 (gap 1.1e-4); rel 0.969 (124/128); mean tau 110.6 d; head margin 10.03 m; mass ledger 9.7e-15; identical on 3 machines | measured | 64/128 | `TEX/results_3d.tex`; `DOCS/3D_results.md` |
| Paper baselines | no pumping J 314,330 rel 0.000 tau 3650 CVaR 23.15; uniform half cap J 531,412 rel 0.453 tau 1996 CVaR 2.42 | measured | 128 | `TEX/results_3d.tex` Table `tab:3d-baselines` |
| Paper preset Wilson (own test) | 124/128 -> [0.922,0.988] | derived | 128 | `TEX/results_3d.tex` |
| 3-D certification n=2048 | 4-well 0.9727 [0.9647,0.9789]; 1-well M256 0.9731 [0.9652,0.9793]; 1-well M64 0.9604 [0.9511,0.9681]; paperGPU 2-well 35.16 0.9565 [0.9468,0.9646]; big 200.0 0.1963 [0.1797,0.2141] | certified | 2048 | `DOCS/certification.txt`; `TEX/results_3d.tex` Table `tab:3d-certify` |
| 3-D cross-card agreement | rel mean-cost diff <= 1.6e-4 | measured | 2048 | `DOCS/certification.txt` |
| Certificate hit counts (Appendix A) | 4-well 1992/2048; 107.11 2016/2048; replica 2022/2048; size_mid 1885/2048; 180 4737/5120; 200 4845/5120; wide box 402/2048 | certified | see row | rebuilt from reliability x n and checked against Wilson bounds in `DOCS/certification.txt`, `DOCS/certification_2001_capacity.txt` |
| Certification protocol (Appendix A) | Wilson z=1.95996; gate 0.94=1-alpha-1%; O-6 floor 0.90, cost <=20%; two cards T4 f32 600000-601023 / A100 f64 601024-602047; pooled n=2048; n=400 2-D; n=5120 2001 180/200; CVaR SE 0.21-0.47 | derived | — | `DOCS/certification*.txt`; `DOCS/2001_robustness.md`; `SCRIPTS/certify_gpu.py` |
| Small-grid re-scores | smoke 0.9995 [0.9972,0.9999]; full 0.9487 [0.9383,0.9575]; size_mid 0.9204 [0.9079,0.9314]; quick NumPy 0.9453 [0.9346,0.9544]; quick torch 0.9512 [0.9410,0.9597] | certified | 2048 | `DOCS/certification.txt`; `TEX/results_3d.tex` Table `tab:3d-small-cert` |
| size_mid readings | 0.833 (48) -> 0.930 (128) -> 0.9204 (2048) | certified | see row | `DOCS/certification.txt` |
| Larger-box policy | 200 m3/d all 9 wells; T4 0.070, A100 0.102 (n=128); certified 0.1963 [0.1797,0.2141]; J 1,098,259 vs no-pumping 307,889; clean 3279 d | certified | 128 / 2048 | `TEX/results_3d.tex` Table `tab:3d-big` |
| Basin comparison | 4-well 50.00: J 547,683 CVaR 0.103 f 5.58e5; 1-well M256 26.05: J 459,462 CVaR 0.089 f 4.67e5; 1-well M64 24.96: J 455,415 CVaR 0.214 f 5.01e5 | certified | 2048 | `DOCS/certification.txt`; `TEX/results_3d.tex` Table `tab:3d-mtrain` |
| Penalty arithmetic | 1e6*0.21^2 = 4.4e4 vs 9.2e4 gap; 4-well would win for rho_g >= 2.6e6 | derived | — | `DOCS/certification.txt` |
| m_train sweep | 64: 24.96, 0.9604, 0.214, f 5.01e5; 256: 26.05, 0.9731, 0.089, 4.67e5; 1024: 27.34, 0.9722 [0.9641,0.9785], 0.090, 4.72e5 | certified | 2048 | `TEX/results_3d.tex` Table `tab:3d-mtrain` |
| m_train 1024 starts | zero 4.654e5; capacity 7.858e5; 160 start 6.393e5 | single | 1 start each | `DOCS/certification.txt` |
| 2001 first policies | A100 f 649,731, q*=[0,0,13.28,0,0,0.39,0,50,12.5], 76.17, rel train 0.9688 (M64), test 0.8984 (M128), test J 644,915, pump 278,027, treat 355,518, res 9,047, tau 2300 d; T4 f 651,202, test J 644,920; no pumping J 149,874 rel 0.1016 | measured | 64/128 | `TEX/results_3d.tex` Table `tab:3d-2001` |
| 2001 76.17 certification | A100 policy 0.8975 [0.8836,0.9099]; T4 policy 0.8994 [0.8856,0.9117]; per card 0.8945/0.9004 and 0.8965/0.9023 at n=1024; mean J 644,949/644,971; 0.25 s/scen A100, 0.35 T4; 522 s / 732 s | certified | 2048 pooled | `DOCS/certification.txt` |
| 2001 capacity ladder | 76.17: 0.8975 [0.8836,0.9099] 644,960; 85.94: 0.8911 [0.8769,0.9039] 680,565; 90: 0.7197 [0.6999,0.7388] 695,732; 107.11: 0.9844 [0.9780,0.9889] 757,597; 112.5: 0.7979 [0.7799,0.8147] 777,722; 135: 0.8711 [0.8559,0.8849] 859,732; 137.5: 0.9873 [0.9815,0.9913] 868,470; 180: 0.9252 [0.9177,0.9321] 1,023,812; 200: 0.9463 [0.9398,0.9521] 1,096,735 | certified | 2048 (5120 for 180/200) | `DOCS/certification_2001_capacity.txt` |
| Adjacent-rung tests | 76.17->85.94 z=-0.66 p=0.509; others p=1.21e-43, 9.59e-126, 7.76e-82, 2.86e-10, 1.24e-47, 1.3e-24, 1.35e-5 | derived | pooled | `DOCS/certification_2001_capacity.txt` |
| 2001 m_train=256 | f* 758,192; q*=[0,0,0,0,0,31.95,14.98,41.16,19.03], 107.11, 4 wells; train rel 0.9883 CVaR 0.0258; test rel 0.9766 CVaR 0.1126; test J 757,534; tau 1992 d; certified 0.9844 [0.9780,0.9889]; run 3 starts x 203 evals, 29.45 s/eval, 20,323 s wall; train J 757,528.06 vs test 757,534.50 gap 8.5e-6; certificate seeds 609216-611263, 0.356 s/scen, 754 s | certified | 2048 | `DOCS/certification.txt`; `TEX/results_3d.tex` Table `tab:3d-2001-m256` |
| Replica | q*=[0,0,43.75,0,0,12.5,50,0,31.25], 137.5, f* 881,305; certified 0.9873 (2022/2048) [0.9815,0.9913], mean J 868,470; train CVaR +0.1127; test (M128) rel 0.984375, CVaR -0.154; 1 start, 140 evals, 27.578 s/eval, 4724 s; train J 868,594.1 = 501,875.0 + 363,842.906 + 823.93 + 2,052.27; hinge 12,711.7 = 1.44% of f*; last move 143.75->137.5, J 892,401->881,305; seeds 614400-616447 | certified | 2048 | `DOCS/2001_replica.md`; `DOCS/certification.txt`; `DOCS/run_diagnostics.md` |
| Replica plume | box peak 25.5 -> 4.5 mg/L; box mean below 1 mg/L after 986 d; untreated box mean decays to 3.35; final domain peak 40.5 -> 0.067; 3008x less final mass; untreated peak 12267 | single | 1 frame series | `DOCS/run_diagnostics.md`; `TEX/figs/t2001_replica_plume.png` |
| Replica search log | 3.31e8 -> 8.81e5 over 14 iters; sum_q 12.5 -> 137.5; step 12.5 -> 6.25 at eval 124 | single | 14 iters | `out3d_colab/m256b1.driver.log`; `out3d_colab/run_2001_m256_b1/diagnostics.json` |
| Full-preset plume frames | peak 97.6 -> 10.6 mg/L; mean 3.03 -> 0.39; cells above 1 mg/L 34.8% -> 10.2% | single | t=2154 d | `DOCS/FIGURES.md`; `FIGURES/fig9b_plume3d_contact.png` |
| O-6 shifts n=512 | grad+50 1.0000/-1.4%; sigma-30 0.9961/0.0%; source-30 0.9883/-14.5%; ell-40 0.9863/0.0%; ell+50 0.9727/0.0%; days+25 0.9629/+9.6%; source+30 0.9531/+14.4%; sigma+30 0.9434/-0.1%; k0-30 0.9199/+0.1%; grad-50 0.9160/+0.1% | certified | 512 | `DOCS/2001_robustness.md`; `TEX/results_3d.tex` Table `tab:3d-2001-robust` |
| O-6 refills n=2048 | grad-50 0.9287 [0.9167,0.9391]; k0-30 0.9307 [0.9188,0.9409]; sigma+30 0.9448 [0.9341,0.9539] | certified | 2048 | `DOCS/2001_robustness.md` |
| Shifted-prior re-optimisation | nominal 107.11, J 758,235, 0.9287 [0.9167,0.9391]; pinned 126.56 (+18%), J 829,007 (+9.4%), 0.9771 [0.9696,0.9827] seeds 621056-623103; free 112.50 (+5%), J 777,705 (+2.6%), 0.9697 [0.9614,0.9763] seeds 623104-625151; discarded nominal-well run 0.0752 seeds 619008-621055 | certified | 2048 | `DOCS/2001_robustness.md`; `TEX/results_3d.tex` Table `tab:3d-2001-shift-opt` |
| Level-3 cost | archive 73.9 vs 19.9 s; calibration 129.1 vs 93.4 s; evals 41 vs 57; search 5610.8 vs 5303.4 s; total 9170.8 vs 8193.5 s | measured | - | `TEX/results_3d.tex` Table `tab:3d-level3-cost` |
| FNO O-5 gate | flat: field 4.10, cost 0.198, speed 15.7x, head 0.081 m; conditioned A (w16 l2 rank4 FiLM, 120 ep, lam_rel 0.5, lam_rec 0.2): field 0.443, cost 0.0886, speed 24.8x, head 0.132 m; conditioned C (stronger losses lam_rel 2, lam_rec 0.5, lam_cost 0.5, 100 ep): field 0.502, cost 0.0681, speed 26.9x, head 0.068 m; tau 0.0012/0/0, compliance-prob 0/0/0 (coarse, p=0.9630 both); gates O3/O6 fail; 620 train / 162 test samples, modes 12x8 | measured | 162 test samples | `DOCS/surrogate.md` |
| O-5 surrogate-optimised policy | flat: sum q=200 cap, objective 7.29e7, FV mean J 1.095e6, rel 1.000; conditioned A: sum q=56.42 (well 6 48.07, well 3 4.69), objective 4.946e5, FV mean J 5.709e5, rel 1.000, 2.45 s, 13.4% gap; on same 20-scenario training archive flat is 92% costlier | measured | 20 train / 162 test | `DOCS/surrogate.md` |
| Surrogate call time | conditioned 4.5-8.8 ms vs FV 111-237 ms = 25-27x; flat best-of-three 13.2 ms vs 206.6 ms = 15.7x; 100x requires forward >=0.45-1.32 s/scenario; 2D solve ~0.15 s | measured | — | `DOCS/surrogate.md`; speedup arithmetic |
| Compute numbers | 47x batched sweep at 80x40 T4 (1.5 s vs 69 s); compiled Krylov 2.2-2.8x; A100 6.4x at 160x96; level3 1.38x; 18-candidate sweep 1.516 s fixed + 8.9 ms per scenario | measured | — | `DOCS/GPU.md`; `TEX/results_2d.tex`; `TEX/results_3d.tex` |
| 2-D/3-D precision parity | 428,592 vs 433,945 (1.2%) in 1.67 h vs 4.14 h; cross-card dJ 1e-5..1e-4 | measured | — | `DOCS/Results.md`; `DOCS/certification.txt` |

## Notes

- All DOCS paths are relative to the repository root.
- The `TEX/` numbers above are the committed archival statements; the ARTICLE2
  text lifts them and cites the DOCS artifact where one exists.
