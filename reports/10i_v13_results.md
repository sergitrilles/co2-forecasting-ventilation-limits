# v13 results: post hoc computations requested by the third internal review

All analyses are post hoc. Numbers come from the files named.

## 1. More surrogate realisations (scripts 56, 59; `results/seeds_v13_units.csv`, `seeds_v13_summary.csv`, `seeds_v13.txt`)
Cross-school comparison repeated with 30 phase and 30 IAAFT realisations for ridge, trees and the GRU network (GRU at 15 and 60 min; real-data GRU also with 30 training seeds). Seeds 0-4 reproduce the stored predictions of the planned analysis exactly (checked at 60 min, phase, seed 0: ridge 0.2293, trees 0.1498, GRU 0.1752). Estimand: real skill minus mean surrogate skill; interval from resampling room-days and realisations together (2,000 resamples).
- Ridge vs phase: largest absolute contrast over horizons and schools 0.027 (0.024 with the planned five realisations); vs IAAFT 0.021.
- Trees, 60 min: VA +0.103 [0.074, 0.134] vs phase and +0.011 [-0.004, 0.025] vs IAAFT; VF -0.238 [-0.426, -0.119] and -0.218 [-0.366, -0.109].
- GRU, 60 min, VA: +0.069 [0.051, 0.090] vs phase and +0.007 [-0.002, 0.016] vs IAAFT. The loss against IAAFT reported from two realisations and one training seed (-0.024 [-0.035, -0.012]) is not reproduced.
- GRU, 60 min, VF: -0.068 [-0.138, -0.012] vs phase and -0.095 [-0.152, -0.038] vs IAAFT (planned single seed: -0.012 and -0.024, intervals including zero). Mean real-data skill over 30 training seeds is 0.055; the planned seed gave 0.103.
- SD of the contrast between realisations at 15 and 60 min: at most 0.044.
Not repeated: external transfers (UPC, Aalborg), which still use three realisations, and the equivalence tests.

## 2. E5 with the exact coupled room-sensor discretisation (script 57; `results/e5_exact_v13_summary.csv`)
Exact update checked against a fine-step integration (error below 1e-4 ppm; the zero-order hold differs by 2-19 ppm on the same test). Aalto, 1,000 day-block resamples, same resamples as script 53.
- Zero-order hold: c_a 1.074 [0.979, 1.179], k 0.756, removal 0.852 [0.767, 0.947], tau 1.10 [0.48, 1.78] min, RMSE 66.55 ppm.
- Exact: c_a 1.076 [0.980, 1.185], k 0.757, removal 0.853 [0.767, 0.951], tau 1.63 [1.10, 2.33] min, RMSE 66.56 ppm.
Only the fitted lag changes.

## 3. Ratios with a denominator near zero (script 58; `results/ratio_v13_rooms.csv`, `ratio_v13.txt`)
Share of joint-day resamples with a non-positive coefficient: Aalborg B 13.3 % (with N) and 25.9 % (without), Aalborg C 5.8 % (without), Aalborg E 0.05 % (without); none elsewhere. Sums over rooms are positive in every resample, so the building-level ratio of sums is always defined (Aalborg 0.313 [0.227, 0.389]; SDU 0.871 [0.789, 0.944]). DerSimonian-Laird on signed differences (h-1): Aalborg -0.215 [-0.332, -0.098], SDU -0.132 [-0.251, -0.014], nine rooms -0.192 [-0.284, -0.099]. The difference is negative in at least 91.7 % of resamples in every room.

## 4. Verification by the external reviewer model (same day) and corrections
The reviewer confirmed the new numbers against Tables S20 and S21 and lowered its desk-rejection estimate from 55-70 % to 35-45 %. It found five reporting problems, all checked and corrected: the "5 seeds" column of S20 was wrongly described as the planned analysis for the GRU (planned GRU: one training seed, two IAAFT realisations); the 0.027 maximum occurs at 30 min, which S20 did not list (S20 now lists five horizons for ridge and trees); the resampling of the 30 real-data GRU seeds was not stated (they are resampled in the same draw, independently); the limit of the E5 coefficient at lambda*tau = 1 was not stated (the code already used it); S21 differs from the zero-shift column of S11 in the third decimal because S11 recomputes the centred difference within contiguous runs of retained samples whereas the planned analysis takes it before selecting occupied hours (now stated; pooled rows added to S21). The Discussion sentence on the GRU keeping 0.018 was replaced.
Still open from that reply: Table 4 remains the planned five-realisation analysis with the 30-realisation results alongside; length (main text 35 pages); identifiability diagnostics and propagation of reference and airflow uncertainty.

## 5. Main forecasting table rebuilt on the 30-realisation repetition (script 61)
At the author's request the two cross-school blocks of the main forecasting table (Table 4) and the transfer figure now use the 30-realisation contrasts (`tables/T_forecast_v13.tex`, `figures/v13_fig_transfer.pdf`). The planned five-realisation cross-school rows are kept unchanged as Supplementary Table S22 and the text says which is which. Unchanged and still on the planned realisations: the external blocks of Table 4 (UPC, Aalborg; three realisations), the per-room forest figure, the audit figure and the equivalence tests (Table S10).
