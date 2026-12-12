# 10g — Post-review results (protocol 07f; 2026-12-05)

All numbers come from `results/` files named below. Post hoc robustness analyses, not pre-registered.

## A. Estimators — the main correction to the paper

**Simulation (`estimators_sim.csv`, Aalto-like room, truth c_a = k = 1, median of 8 replicates)**

| Condition | E1 diff+OLS | E2 integrated | E3 one-step | E4 output error | E5 OE + lag |
|---|---|---|---|---|---|
| no noise, no lag | 0.94 / 0.93 | 0.97 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 | 1.04 / 1.04 |
| 10 ppm noise, no lag | 0.92 / 0.92 | 0.97 / 0.97 | 1.38 / 1.43 | **1.00 / 1.00** | 1.04 / 1.05 |
| 10 ppm noise, 5-min sensor lag | 0.57 / 0.52 | 0.65 / 0.61 | 0.86 / 0.87 | 0.79 / 0.77 | **1.00 / 1.00** (τ̂ = 5.0 min) |

(c_a / k.) E1 is biased low even in the ideal case; a first-order sensor lag biases every estimator except E5.

**Aalto (`estimators_aalto.csv`, all files, p02 baseline)**: E1 c_a 0.75, k 0.44 → E4 c_a 1.01, k 0.70 → E5 c_a 1.08,
k 0.76 (τ̂ ≈ 1.2 min). With the supply-duct baseline: E4 c_a 1.02, k 0.68. Per file, E4 c_a = 0.95 / 1.02 / 1.29 and
k = 0.75 / 0.54 / 0.98 (training 1 / training 2 / ventilation test). The emission scale **is** recovered by the output
-error estimator; the airflow coefficient stays below 1 (0.54–0.98, file-dependent), consistent with imperfect
mixing or sensor placement but not uniquely attributable.

**All rooms, 100 day-block bootstrap (`output_error.csv`, `output_error_summary.txt`)**

| Room | E1 coef. with N | OE coef. with N | E1 omission difference | E1 c_a | OE c_a |
|---|---|---|---|---|---|
| Aalborg A–F (damper) | 0.06–0.51 | 0.23–0.99 | −0.04 to −0.45 (5/6 CI < 0; B: [−0.091, 0.003]) | — | — |
| SDU 1–3 (damper) | 0.93–1.33 | 0.10, −0.12, 0.90 (very wide CIs) | −0.06, −0.10, −0.27 (only SDU 3 CI < 0) | 0.07–0.12 | 0.18–0.37 |
| ROBOD 3–5 (Q/V) | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 | 0.00–0.10 |
| Aalto (Q/V) | 0.46 [0.40, 0.53] | 0.72 [0.63, 0.79] | −0.23 [−0.31, −0.16] | 0.76 [0.71, 0.83] | **1.03 [0.94, 1.09]** |

Reading: (1) the estimator explains the Aalto scale deficit; (2) in SDU and ROBOD even OE recovers only 0–37 % of
the reference emission, so there the limitation is in the data (volume, mixing, sensor placement, weak occupancy
signal), not only the estimator; (3) the omission difference (Proposition 4) is a property of the regression and is
unchanged.

## C. Closed-loop simulation sweep (`sim_sweep.csv`, 20 replicates per cell; truth λD = 3.0)

* Duty cycles matched: closed 0.172 vs open_c 0.172; occupancy 0.190 vs open_o 0.190.
* E1 with N degrades with sampling interval: λD ≈ 2.9 (1 min), 2.4 (5 min), 1.1–1.5 (15 min). OE with N recovers
  λD = 3.04–3.32 and c_a = 1.01–1.09 in every cell (all policies, noise 0/5/20 ppm, sampling 1/5/15 min).
* Omission difference (E1, 5 min, median [5–95 %]): closed −1.71 [−1.78, −1.65]; occupancy −3.04 [−3.08, −2.87];
  open_c −0.31 [−0.48, −0.17]; open_o −0.32 [−0.50, −0.17]. Median partial correlation of N with x·D given x:
  0.48, 0.92, 0.14, 0.14. Across all 720 cells, corr(partial correlation, omission difference) = −0.94.
* Correction to the paper: with matched duty cycles the independent schedule still shows a small negative
  difference (−0.3), not zero; the effect is graded by the partial correlation, as Proposition 4 says.
* OE without N cannot represent rises (no source term) and is not a meaningful comparison.

## D. Baseline sensitivity (`baseline_sensitivity.csv`)

* E1 omission difference keeps its sign (negative) in all 6 Aalborg rooms, all 3 SDU rooms and Aalto for every
  shift within ±50 ppm; at +100 ppm it flips in 5 Aalborg rooms (a background 100 ppm above the daily 2nd
  percentile makes much of the night excess negative, which is implausible). ROBOD stays ≈ 0.
* OE emission scale in Aalto: 0.99–1.04 within ±50 ppm (0.94–1.05 within ±100). E1: 0.73–0.76.
* OE damper coefficients in Aalborg and SDU are **not** baseline-robust (e.g. AAL_C 0.13 → 3.36 from −50 to +50 ppm;
  SDU 1 changes sign). The damper datasets can support the sign of the omission difference, not the magnitude of
  the damper effect.

## B. Forecasting extras (`ml_extras.txt`, `ml_extras_ppm.csv`, `ml_extras_subsets.csv`)

* **AR(1) mean reversion** (two parameters per horizon) matches ridge: skill at 60 min 0.258 vs 0.261 (VA test) and
  0.186 vs 0.172 (VF test); at 120 min 0.346 vs 0.350 and 0.284 vs 0.278. The linear models learn little beyond mean
  reversion.
* ppm errors at 60 min (MAE): persistence 38.5 / 29.4; AR(1) 41.4 / 33.1; ridge 41.0 / 33.5; HGB 38.6 / 33.9;
  GRU 40.9 / 29.5 (VA / VF test). RMSE at 60 min: persistence 103.5 / 71.7, ridge 89.0 / 65.2. Models reduce
  squared error (large errors) but not absolute error: the gain is concentrated in a few large changes.
* Occupied targets (timetable, ~930 windows per school and horizon): skill is lower than overall (ridge 60 min 0.169
  / 0.110; at 5–30 min ≈ 0 or negative in VF). States ≥ 800 ppm (63–169 windows): skill is higher (ridge 60 min 0.62
  / 0.56) because mean reversion from high levels is predictable.
* **Equivalence of ridge real vs phase training (±0.02, 90 % CI incl. seed)**: shown in 5 of 10 horizon × school
  cells. All differences lie within −0.024 to +0.024 and the 90 % intervals within −0.035 to +0.055. C1 must be
  stated as "differences of at most ~0.02–0.05 in skill", not as formal equivalence.
* **IAAFT, cross-school** (`real_minus_surrogate_by_school.csv`): trees VF→VA 60 min real − phase +0.086, real − IAAFT
  +0.008 [−0.028, 0.054]; VA→VF −0.240 vs −0.189 [−0.398, −0.054]. GRU VF→VA 60 min: +0.055 vs phase, −0.024
  [−0.035, −0.012] vs IAAFT. The nonlinear "gain" from real data is mostly the marginal distribution; the loss remains.
* **IAAFT, external** (`transfer_extra.csv.gz`, elcano GPU, 3 seeds): UPC trees 60 min real − IAAFT −0.026
  [−0.116, 0.051] (vs +0.083 against phase); Aalborg GRU 60 min +0.015 [−0.057, 0.071] (vs +0.254 against phase).
* **Leave-one-institution-out within UPC** (10 institutions with ≥50 test windows; 8 at 30 min): pooled skill of
  real-trained ridge 0.32 / 0.21 / 0.16 (5 / 15 / 30 min); ridge real − phase +0.04 at every horizon (positive in 5 of
  10, 5 of 10, 5 of 8 institutions). The linear check of Proposition 3 does not hold here. A plausible reason, not tested:
  UPC sessions are short (median 128 min), so end effects of the circular surrogate change the autocovariance. Trees trained on real UPC data were
  worse than trees trained on surrogates (real − phase −0.06 / −0.14 / −0.23), positive in only 2–4 institutions.
* **Leave-one-office-out within Aalborg** (6 offices, 3 seeds per surrogate): pooled skill of real-trained trees 0.035 /
  0.042 / 0.050 / 0.067 (5 / 15 / 30 / 60 min), GRU 0.037–0.064, ridge 0.014–0.049; all six held-out offices positive from
  15 min for trees and GRU. Ridge real − phase < 0.001 (Proposition 3 holds for long records). Nonlinear real − phase
  +0.02 to +0.03; real − IAAFT +0.05 to +0.07. Within one building, real temporal structure helps modestly.
