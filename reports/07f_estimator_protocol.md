# 07f — Post-review experiments: protocol (2026-12-05)

Honest timing note: the designs below were fixed in the script docstrings before each script was run, but this
file was written up afterwards, the same day. The thresholds of Part B (800 ppm) were changed after seeing that
≥ 1000 ppm gave too few windows; this is stated where used.

Motivation: the external review (reports/21_chatgpt_review.md) argued that (i) the failure to recover the physical
scale may come from the estimator (centred differences + OLS, "E1"), not from the data; (ii) the closed-loop
simulation compared policies with different duty cycles; (iii) results depend on the assumed baseline; (iv) the
forecasting comparison lacked an autoregressive baseline, ppm errors, episode-level evaluation, a formal equivalence
test and more training sites. Status: these analyses were specified before running them but after seeing the
first-round results, so they are **post hoc robustness analyses**, not pre-registered confirmations.

## Part A — Estimators (code 43_estimators.py, 45_output_error.py)
* E1 centred differences + OLS; E2 integrated balance over 10-min windows; E3 exact one-step NLS;
  E4 output error (OE: segment simulated from its start, NLS on observations); E5 OE + first-order sensor lag.
* Simulation (Aalto-like room, occupancy-based airflow control, truth k = 1, c_a = 1): noise 0/10 ppm, sensor lag
  0/5 min, 8 replicates. Success criterion: median c_a and k within ±0.05 of 1.
* Real data: Aalto per file and pooled, baselines p02 (daily 2nd percentile) and supply-duct CO2.
* All rooms (Aalborg 6, SDU 3, ROBOD 3, Aalto): E1 and OE, with and without N; 100 day-block bootstrap resamples.
  OE without N is reported but is misspecified by construction (no source term), so the omission comparison is
  made with E1, where Proposition 4 is an exact identity.

## Part B — Forecasting extras (44_transfer_extra.py on elcano GPU; 48_ml_extras.py)
* AR(1) mean reversion fitted on the training school; MAE and RMSE in ppm; skill on timetable-occupied targets and
  on states ≥ 800 ppm (≥ 1000 ppm gives only 65 test windows per horizon).
* Equivalence of ridge real vs phase-randomised training: margin ±0.02 skill, 90 % room-day cluster bootstrap that
  also resamples the surrogate seed (TOST at α = 0.05).
* IAAFT training world for the external transfers; leave-one-institution-out within UPC; leave-one-office-out within
  Aalborg (real, phase, IAAFT worlds; ridge, HGB, GRU; 3 seeds).

## Part C — Closed-loop simulation sweep (46_sim_sweep.py)
* Policies: closed loop (CO2 hysteresis 800/650 ppm), occupancy-scheduled, and independent schedules with the duty
  cycle matched to the closed-loop (open_c) or occupancy (open_o) policy in the same replicate.
* Noise 0/5/20 ppm × sampling 1/5/15 min × 20 replicates; E1 and OE; partial correlation of N with x·D given x.
* Prediction: omission difference grows with the partial correlation; OE with N recovers the truth.

## Part D — Baseline sensitivity (47_baseline_sensitivity.py)
* Background shifted by −100, −50, −20, 0, +20, +50, +100 ppm for every room; E1 with/without N and OE with N.
* Criterion: a conclusion is "baseline-robust" if its sign holds for all shifts within ±50 ppm.
