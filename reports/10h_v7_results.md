# 10h — v7 results (second internal review; 2026-12-05)

Response to `reports/23_chatgpt_review_v6.md`. All analyses are post hoc. Numbers come from the files named; the list of
numbers quoted in the manuscript is `results/v7_numbers.txt` and `results/v7_stats.txt`.

## 1. Input alignment in the simulation (reviewer point 4.2) — a real defect, fixed
* The generator advances x[t-1] -> x[t] with (N[t], D[t]); the v6 logger stored the inputs one minute early.
* v6 alignment, noise-free, 1-min: RMSE at the true parameters 2–10 ppm; OE c_a 1.01–1.07, λD 3.06–3.24 (`sim_sweep_v6align.csv`).
* Aligned (`46_sim_sweep.py`, `sim_sweep.csv`): residual at truth 3e-13; OE returns truth exactly at 1 min; cell medians
  c_a 1.00–1.02, λD 3.00–3.08 over all policies, noise levels and sampling intervals (largest at 15 min).
* E1 with N under DCV: 2.82 / 2.22 / 0.97 h⁻¹ at 1 / 5 / 15 min (truth 3.0).

## 2. Frisch–Waugh decomposition (4.1)
* Δ = −ã·ρ·σ(N⊥)/σ(xD⊥) holds to 5e-15 in all 720 runs. corr(ρ, Δ) = −0.94 overall; −0.998 / −0.996 / −0.990 within
  1 / 5 / 15-min sampling. ρ alone does not fix the size: occupancy policy ρ 0.92→0.89 while Δ −3.44→−1.79 (ã attenuated).
* 5 min, 5 ppm: DCV −1.65 [−1.72, −1.61], occupancy −2.82 [−2.84, −2.79], independent −0.28 / −0.30.

## 3. Output-error estimator v7 (`oe7.py`, `52_oe_v7.py`; 4.3–4.5, 4.8)
* Free initial state per segment (profiled), explicit bounds, diagnostics, 1,000 day resamples drawn jointly per building.
* Aalto: E1 c_a 0.76 [0.71, 0.82], k 0.45 [0.39, 0.54]; OE c_a **1.00 [0.92, 1.09]**, k 0.70 [0.61, 0.79], λ0 0.28 [0.08, 0.49];
  total removal / measured: OE 0.79 [0.72, 0.87], E1 0.55 [0.50, 0.62]; E5 c_a 1.07 [0.98, 1.18], k 0.76, removal 0.85, τ 1.1 min.
  (v6 values 1.03 / 0.72 used a fixed initial state and 100 resamples; superseded.)
* Bound on a: not active in Aalto, SDU; ROBOD at bound in 24–32 % of resamples, and near zero without the bound (0.013, −0.009, 0.002).
* Alignment ±1 step: Aalto c_a 0.97–1.04. Supply-duct baseline (rows with duct CO2): 1.07 with the −dCe/dt term, 1.02 without; p02 on the same rows 1.09.
* Per file: c_a 0.95 / 1.03 / 1.28, k 0.75 / 0.55 / 0.97; r(N,Q) −0.09 / 0.18 / 0.78 (`aalto_files.csv`).
* Leave-one-day-out (50 fits): c_a 0.97–1.02, k 0.67–0.73; held-out RMSE 72.0 ppm vs 69.8 in sample vs 86.5 with E1 parameters; OE better on 32/50 days.
* SDU OE c_a 0.15 [0.12, 0.20], 0.30 [0.00, 0.46], 0.08 [0.03, 0.29]; not robust to baseline or to the initial-state treatment (v6: 0.18–0.37).
* ROBOD OE c_a ≤ 0.01; OE airflow coefficient not determined (ROBOD 3: −8.4, interval to the bound).
* Baseline shifts: omission difference negative in all nine DCV rooms and Aalto within ±50 ppm; flips in five offices at +100. Aalto OE c_a 0.97–1.02 within ±50.

## 4. Statistics (`54_stats_v7.py`)
* UPC ordering 32/35: Wilson 78–97 %; session-clustered 81–100 % (23 sessions; 20 with all pairs ordered); institution-clustered 81–100 %.
* Joint-day building bootstrap (E1): Aalborg ratio of summed coefficients 0.31 [0.23, 0.39], mean difference −0.22 [−0.25, −0.19] h⁻¹;
  SDU 0.87 [0.78, 0.94], −0.14 [−0.24, −0.06]; between-room correlation of bootstrap differences 0.09 and 0.20.
* LOIO / LOOO full tables: `v7_loo_summary.csv` (Supplementary Table S15). UPC ridge real − phase +0.04 with unit-bootstrap intervals including zero.
* Surrogate fidelity (`v7_surrogate_fidelity.csv`): UPC series are short (median 89 points); ACF difference 0.13 (Castellón 0.03, Aalborg 0.001);
  surrogate-moment coefficients lose 0.04 skill on real UPC windows (0.237 vs 0.275) — this verifies the explanation that v6 left untested.
* Sensor co-scaling slope 0.92, session-clustered CI 0.58–1.32. TOST VF 5 min: 90 % interval −0.0197 to −0.0063, strictly inside ±0.02.

## 5. Not done
* No new datasets, estimators or models (as the reviewer advised). Fig. 8a was kept in the main text.
* Mikala et al. (2026) verified in Crossref only; full text not read.
