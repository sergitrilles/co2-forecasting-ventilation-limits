# External Validation Results

> **Note after the robustness checks (`10c_robustness.md`, post hoc).** Resampling institutions instead of sessions:
> the trees' gain from real data stays above zero only at 5 and 15 min and touches zero without ETSEIB; the GRU's gain is
> not distinguishable from zero at any horizon. The 5-min advantage of both nonlinear models over ridge survives
> (trees +0.046 [0.007, 0.073], GRU +0.045 [0.027, 0.060]). Read X1b below with this qualification.

Data: UPC classroom dataset, Zenodo 10.5281/zenodo.14621677 (53 sessions after removing 2 duplicates, 14 institutions,
one-minute records with head counts and ventilation labels). Protocol: `07b_external_validation_protocol.md`, written before
any model was run on these data. Scripts: `ext.py`, `12_ext_forecast.py`, `13_ext_identifiability.py`, `14_ext_analyze.py`.
Outputs: `results/ext_*`.

## Summary

| | Statement | Outcome |
|---|---|---|
| X1a | Ridge trained on real rooms within ±0.02 of ridge trained on noise | Holds at 15, 30, 60 min. At 5 min noise is better by 0.023 [0.017, 0.026]: outside the margin, in favour of noise |
| X1b | Do nonlinear models gain from real training data? (open) | **Yes, in most institutions.** Trees: +0.089 [0.031, 0.129] at 5 min, +0.066 [0.032, 0.087] at 15 min; real better in 7–9 of 10–13 sites. GRU: +0.029 [0.004, 0.047] at 5 min, +0.094 [0.012, 0.143] at 60 min; 4–7 sites |
| X1c | No nonlinear model exceeds ridge by more than 0.03 | **Rejected at 5 min**: GRU − ridge = +0.045 [0.032, 0.059]. Not rejected at 15–60 min; trees are worse than ridge at 30 min (−0.041 [−0.077, −0.005]) |
| X1d | R² at 5 min | Persistence 0.973; ridge 0.978 |
| X2a | With head counts, estimates are physically admissible in ≥ 70 % of sessions | Supported, narrowly: 31 of 42 (74 %) |
| X2b | Estimated air-change rates follow the ventilation labels | **Supported.** 32 of 35 within-session pairs in the expected order (91 %; one-sided binomial p < 0.001) |
| X2c | Implied room volume has a plausible median (100–400 m³) | Formally met (398 m³) but **not robust**: IQR 260–1,756 m³; median 527 m³ with the alternative baseline. Treat as failed |
| X2d | What the head count buys | Without it, fitted air-change rates are negative in 9 of 9 sessions labelled "no ventilation", 19 of 28 "single-sided", 5 of 30 "cross"; median R² falls from 0.31 to 0.02 |

## X1. Forecasting transferred to institutions never seen

Trained on all twelve Castellón classrooms; tested on external sessions subsampled to 5-min spacing.

| Horizon | Windows | Sessions | Sites |
|---|---|---|---|
| 5 min | 7,089 | 47 | 13 |
| 15 min | 6,602 | 43 | 11 |
| 30 min | 5,927 | 37 | 10 |
| 60 min | 4,797 | 27 | 10 |

Skill over persistence (pooled), and real − noise with 95 % cluster-bootstrap interval over sessions:

| Horizon | Model | Trained on real | Trained on noise | Real − noise | Sites where real is better |
|---|---|---|---|---|---|
| 5 min | Ridge | 0.173 | 0.196 | −0.023 [−0.026, −0.017] | 2 of 13 |
| | Trees | 0.219 | 0.130 | +0.089 [0.031, 0.129] | 9 of 13 |
| | GRU | 0.218 | 0.189 | +0.029 [0.004, 0.047] | 4 of 13 |
| 15 min | Ridge | 0.124 | 0.142 | −0.018 [−0.024, −0.009] | 2 of 11 |
| | Trees | 0.155 | 0.088 | +0.066 [0.032, 0.087] | 7 of 11 |
| | GRU | 0.123 | 0.107 | +0.016 [−0.033, 0.081] | 6 of 11 |
| 30 min | Ridge | 0.102 | 0.116 | −0.013 [−0.018, −0.003] | 3 of 10 |
| | Trees | 0.061 | 0.034 | +0.028 [−0.032, 0.074] | 8 of 10 |
| | GRU | 0.099 | 0.056 | +0.043 [−0.022, 0.131] | 6 of 10 |
| 60 min | Ridge | 0.195 | 0.195 | −0.000 [−0.007, 0.002] | 5 of 10 |
| | Trees | 0.129 | 0.046 | +0.083 [−0.005, 0.137] | 8 of 10 |
| | GRU | 0.220 | 0.127 | +0.094 [0.012, 0.143] | 7 of 10 |

Per-site skill at 30 min is in `results/ext_forecast_by_site_30min.csv`. It ranges from −1.02 (one session at Institut
Escola Pere Lliscat, all models worse than persistence) to +0.34.

Reading.
1. The linear result replicates, including the small systematic advantage of noise at short horizons that the internal
   review attributed to gap handling.
2. **The main study's pooled conclusion "nonlinear models gain nothing from real classrooms" does not replicate.** On
   external institutions, trees and the recurrent network trained on real classrooms beat their noise-trained
   counterparts in most sites. In the main study this happened in one of two transfers. The negative transfer
   (Vall d'Alba → Vilafamés) now looks like the exception, though that judgement rests on one more dataset.
3. The gain is modest (0.03–0.09 skill), and against the linear model it is only clear at 5 min (+0.045) and for the GRU
   at 60 min (+0.026 [0.009, 0.052]).
4. What stands in both datasets: R² at short horizons is persistence; the linear model needs only a spectrum; nonlinear
   models learn something beyond it.

## X2. Identifiability with measured head counts

42 eligible sessions in 13 institutions. Model: dx/dt = a·N − λ_m·x, one a per session, one λ per ventilation label.

Median fitted air-change rate (h⁻¹): no ventilation 0.68 (9 sessions), single-sided 0.77 (28), cross 2.02 (30),
mechanical 1.11 (4). Results are stable under the two alternative outdoor baselines (admissible 76 %; ordered pairs 91–94 %).

This is the first analysis in the project with ground truth, and it supports Proposition 4: the head count is what
turns a CO2 record into information about ventilation. With it, the ranking of ventilation states is recovered. Without
it, the same regression returns negative air-change rates in most sessions.

What it does not support: absolute values. The scale `a` implies a room volume with an interquartile range of
260–1,756 m³ for ordinary classrooms. The order of ventilation states is identified; the magnitude of ventilation is not
reliably identified from these sessions. The fit explains a median of 31 % of the variance of the rate of change.

## Caveats specific to this validation

* Sessions are 1–8 h. Windows need 65 min of data, so long sessions dominate, and ETSEIB contributes 18 of 37 sessions at 30 min.
* Near-duplicate sessions remain that the frozen 90 % rule did not catch (e.g. two "St Julia 4to" sessions; overlapping
  "10.15" sessions on 25 May 2022). They inflate the session count and the number of ordered pairs in X2b.
* Different sensors, one-minute logging subsampled to five minutes, winter and spring instead of late spring.
* Ventilation labels are categorical; changes of label and of occupancy often coincide.
* The regression form was chosen after seeing a one-line summary per session, before fitting anything.
* The nominal 4.5 mL/s per person is unverified.
