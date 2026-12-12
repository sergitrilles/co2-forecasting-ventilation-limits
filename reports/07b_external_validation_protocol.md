# External Validation Protocol (frozen before any model is run on the external data)

Frozen 2026-11-26. External data: Marín et al., "Study of sensor positioning and ventilation strategies in classrooms",
Zenodo 10.5281/zenodo.14621677 (CC BY 4.0), file `ieq-dataset.csv` (md5 `4e790728…`), stored unmodified in
`data/external/upc_14621677/`.

**What I had seen when writing this:** the column list, missing-value fractions, label counts, and one summary row per
session (length, dates, occupancy range, median and maximum CO2 per sensor) from `11_ext_audit.py`, plus the two small PDFs
in the record (one example plot, one room sketch). No model has been fitted or evaluated on these data.

## 1. What the external data are, and what they are not

55 measurement sessions (24 to 820 one-minute records each; most are 1–2.5 h, about ten are full school days) in
classrooms of roughly 15 schools and university buildings in Catalonia, November 2021 to June 2022, with a per-minute head
count, a metabolic-rate code and a ventilation label (none / single-sided / cross / mechanical). Several CO2 sensors per room.

They do **not** contain room volumes, measured airflow or outdoor CO2. They are short sessions, not continuous multi-week
records. The frozen forecasting protocol (one-hour history, horizons to 120 min, surrogates built from multi-week series)
therefore **cannot be run unchanged**; Section 3 states the adaptation.

## 2. Cleaning rules (fixed now)

E1. CO2 columns used: `CO2C1`, `CO2C2`, `CO2D`. `CO2R` is excluded (inconsistent scaling, 80 % missing).
E2. Any CO2 value above 5,000 is divided by 1,000 (two sessions are recorded in ppb-like units); values still outside
    300–5,000 ppm after that are set missing.
E3. Room CO2 = mean of the available used sensors at each minute.
E4. Timestamps with year 2222 are corrected to 2022.
E5. Sessions that duplicate another session (same timestamps and same room-CO2 values on ≥ 90 % of rows) are dropped,
    keeping the first by `Measure_ID`. Sessions are split at gaps longer than 90 s into segments.
E6. Site = second token of `Measure_ID` (institution). Results are reported per site as well as pooled.
E7. No other filtering.

## 3. X1 — transfer of the forecasting audit to unseen institutions

Training data: the complete records of the 12 Castellón classrooms (now that the test set is external, both partitions
are used). Training worlds: real, and phase-randomised surrogates (3 seeds). Models and hyper-parameters exactly as in the
main protocol (ridge; HGB; GRU), GRU now with 3 seeds for both worlds. Inputs: 12 lags at 5-min spacing.
Test data: external segments subsampled to 5-min spacing (all five phase offsets), horizons 5, 15, 30 and 60 min; a window
needs 65 min of history-plus-target at the shortest horizon, so short sessions contribute little or nothing.
Metric: skill over persistence. Uncertainty: cluster bootstrap over sessions (2,000 resamples), paired.

Statements to be evaluated (no pooling without the per-site table next to it):

* **X1a (implementation check, expected by Proposition 6).** Ridge real − phase within ±0.02 at each horizon.
* **X1b (open question, no directional prediction).** For HGB and GRU, report real − phase with interval, pooled and per
  site, and the number of sites with positive and negative sign. The main-study result was a reversal between two
  transfers; here the question is which sign is more common over ~10 sites with enough data.
* **X1c.** No nonlinear model exceeds ridge (real-trained) by more than 0.03 skill at any horizon, pooled.
  *Rejected* if the lower 95 % bound of (nonlinear − ridge) exceeds 0.03 at any horizon.
* **X1d.** Persistence R² and the best model's R² at 5 min, for the record.

## 4. X2 — does knowing the head count make the single-zone model identifiable in practice?

For each session with at least 60 valid minutes and a head count that varies by at least 5 persons, fit by ordinary least
squares on one-minute data smoothed with a centred 5-min mean

    Δx/Δt = a·N(t) − Σ_m λ_m · x(t) · 1[ventilation = m],     x = C − C_e,   C_e = min(420, 2nd percentile of the session),

with Δt = 5 min centred differences. `a` (ppm h⁻¹ per person) is one free constant per session and absorbs the unknown
volume and the emission rate; λ_m is one air-change rate per ventilation label present for at least 15 min.

Pre-specified statements:

* **X2a (admissibility).** In at least 70 % of eligible sessions, a > 0 and every λ_m > 0. *Rejected* below 50 %.
* **X2b (label consistency).** Over all within-session pairs of labels with the expected order
  none < single-sided < cross, the estimated λ follows the expected order in at least 70 % of pairs.
  *Rejected* if the share is not above 50 % (one-sided binomial test at 0.05 fails).
* **X2c (physical plausibility).** Taking 4.5 mL/s per person at 1.2 met as a nominal value (to be checked against
  Persily & de Jonge 2017), the implied volume V[m³] = g[m³/h]·10⁶ / a[ppm/h per person] = 16,200 / a has a median
  between 100 and 400 m³ over sessions with a > 0. *Rejected* otherwise. This depends on the nominal g and is the weakest item.
* **X2d (what the head count buys).** Refit without N (a = 0). Report the change in residual variance and in the λ
  estimates. No pass/fail: this quantifies Proposition 4 on data with ground truth.

Sensitivity (reported, not pre-specified as pass/fail): C_e = 400 and C_e = session minimum; each sensor separately.

## 5. Known weaknesses, stated in advance

Short sessions; ventilation labels are categorical and say nothing about opening area or wind; mode changes and
occupancy changes often coincide (the same behavioural confounding discussed in the main study); no volume; a different
sensor type and season from the training data; I chose the regression form after seeing the session summary table.
