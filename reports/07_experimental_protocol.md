# Experimental Protocol (frozen before any analysis of the confirmation partition)

Frozen: 2026-11-26, after the exploratory phase (scripts `01`–`06`) and before running `07_confirm_*.py`.
Everything below was fixed using only the **discovery partition**. Deviations are logged at the end of this file.

## 1. Partitions

| Partition | Definition | Used for |
|---|---|---|
| Discovery | first 60 % (chronological) of each room's 5-min grid | exploration, hypothesis generation, all model/hyper-parameter choices |
| Purge gap | 36 slots (3 h) after the discovery cut | discarded (prevents window overlap) |
| Confirmation | remaining ≈40 % of each room | run once, with the frozen code |

Caveat known in advance: full-series plots, the audit and the event tables of scripts `01`–`04` were computed on
*all* data before the split was defined. They informed the qualitative framing (e.g. that the two schools sit in
different ventilation regimes) but none of the thresholds or model choices below. The confirmation partition is
therefore "untouched by model selection", not "never seen". The independent test that would remove this caveat is
external data (Section 6).

Experimental unit: room (n = 12), nested in school (n = 2). Rows are not independent. Uncertainty is quantified by
(i) a cluster bootstrap over room-days (2,000 resamples) and (ii) the count of rooms (out of 12) showing the effect.
Nothing in this study supports inference about a population of schools: n = 2.

## 2. Frozen pipeline

* Grid: `prep.py` decisions D1–D3 (nearest 5-min slot, last duplicate kept, no interpolation, no outlier removal).
* Samples: 12 lags (1 h) of CO2; target C(t+h), h ∈ {5, 15, 30, 60, 120} min; windows with any missing value dropped.
* Models (fixed hyper-parameters, identical across conditions; no retuning between conditions):
  persistence; ridge (α = 1) on lag increments; histogram gradient boosting (300 iterations, lr 0.06, 31 leaves, L2 = 1);
  GRU (1 layer, 32 units, 15 epochs, Adam 1e-3, batch 512). All learn the increment C(t+h) − C(t).
* Primary metric: skill = 1 − MSE/MSE_persistence on real confirmation data. R² is reported only to show how
  uninformative it is.
* Training "worlds" (the single factor varied in the main experiment):
  real; phase-randomised (same power spectrum, random Fourier phases; 5 seeds); IAAFT (same marginal and spectrum; 5 seeds);
  time-reversed; temperature-as-CO2 (each room's temperature series affinely rescaled to that room's CO2 mean and SD).
  Test data are always the real confirmation partition.

## 3. Confirmatory hypotheses and rejection criteria

**C1 (spectrum sufficiency, linear).** Train on the other school's discovery data (leave-one-school-out), test on the
held-out school's confirmation data. Ridge trained on phase-randomised surrogates attains skill within ±0.02 of ridge
trained on real data at every horizon. *Rejected* if the 95 % bootstrap interval of the difference lies outside
[−0.02, 0.02] at any horizon.

**C2 (no nonlinear dividend from real data across schools).** Under the same design, HGB and GRU trained on real data do not
exceed the same model trained on phase-randomised surrogates by more than 0.02 skill at any horizon.
*Rejected* if the lower 95 % bound of (real − phase) exceeds 0.02 at any horizon for either model.

**C3 (clock shortcut).** Adding clock/calendar features to HGB raises skill when training rooms and test rooms coincide
(train: discovery of all rooms; test: confirmation of all rooms) and lowers it under leave-one-school-out, at h ≥ 30 min.
*Rejected* if either sign fails at h = 60 min (95 % interval excluding the predicted sign).

**C4 (protocol optimism).** For HGB lags+clock at h = 60 min: skill(random row split within discovery) >
skill(chronological, same rooms, confirmation) > skill(leave-one-school-out, confirmation).
*Rejected* if the ordering fails.

**C5 (estimator consistency depends on regime).** For data-defined decay events on school days (definition in
`07_confirm_ident.py`, frozen), the implied per-person CO2 generation g_imp = (λ_decay·ΔC_ss + Ċ)·V/(N+1) has
(a) VA median inside the physiological band 0.0025–0.0055 L/s; (b) VF median below 0.002 L/s;
(c) Spearman correlation between |log(g_imp / 0.0035)| and the pre-decay excess ΔC_ss is negative across events.
*Rejected* individually. Volume uses an assumed 3.0 m ceiling height (unreported); (a)–(b) are therefore conditional
on that assumption and a ±20 % height sensitivity is reported.

**Secondary (reported, no pass/fail):** IAAFT, time-reversed and temperature worlds; share of squared error carried by the
10 % largest true changes; per-room results; results at all horizons.

## 4. Negative results already obtained in discovery (kept, not hidden)

* H4 "conventional metrics scramble the ranking of rooms": **not supported.** Room ranks by mean occupied CO2, time above
  700 ppm, maximum, and inferred ventilation under four baseline choices are almost identical (Spearman ≥ 0.82, mostly ≥ 0.94;
  split-half reliability 0.89–0.97). Dropped as a claim.
* "Night decays are single-exponential": residual lag-1 autocorrelation ≈ 0.7–0.9 for every room; the single-zone
  constant-rate model is rejected as an exact description, not pursued as a main claim.

## 5. Multiple comparisons

Five primary hypotheses; C1 and C2 are evaluated at five horizons with an intersection rule (must hold at all), which is
conservative for the claim. No p-values are reported for C1–C4; decisions use the pre-declared interval rules.

## 6. External validation (not yet executed)

Requires an independent public dataset with measured occupancy and/or airflow. Candidates are listed in
`02_state_of_the_art.md`. Until that is run, every statement is restricted to these 12 rooms.

## 7. Deviations log

Appended 2026-11-26 after the single confirmation run.

1. **C5(c)** was specified with |log(g_imp/0.0035)|, undefined for g_imp ≤ 0. 42 of 255 discovery events and 22 of 186
   confirmation events have g_imp ≤ 0 (CO2 was still rising faster before the peak than the decay accounts for). The
   correlation is reported on events with g_imp > 0. This was decided after seeing the NaN, i.e. after unblinding.
2. **C1** wording: the rejection rule ("interval lies outside ±0.02") and the claim ("within ±0.02") are not complements.
   Both are reported: the hypothesis is not rejected at any horizon; strict equivalence (interval inside ±0.02) holds at
   15, 30, 60 and 120 min and fails at 5 min, where the interval [−0.029, −0.012] straddles the margin *in favour of the
   noise-trained model*.
3. GRU on IAAFT surrogates was run with 2 seeds instead of 5 (compute); all other conditions as specified.
4. `07_confirm_ident.py` was executed on discovery and confirmation in the same run; the event definition had not been
   tried on either partition before (the exploratory analysis used a timetable-based definition).
5. The analysis script needed one bug fix (time-zone localisation of saved timestamps) before producing any number.
