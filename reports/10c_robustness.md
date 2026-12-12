# Robustness Checks (post-review, not pre-specified)

These analyses answer open issues 4, 5, 7 and 15 of `15_adversarial_review.md`. None was pre-registered, so they can
weaken a claim but cannot add a confirmatory one. Scripts: `code/15_robustness.py` (A–C) and `code/16_capacity_sweep.py`
with `code/17_sweep_analyze.py` (D). Outputs: `results/robust_*.csv`, `results/robustness.txt`, `results/capacity_sweep*`.

## A. Gap handling (issue 4)

Ridge skill on the confirmation data of the other school. "Dropped" is the original pipeline: training windows containing
a missing value are discarded. "Filled" interpolates the gaps before building windows. "Re-imposed" puts the original
missing pattern back into the surrogate, as in the main study.

| Test school | Training data | 5 min | 15 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|---|---|
| VA | real, dropped | 0.028 | 0.085 | 0.163 | 0.261 | 0.350 |
| | real, filled | 0.049 | 0.099 | 0.168 | 0.258 | 0.346 |
| | noise, re-imposed | 0.052 | 0.102 | 0.171 | 0.263 | 0.347 |
| | noise, filled | 0.048 | 0.099 | 0.169 | 0.259 | 0.346 |
| VF | real, dropped | 0.006 | 0.025 | 0.065 | 0.172 | 0.278 |
| | real, filled | 0.028 | 0.044 | 0.072 | 0.172 | 0.281 |
| | noise, re-imposed | 0.019 | 0.024 | 0.042 | 0.148 | 0.249 |
| | noise, filled | 0.028 | 0.045 | 0.072 | 0.172 | 0.281 |

With matched handling (both filled), real and noise agree to within 0.001 at every horizon and in both schools, which is
what Proposition 6 predicts. The small advantage of noise at 5 min in the main study and in the external data is an artefact
of unequal gap handling: filling doubles the number of training windows (about 25,100 against 11,900) and that helps at
short horizons. Reviewer issue 4 is confirmed.

## B. Sensor baseline anomalies (issue 15)

Room-days whose 01–06 h median deviates by more than 40 ppm from that room's median night level were set to missing in
both training and test data: 28 of 297 room-days (0–7 per room; most in VF_06 and VF_02). The 40 ppm threshold is a crude,
post-hoc choice, applied to all data including the confirmation partition. Surrogate seeds differ from the main study, so
the "all data" rows do not reproduce the main-study numbers exactly.

| Horizon | Test school | Model | Real − noise, all data | Real − noise, anomalous days removed |
|---|---|---|---|---|
| 15 min | VA | Ridge | −0.018 | −0.002 |
| | VA | Trees | +0.024 | +0.035 |
| | VF | Ridge | −0.002 | −0.007 |
| | VF | Trees | −0.137 | −0.293 |
| 60 min | VA | Ridge | −0.004 | +0.009 |
| | VA | Trees | +0.079 | +0.082 |
| | VF | Ridge | +0.011 | +0.003 |
| | VF | Trees | −0.277 | −0.350 |

No sign changes. If anything, the reversal between the two transfers becomes larger. The baseline steps are not what drives it.

## C. More conservative uncertainty (issue 7)

**Between the two schools.** Real minus phase-noise skill, with 95 % intervals from a bootstrap over room-days (as reported)
and over school-dates (all rooms of a school on the same day resampled together; 11–12 clusters per school).

| Model | Test | Horizon | Real − noise | By room-day | By school-date |
|---|---|---|---|---|---|
| Trees | VA | 30 min | +0.073 | 0.041 to 0.099 | 0.037 to 0.112 |
| | VA | 60 min | +0.086 | 0.058 to 0.113 | 0.046 to 0.115 |
| | VF | 30 min | −0.238 | −0.449 to −0.106 | −0.405 to −0.126 |
| | VF | 60 min | −0.240 | −0.435 to −0.123 | −0.404 to −0.122 |
| GRU | VA | 60 min | +0.055 | 0.037 to 0.073 | 0.034 to 0.072 |
| | VF | 30 min | −0.109 | −0.184 to −0.058 | −0.183 to −0.058 |
| | VF | 60 min | −0.012 | −0.069 to 0.032 | −0.069 to 0.057 |
| Ridge | VF | 60 min | +0.022 | 0.010 to 0.043 | 0.007 to 0.077 |

The intervals barely widen and every conclusion about sign survives. The reversal between the two transfers is not an
artefact of the clustering unit. (It is still one pair of transfers.)

**External institutions.** Intervals from a bootstrap over sessions (as reported), over sites (10–13 clusters), and over
sites after removing ETSEIB, which contributes about half of the sessions.

| Model | Horizon | Real − noise | By session | By site | Without ETSEIB, by site |
|---|---|---|---|---|---|
| Trees | 5 min | +0.089 | 0.028 to 0.129 | **0.023 to 0.125** | +0.095 (−0.000 to 0.133) |
| | 15 min | +0.066 | 0.029 to 0.087 | **0.025 to 0.084** | +0.057 (−0.002 to 0.073) |
| | 30 min | +0.028 | −0.031 to 0.077 | −0.054 to 0.091 | +0.005 (−0.098 to 0.048) |
| | 60 min | +0.083 | 0.001 to 0.137 | −0.012 to 0.161 | +0.061 (−0.056 to 0.102) |
| GRU | 5 min | +0.029 | 0.003 to 0.047 | −0.030 to 0.050 | +0.015 (−0.043 to 0.038) |
| | 15 min | +0.016 | −0.035 to 0.083 | −0.064 to 0.093 | −0.019 (−0.075 to 0.051) |
| | 30 min | +0.043 | −0.018 to 0.132 | −0.064 to 0.155 | +0.002 (−0.131 to 0.080) |
| | 60 min | +0.094 | 0.014 to 0.145 | −0.013 to 0.168 | +0.069 (−0.061 to 0.115) |

This changes the external conclusion. Clustered by institution, only the trees at 5 and 15 min have intervals that exclude
zero, and without ETSEIB even those touch zero. The GRU's gain from real data on external institutions is **not
established**: it depends on one institution. What survives is a modest, consistently positive point estimate for trees at
short horizons (positive in 7–9 of 10–13 sites), with weak statistical support.

## D. Capacity and tuning sweep (issue 5)

Four tree configurations (8, 31 or 63 leaves; 300 or 600 iterations; one with early stopping on a 15 % validation split)
and two recurrent networks (32 units × 1 layer × 15 epochs, as in the main study; 64 units × 2 layers × 40 epochs). Three
seeds for every noise-trained model and for the GRU on real data. Horizons 15 and 60 min. All 192 fits are reported; no
configuration was selected on test data. The first run was interrupted after 156 fits; the table was rebuilt from its log
and the remaining 36 were run with the same script (`RESUME=1`), so per-sample predictions for 60 min are only partly saved.

Consistency check: the default configurations reproduce the main-study skills (e.g. trees, VA→VF, 60 min: −0.125 in both;
ridge 0.172 in both).

**Real minus noise, by configuration**

| Configuration | VA→VF 15 | VA→VF 60 | VF→VA 15 | VF→VA 60 | all→external 15 | all→external 60 |
|---|---|---|---|---|---|---|
| Trees, 8 leaves | −0.112 | −0.255 | +0.044 | +0.086 | +0.036 | +0.098 |
| Trees, 31 leaves (main) | −0.131 | −0.254 | +0.022 | +0.063 | +0.057 | +0.066 |
| Trees, 63 leaves, 600 it. | −0.160 | −0.276 | +0.020 | +0.058 | +0.044 | +0.073 |
| Trees, early stopping | −0.135 | −0.309 | +0.024 | +0.068 | +0.047 | +0.061 |
| GRU 32×1, 15 ep. (main) | −0.055 | −0.073 | +0.026 | +0.036 | +0.006 | +0.075 |
| GRU 64×2, 40 ep. | −0.082 | −0.262 | −0.059 | +0.028 | −0.076 | +0.057 |
| Ridge | 0.000 | +0.016 | −0.016 | +0.001 | −0.019 | −0.001 |

**Largest margin of any nonlinear configuration over ridge (both trained on real data)**

| Transfer | 15 min | 60 min |
|---|---|---|
| VA→VF | −0.065 (GRU 32×1) | −0.115 (GRU 32×1) |
| VF→VA | +0.027 (GRU 32×1) | +0.022 (GRU 64×2) |
| all→external | +0.031 (trees, 31 leaves) | +0.026 (GRU 32×1) |

Reading.
1. **Capacity is not what drives the results.** All four tree configurations give the same sign in every transfer and
   horizon. The reversal between the two schools and the positive external gain do not depend on tree size or on early
   stopping.
2. **No configuration beats the linear model by more than 0.031** at 15 or 60 min. (At 5 min, not swept, the external
   margin is about 0.045; see C.)
3. **The larger network is not better.** It is worse than the small one in five of six cells and unstable when trained on
   real data at 15 min (SD across seeds 0.025–0.044).
4. Trained on noise, every nonlinear configuration is worse than ridge trained on noise (by 0.005 to 0.135). This is
   expected: for a linear Gaussian process the linear predictor is optimal, and flexibility can only add variance.

Not covered: attention-based or convolutional architectures, exogenous inputs (temperature, clock, occupancy), longer
histories, and tuning on held-out buildings.

## What changes

| Claim | After these checks |
|---|---|
| Linear model: real data and noise are interchangeable | Strengthened (A: equal to 0.001 with matched gap handling) |
| Reversal between the two school transfers | Unchanged by sensor anomalies (B), clustering (C) and capacity (D) |
| Nonlinear gain from real data on external institutions | **Weakened.** Trees at 5–15 min only, borderline when ETSEIB is excluded; GRU not established |
| Nonlinear models beat ridge at 5 min externally | Holds under institution clustering (C); part may be the gap-handling artefact |
| Nonlinear models beat ridge at ≥ 15 min | Not supported in any configuration (D) |
