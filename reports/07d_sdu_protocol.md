# Third External Validation Protocol: SDU rooms with known volumes (frozen before any fit)

Frozen 2026-11-26. Data: Schwee et al., "Room-level occupant counts and environmental quality from heterogeneous sensing
modalities in a smart building", Scientific Data 6, 287 (2019); data on figshare, 10.6084/m9.figshare.9959417 (CC0),
`Dataset.zip` (md5 `3466bca7…`), stored unmodified in `data/external/sdu_9959417/`. Only the CSV/TXT files were extracted;
the archive's `brick_generator.py` was not extracted or run.

**What I had seen when writing this:** the README, `roominfo.txt` and the first rows of three CSV files; the paper's
Tables 1–4 and 9 (sensor uncertainty, sampling, room metadata). No model has been fitted on these data.

## Why this dataset

It is the only one found with **known room volumes** (lecture room 461.48 m³, two study zones 418.75 m³ each), together
with camera head counts, VAV damper position and CO2 for three rooms over 44 anonymised days (March 2018 – April 2019).
That allows the test the other datasets could not support: **is the magnitude of the emission term, and therefore of
ventilation, recovered when occupancy is known?**

Limits known in advance: CO2 sensor uncertainty ±120 ppm in 300–1,000 ppm (paper, Table 1); CO2 sampled at a dynamic
rate (about 5 min), forward-filled to 1 min in the "filleddata" version; damper position is not airflow; days are shuffled
(DayId) so only within-day dynamics are usable; three rooms.

## Reference emission rate (verified)

Persily & de Jonge, Indoor Air 27 (2017) 868–879, Table 4 (273 K, 101 kPa): ages 16–<21 at 1.2 met 0.0045 L/s (male) and
0.0036 (female); 21–<30 at 1.2 met 0.0048 and 0.0038. Table 5 gives 0.0042 L/s per person for a "lecture classroom".
Pre-specified value: g = 0.0042 L/s at 273 K, scaled to 295 K → **g = 0.00454 L/s per person**. Plausible range for the
test below: 0.0036–0.0056 L/s (1.0–1.4 met, 16–30 years, both sexes, 295 K).

## Cleaning (fixed now)

S1. `filleddata/` files. One series per room and variable, joined on (DayId, Time).
S2. Sub-sampled to 5 min (value at minutes 0, 5, …). No other filtering.
S3. Analysis window: Workday = True, 06:00–17:00 UTC (07:00–18:00 local in winter).
S4. x = C − C_e, C_e = 2nd percentile of that room-day (not capped at 420: the sensors have large offsets).

## Z — magnitudes with known volume

Per room, least squares on dx/dt = a·N − x·(λ0 + λD·D/100), dx/dt the centred difference over ±5 min; refit with a = 0.
Implied volume V̂ = 3.6·10⁶·g / a (m³, g in L/s, a in ppm h⁻¹ per person).

* **Z1 (magnitude).** V̂ / V_true within [0.7, 1.43] in at least 2 of 3 rooms → magnitude recovered. Below 0.7 or above
  1.43 in at least 2 of 3 → not recovered. Reported also as the implied emission per person g_implied = a·V_true / 3.6·10⁶,
  to be compared with the plausible range 0.0036–0.0056 L/s.
* **Z2.** With N, λD > 0 in at least 2 of 3 rooms.
* **Z3 (feedback bias, replication of Y2b).** λD(without N) < λD(with N) in at least 2 of 3 rooms.
* Sensitivity (reported, no pass/fail): C_e = 5th percentile; derivative over ±10 min; native 1-min data.

Intervals: bootstrap over days within each room (1,000).

## Deviation logged after the run

The plausible range above (3.6–5.6 mL/s) was mis-computed from Table 4: for ages 16–<30, both sexes, 1.0–1.4 met, the
table gives 0.0029–0.0056 L/s at 273 K, i.e. **3.1–6.0 mL/s at 295 K**. Z1 is defined on the volume ratio and the reference
value (4.54 mL/s), not on the range, so its outcome is unaffected; the corrected range is used in the manuscript.

## Corrections triggered by the verified emission rates (applied to earlier results, logged here)

* UPC (X2c) used a nominal 4.5 mL/s "at 1.2 met"; for children 6–<11 at 1.2 met Table 4 gives 2.7–3.0 mL/s. The implied
  volumes in `10b_external_validation_results.md` are rescaled by 3.0/4.5 in the revised report; the pass/fail decision on
  X2c is kept as originally evaluated and the rescaled values are reported alongside.
* The "expected range" 2.5–5.5 mL/s in the withdrawn consistency analysis (C5) was too high; for children 6–<11 at
  1.2–1.6 met plus one adult, Table 4 implies about 2.8–4.2 mL/s per person at 273 K (≈3.0–4.5 at 295 K).
