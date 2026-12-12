# Second External Validation Protocol: Aalborg offices (frozen before any model is run on these data)

Frozen 2026-11-26. Data: Melgaard et al., "A Danish high-resolution dataset for six office rooms with occupancy, indoor
environment, heating, ventilation, lighting and room control monitoring", Zenodo 10.5281/zenodo.10673763 (v3; the DOI
10.5281/zenodo.10039896 redirects to it), CC BY 4.0. File `dataset__2023_02_27__2023_12_31.csv` (md5 `51b6528e…`), stored
unmodified in `data/external/aalborg_10673763/`. The record's `Dataset_summary.py` and the .xlsx duplicates were not downloaded.

**What I had seen when writing this:** the column list, coverage per room and month, medians and percentiles of CO2,
people counts, damper position and window state (`19_aal_audit.py`). No model has been fitted on these data.

## 1. What the data are

Six office rooms (A–F) in one building, 27 Feb–31 Dec 2023, 5-min resolution. CO2 present 99 % of the time; camera head
counts 46–66 % of the time (gaps in April–May, August, December); per-room supply damper position (0–100 %, mostly 0 or
100), window open/closed, CO2 set-point (1,000 ppm) and building-level supply airflow. Mechanically ventilated with
demand control: **the damper responds to CO2**, so ventilation is a feedback of the measured variable.

They do **not** contain per-room airflow (only damper position), room volumes, or outdoor CO2. "Measured airflow" in my
earlier description was too strong: the damper position is a control signal, a proxy for room supply airflow.

## 2. Cleaning (fixed now)

A1. `#N/A` → missing. Timestamps parsed with their UTC offset. No value filtering.
A2. Room CO2 used as is. Head count, damper and window as given.
A3. For Y2, only weekdays 07:00–19:00 with non-missing CO2, head count, damper and window.

## 3. Y1 — forecasting transfer to a different building type

Training: all twelve Castellón classrooms, real vs phase-randomised (3 seeds), exactly the models and settings of the main
study (ridge; trees with default settings; GRU 32×1, 15 epochs, 3 seeds). Test: the full Aalborg CO2 record of each room,
horizons 5, 15, 30, 60 min, windows with any missing value dropped (original pipeline). Skill over persistence; intervals by
bootstrap over room-weeks (2,000); results per room (6) and pooled.

* **Y1a.** Ridge real − noise within ±0.02 at every horizon (implementation check; the 5-min artefact may recur).
* **Y1b (open).** Sign and size of real − noise for trees and GRU, pooled and in how many of 6 rooms.
* **Y1c.** No nonlinear model exceeds ridge by more than 0.03 at 15–60 min (rejected if a lower bound exceeds 0.03).
* **Y1d.** Persistence R² at 5 min.

## 4. Y2 — does knowing occupancy matter when ventilation is a feedback on CO2?

Per room, pooling all eligible slots, least squares on

    dx/dt = a·N − x·(λ0 + λD·D/100 + λW·W),    x = C − C_e,  C_e = min(420, 2nd percentile of that room-day),

with dx/dt the centred difference over ±5 min (ppm h⁻¹), N the head count, D damper position (%), W window open (0/1).
λD is the extra air-change rate with the damper fully open. Refit with a = 0 ("without N").

* **Y2a.** With N, λD > 0 in at least 5 of 6 rooms. *Rejected* if fewer than 4.
* **Y2b (feedback bias).** Because the damper opens when CO2 is high, which happens when people are present, omitting N
  should bias the damper effect downwards: λD(without N) < λD(with N) in at least 5 of 6 rooms. *Rejected* if fewer than 4.
* **Y2c.** With N, a > 0 in all 6 rooms. Implied volume V = 18,000 / a m³ (nominal 5 mL/s per adult, unverified) reported,
  no pass/fail.
* **Y2d.** λW (window effect) reported, no pass/fail.

Intervals for λD: bootstrap over room-days within each room (1,000).

## 5. Known weaknesses stated in advance

One building, six rooms; low occupancy (mostly 0–4 people) and low CO2 (99th percentile 630–810 ppm), so the excess is
small relative to sensor error; damper position is not airflow; head counts missing for long periods and possibly in a
non-random way; building and climate differ from the training data in every respect.
