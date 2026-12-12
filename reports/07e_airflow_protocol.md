# Fourth External Validation Protocol: rooms with MEASURED airflow (frozen before any fit)

Frozen 2026-11-26.

**Data**
* ROBOD (Tekler et al.; figshare 10.6084/m9.figshare.19234530 v7, CC BY 4.0; files from the dataset's GitHub mirror
  `ideas-lab-nus/robod`, branch master, `Data/combined_Room{3,4,5}.csv`, md5 `c3fc1746…`, `f49025e0…`, `c58b9fca…`).
  Rooms 3 and 4 are offices (413.2 and 581.7 m³) and room 5 is a library (1,363.3 m³); volumes are from the dataset's room
  table, verified on the image. The building is in Singapore. Data are at 5-min resolution, 7 Sep – 23 Dec 2021. Variables:
  `indoor_co2` (Awair Omni, range 400–5,000 ppm, ±75 ppm or ±10 %), `outdoor_co2` (NDIR, ±(5 ppm + 2 %)), `supply_air_flow`
  (VAV box, m³/h, ±15 %), `damper_position` (%) and `occupant_count` (cameras).
* Aalto (Zenodo 10.5281/zenodo.18299691, CC BY 4.0): one laboratory office room of 2.69 × 2.71 × 3.0 m = 21.9 m³, at 1-min
  resolution. Variables: room CO2 (±30 ppm), supply and exhaust airflow (Lindab FTCU, l/s, ±5 %), supply-duct CO2 (in
  `training_data_2` and `ventilation_test` only), and occupant count (camera, then manual). In `ventilation_test`, airflow
  is set to 3 l/s + 6 l/s per detected occupant, so airflow is driven by occupancy by design.

**What I had seen before writing this:** the column lists, the summary statistics of CO2, outdoor and supply CO2, airflow,
damper and occupancy, and the correlations of airflow with damper, occupancy and CO2. No model has been fitted.

## Purpose

These are the first data in the project with measured airflow, so they allow direct tests of three things:
(i) whether the scale of the emission term is recovered;
(ii) whether the error in scale is an effective-volume rescaling that leaves airflow invariant (Proposition 5);
(iii) whether omitting occupancy biases the airflow effect when airflow is correlated with occupancy (Proposition 4).

## Cleaning (fixed now)

* A1. ROBOD: weekdays, 07:00–20:00 local time, rows where CO2, airflow and occupancy are all present. No value filtering.
  Readings at the sensor floor (400 ppm) are kept.
* A2. Aalto: the three files are concatenated, keeping a file label; rows where CO2, supply airflow and occupancy are present.
  Negative airflows (sensor offset at zero flow) are set to 0.
* A3. Baseline C_e. The primary choice is the 2nd percentile of room CO2 per room-day (ROBOD) or per file-day (Aalto), not
  capped. Sensitivity: the measured outdoor CO2 (ROBOD) or supply-duct CO2 (Aalto, where present).
* A4. dx/dt is the centred difference over ±1 step: ±5 min for ROBOD, and ±5 min on 1-min data for Aalto (using t+5 and
  t−5).

## Models (fitted per room; Aalto as one room)

* **M_meas:** dx/dt = a·N − k·(Q/V)·x − λ0·x, with Q the measured supply airflow (m³/h) and V the true volume. If the
  well-mixed model holds with a representative sensor, k = 1 and a = a_phys = 3.6·10⁶·g / V.
* **M_meas without N:** the same with a = 0.
* **M_day** (ROBOD only): dx/dt = a·N − λ_d·x, with one λ per room-day and no airflow input (the "blind" estimator). The
  implied daily airflow is Q̂_d = 3.6·10⁶·g·λ_d / a.

## Reference emission (Persily & de Jonge 2017, Table 4)

For adults aged 21–<40 at 1.2 met, both sexes, the table gives 0.0035–0.0048 L/s at 273 K, mean ≈ 0.0042. Scaled to the
air temperature, this gives g = 0.0046 L/s for ROBOD (≈ 300 K) and g = 0.0045 L/s for Aalto (≈ 294 K).

## Pre-specified statements

* **W1 (scale).** c_a = a / a_phys lies in [0.7, 1.43] → scale recovered. Reported per room. If it lies in this range in
  at least 3 of the 4 rooms, the statement is "recovered"; if it lies outside in at least 3 of 4, "not recovered".
* **W2 (co-scaling / Proposition 5).** k / c_a lies in [0.67, 1.5] in at least 3 of the 4 rooms. Equivalently, the airflow
  implied by M_meas, Q̂/Q = k / c_a, is within a factor of 1.5 of the measured airflow.
* **W3 (blind airflow, ROBOD).**
  * (a) The Spearman correlation across room-days between Q̂_d and the measured mean airflow of that day's analysed slots
    is > 0 with p < 0.05 in at least 2 of the 3 rooms.
  * (b) The median of Q̂_d / Q_d lies in [0.67, 1.5] in at least 2 of the 3 rooms.
  * Days need at least 60 slots and an occupancy range of at least 3.
* **W4 (omission bias).** k without N < k with N in at least 3 of the 4 rooms.

## Intervals and sensitivity

Intervals are 95 %, from a bootstrap over days (1,000 resamples). The sensitivity analysis uses the measured
outdoor/supply baseline for W1, W2 and W4.

## Known weaknesses stated in advance

* The ROBOD CO2 sensor floor of 400 ppm and an accuracy of ±75 ppm are large compared with the typical excess.
* The ROBOD indoor CO2 is often below the outdoor reading (the sensors are not cross-calibrated).
* Supply airflow is ±15 %.
* Aalto is a single small laboratory room.
* Singapore rooms may have ceiling fans and mixing that differ from classrooms.
