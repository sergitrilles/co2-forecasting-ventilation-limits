# Dataset and Data Quality Report

Source: Trilles et al., *Data in Brief* 39 (2021) 107489; Zenodo 10.5281/zenodo.5062837 (CC BY 4.0).
Files in `data/raw/` are byte-identical to Zenodo (md5 `57c06020…` Vilafamés, `ab271a9b…` Vall d'Alba) and are never modified.
All numbers below are produced by `code/01_audit.py`, `03_explore_stats.py`, `04_explore_events.py`.

## 1. What the dataset is

| | CEIP Sant Miquel, Vilafamés (VF) | CEIP L'Albea, Vall d'Alba (VA) |
|---|---|---|
| Rooms / sensors | 6 (one SCD30 node per room) | 6 (the same six nodes, redeployed) |
| Period (local time) | 3/6 May – 31 May 2021 | 1 June – 24 June 2021 |
| Records | 38,890 | 34,569 |
| Nominal sampling | 5 min | 5 min |
| Variables | CO2 (ppm, integer), temperature, relative humidity, battery | same |
| Timetable | morning + afternoon (to 17:00) | morning only (to 13:00) |

Total 73,459 records, no missing values inside records, CO2 always a positive integer.

**The two schools were measured in consecutive months with the same six devices.** School, calendar month, weather,
timetable regime and deployment are therefore perfectly confounded. No comparison between VF and VA in this
dataset can be attributed to the buildings.

**Not recorded:** ventilation rate, window/door state, actual head counts per period, outdoor CO2, outdoor weather,
ceiling height (hence room volume), sensor position in the room, SCD30 automatic self-calibration (ASC) setting,
any co-located reference instrument.

## 2. Effective sample size

| Unit | Count |
|---|---|
| 5-min records | 73,459 |
| Room-days | 294 (199 school days with timetabled occupancy and a usable evening record) |
| Rooms | 12 |
| Schools | 2 |
| Physical sensor devices | 6 |

Lag-1 autocorrelation of CO2 is ≈0.98 (a persistence forecast has R² ≈ 0.95 at 5 min). For any statement about rooms
the sample size is 12; for any statement about schools it is 2.

## 3. Coverage and transmission

* Coverage of the 5-min grid per room: 84–96 % for ten rooms; 66 % for VF_03 and 67 % for VA_04 (multi-day outages:
  longest gap 51 h and 96 h respectively).
* 130–207 gaps longer than 10 min per room; most are single missed transmissions.
* 582 records share a room and timestamp with another record, and 23–83 inter-record intervals per room are shorter than
  4 min (retransmissions). Decision D1: nearest 5-min slot, last record kept. No interpolation (D2).
* Hours of day and days of week are evenly covered (≈1,400–1,700 records per hour of day per school).
* Battery reaches 0 % in ten of twelve rooms at some point; outages coincide with these episodes.

## 4. Baseline and calibration (the dominant data-quality issue)

* Night-time (01–06 h) medians differ between rooms and drift from night to night: per-room nightly medians span
  roughly 370–555 ppm. Typical between-night SD ≈ 25 ppm (VF), ≈ 11 ppm (VA) for the school-wide common component,
  and ≈ 23 / 13 ppm for the room-specific component.
* Step changes consistent with sensor re-baselining: VF_06 reads 301–350 ppm for its first days (186 records
  < 350 ppm in total, below any plausible outdoor value) and then sits at ≈ 470 ppm from 14 May; VA_02 drops from
  ≈ 466 to ≈ 385–410 ppm on 12 June.
* SCD30 specified accuracy is ±(30 ppm + 3 %). During occupied hours the **median excess over baseline is only
  91–244 ppm in VF** and 240–600 ppm in VA. In VF the quantity of physical interest is 3–8 times the specified sensor accuracy.
* Four reasonable baseline choices (constant 420 ppm; room-day 5th percentile; night median; school-wide minimum) differ
  by a median SD of 35 ppm per room-day.
* In VF the mid-day flush (14 h, median 396–424 ppm) is *below* the night-time level (417–454 ppm): night readings are not
  outdoor readings. Rooms closed after 17:00 decay for 10 h or more (median fitted rate 0.5–0.9 h⁻¹) and often do not reach
  background by morning.

Nothing in the data allows sensor drift, outdoor variability and residual indoor CO2 to be separated without assumptions.

## 5. Metadata inconsistencies in the source article

* VA grade labels differ between Tables 6/7 (S_04 5th, S_05 3rd, S_06 2nd) and Table 8 (S_04 1st, S_05 5th, S_06 3rd).
* VA_05 timetable entries for Thursday/Friday ("12.15–13.30", "9.45–11.00, 11.00–13.30") are irregular; used as printed.
* Text gives the VF period as "1 May 2020 to 28 May 2020"; the data are May 2021.
* VA from 14 June: end-of-term activities (Table 8); the regular timetable does not apply. These days are flagged `special`.
  **The confirmation partition of VA lies almost entirely in this irregular period.**

## 6. Timetable alignment

`published_at` is UTC; converted to Europe/Madrid, the timetable flag and the CO2 increments are aligned within ±1 slot in
nine rooms; in VA_01, VA_05 and VA_06 CO2 starts rising 20–35 min before the timetabled start (peak cross-correlation 0.09–0.38 overall). Occupied-hours mean CO2 exceeds unoccupied-daytime mean in every room
(by 69–366 ppm).

## 7. Anomalies kept in the data

Values below 350 ppm (VF_06, first days), steps of up to 662 ppm between consecutive samples (99.9th percentile 231 ppm),
and the 1,989 ppm maximum (VA_02) are retained. No value-based filtering is applied anywhere (D3).

## 8. What the dataset can and cannot support

Can support: within-room dynamics; forecasting experiments with room- and school-level hold-out; consistency checks
between physical estimators; statements conditional on the timetable.

Cannot support: any ground-truth evaluation of ventilation or occupancy estimates; attribution of VF–VA differences;
population-level claims about schools; health or performance claims; calibration-error estimates.
