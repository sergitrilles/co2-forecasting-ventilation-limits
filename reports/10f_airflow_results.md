# Fourth External Validation: Rooms with Measured Airflow (ROBOD, Aalto)

Protocol: `07e_airflow_protocol.md`, frozen before any fit. Scripts: `37_airflow_validation.py` (pre-specified),
`38_robod_diagnostic.py`, `39_observed_fraction.py` and `40_airflow_figure.py` (post hoc).

## Pre-specified results

| Room | n slots (days) | c_a = a/a_phys | k (airflow term, with N) | k / c_a | k without N |
|---|---|---|---|---|---|
| ROBOD 3 (office, 413 m³) | 4,515 (29) | −0.012 [−0.021, 0.003] | −0.037 [−0.050, 0.005] | undefined | −0.037 |
| ROBOD 4 (office, 582 m³) | 7,324 (47) | −0.051 [−0.071, −0.034] | 0.053 [0.021, 0.086] | undefined | 0.062 |
| ROBOD 5 (library, 1,363 m³) | 5,918 (38) | −0.032 [−0.067, −0.001] | −0.027 [−0.072, 0.030] | undefined | −0.019 |
| Aalto (lab office, 21.9 m³) | 13,322 (50) | **0.72 [0.66, 0.77]** | **0.41 [0.36, 0.48]** | 0.57 [0.50, 0.67] | **0.20 [0.14, 0.26]** |

| | Statement | Outcome |
|---|---|---|
| W1 | Scale recovered (c_a in [0.7, 1.43] in ≥ 3 of 4 rooms) | **Not recovered** (1 of 4; Aalto at the lower edge) |
| W2 | Co-scaling: implied airflow within a factor of 1.5 of measured (≥ 3 of 4) | **Not supported** (1 of 4; Aalto 0.57, outside) |
| W3 | Blind daily airflow correlates with and matches measured (ROBOD) | **Not supported** (correlation in 1 of 3 rooms; ratio in 0 of 3; the occupancy coefficient is negative) |
| W4 | Omitting N lowers the airflow term (≥ 3 of 4) | **Not supported** overall (2 of 4). In Aalto, where airflow follows occupancy by design, it halves (0.41 → 0.20). In ROBOD the occupancy coefficient is ≈ 0, so by Proposition 4 there is nothing to omit |

The measured-outdoor and supply-duct baselines give the same picture (`airflow_validation_sensitivity.csv`).

## Post-hoc diagnostics

* **ROBOD: the occupancy signal is below sensor resolution.**
  * With the measured airflow (median 405–1,942 m³/h), the well-mixed steady excess is 9–41 ppm per person. That is
    comparable with the sensor's stated ±75 ppm.
  * The observed slope of excess on head count is 1.1–5.9 ppm per person.
  * The rate of change is uncorrelated with the head count (|r| ≤ 0.08).
  * In quasi-steady periods the observed fraction of the predicted excess changes sign with the baseline choice.
  * ROBOD therefore cannot test scale: no estimator, with or without airflow, recovers occupancy effects from these sensors.
* **Aalto: steady state holds and dynamics do not.**
  * In 385 quasi-steady one-minute slots (head count and airflow constant for three time constants), the observed excess is
    1.15 [1.07, 1.23] times the well-mixed prediction 3.6·10⁶·g·N/Q. This uses the measured airflow and the reference
    emission; with the supply-duct baseline it is 1.19 [1.11, 1.67].
  * The steady-state mass balance is therefore right at the physical scale (within 15–20 %).
  * The dynamic, derivative-based regression underestimates both the emission term (0.72) and the airflow term (0.41) with
    the true volume. The response at the sensor is slower than the well-mixed model with the nominal volume predicts.

## What this changes

* Proposition 5's prediction that the implied airflow is invariant was **not confirmed** where airflow was measured. What
  survives is weaker:
  * the steady-state relation between occupancy, airflow and excess is recovered at scale in a small, well-mixed room;
  * dynamic estimates of both emission and airflow are biased low, by different factors (0.72 and 0.41).
* The omission bias replicates in a room where airflow is set by occupancy (factor 0.48). This is the occupancy-scheduling
  case of the simulation, where the bias was largest.
* In large, highly ventilated rooms (ROBOD) a wall CO2 sensor of ±75 ppm accuracy carries no detectable occupancy signal.
