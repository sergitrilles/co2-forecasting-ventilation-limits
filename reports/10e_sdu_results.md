# Third External Validation: SDU Rooms with Known Volumes

Data: three rooms (lecture room 461.48 m³; two study zones 418.75 m³) in a teaching and office building at the
University of Southern Denmark, 44 anonymised days, camera head counts, VAV damper position, CO2 (Schwee et al. 2019;
figshare 10.6084/m9.figshare.9959417, CC0). Protocol: `07d_sdu_protocol.md`, frozen before any fit. Scripts:
`23_sdu_magnitude.py` (pre-specified), `24_sdu_diagnostic.py` and `25_sdu_empty_decay.py` (post hoc).

## Pre-specified tests

Weekday slots 06:00–17:00 UTC, 5,808 per room, 44 days. Reference emission 4.54 mL/s per person (Persily & de Jonge 2017,
Table 5 "lecture classroom" 0.0042 L/s at 273 K, scaled to 295 K); plausible range 3.1–6.0 mL/s (the protocol's 3.6–5.6 was mis-computed; see its deviation note).

| Room | V true (m³) | V implied (m³) | V implied / V true (95 % interval) | Implied emission (mL/s per person) | λD with N (95 % interval) | λD without N | λ0 with N |
|---|---|---|---|---|---|---|---|
| 1 lecture | 461 | 6,688 | 14.5 [11.6, 18.8] | 0.31 | 0.93 [0.70, 1.17] | 0.87 | −0.40 |
| 2 study | 419 | 4,802 | 11.5 [7.8, 22.3] | 0.40 | 1.08 [0.45, 1.77] | 0.98 | −0.17 |
| 3 study | 419 | 3,513 | 8.4 [6.0, 13.4] | 0.54 | 1.33 [1.00, 1.70] | 1.06 | −0.39 |

| | Statement | Outcome |
|---|---|---|
| Z1 | Magnitude recovered (V̂/V in [0.7, 1.43] in ≥ 2 of 3 rooms) | **Not recovered.** 0 of 3; the emission term is 8–15 times smaller than physiology implies |
| Z2 | With N, λD > 0 in ≥ 2 of 3 rooms | Supported: 3 of 3, all intervals above zero |
| Z3 | Omitting N lowers λD in ≥ 2 of 3 rooms | Supported in direction (3 of 3); the difference interval excludes zero in 1 of 3 |

Even with the head count, λ0 is negative in all three rooms: the single-zone model is misspecified here.

## Sensitivity (pre-specified, no pass/fail)

Implied emission per person (mL/s): baseline at the 5th percentile 0.31 / 0.39 / 0.54; derivative over ±10 min
0.26 / 0.38 / 0.53; 1-min data 0.31 / 0.40 / 0.52. No variant comes within a factor of 6 of the plausible range.

## Post-hoc diagnostics

* **Integrated mass balance** (increments over 5–60 min instead of derivatives) and **head count lagged by 0–20 min**:
  implied emission 0.21–0.60 mL/s in every combination without a negative estimate (`results/sdu_diagnostic.csv`). The
  deficit is not a derivative or timing artefact.
* **Empty-room decays** (Proposition 4b): only 8 qualifying events in the three rooms, median rates −0.32 to 0.25 h⁻¹.
  Too few to conclude anything; reported for completeness.

## Interpretation

Three readings are compatible with the data and cannot be separated here: (i) the wall sensor does not see a well-mixed
room (two-zone behaviour; the earlier simulation produced deficits of the same direction); (ii) the effective mixing
volume is larger than the room (study zones are open to the building); (iii) the head counts or the CO2 sensor (stated
uncertainty ±120 ppm) are biased. All three mean the same for practice: **with occupancy known and the room volume known,
a CO2 record still did not return the physical scale of emission or ventilation.** Order and sign were recovered (Z2), and
the direction of the occupancy-omission bias replicated (Z3), weakly.

## Corrections to earlier reports triggered by verifying Persily & de Jonge (2017)

* UPC (`10b`), X2c used 4.5 mL/s per person. For children 6–<11 at 1.2 met, Table 4 gives 2.7 (female) and 3.0 (male) mL/s
  at 273 K. The sessions mix children and university students, so the implied median volume is 265 m³ with 3.0 mL/s and
  398 m³ with 4.5 mL/s (interquartile ranges 173–1,171 and 260–1,756 m³). The original pass/fail decision on X2c is kept.
* Withdrawn consistency analysis (C5): the expected band 2.5–5.5 mL/s was too high; Table 4 implies about 2.8–4.2 mL/s per
  person for 6–<11-year-olds at 1.2–1.6 met plus one adult (273 K).
* Aalborg (`10d`) used 5 mL/s per adult; Table 5 gives 4.8 mL/s for offices (1.4 met, 273 K). Implied volumes change by
  less than 5 %; no conclusion changes.
