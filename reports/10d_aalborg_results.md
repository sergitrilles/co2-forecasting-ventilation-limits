# Second External Validation: Aalborg Offices

Data: six demand-controlled, mechanically ventilated offices in Aalborg, 27 Feb–31 Dec 2023, 5-min resolution, camera head
counts, supply-damper position and window state (Zenodo 10.5281/zenodo.10673763). Protocol: `07c_aalborg_protocol.md`,
written before any model was run on these data. Scripts: `aal.py`, `19_aal_audit.py`, `20_aal_forecast.py`,
`21_aal_identifiability.py`.

## Y2. Does knowing occupancy matter when ventilation is a feedback on CO2?

Weekday slots 07:00–19:00 with complete data: 14,485–20,918 per room (111–153 days). Model:
dx/dt = a·N − x·(λ0 + λD·D/100 + λW·W). Intervals: bootstrap over days within each room.

| Room | Share occupied | λD with N (h⁻¹) | λD without N | Difference (95 % interval) | λ0 with N | λ0 without N | λW with N |
|---|---|---|---|---|---|---|---|
| A | 0.41 | 0.341 [0.264, 0.433] | 0.177 [0.120, 0.253] | −0.223 to −0.109 | 0.049 | −0.095 | 0.30 |
| B | 0.30 | 0.066 [−0.054, 0.175] | 0.028 [−0.081, 0.117] | −0.089 to 0.006 | 0.100 | −0.043 | 0.14 |
| C | 0.15 | 0.343 [0.242, 0.443] | 0.074 [−0.012, 0.157] | −0.368 to −0.187 | 0.199 | −0.015 | 0.42 |
| D | 0.57 | 0.498 [0.435, 0.566] | 0.196 [0.143, 0.253] | −0.357 to −0.249 | 0.110 | −0.080 | 0.33 |
| E | 0.32 | 0.505 [0.416, 0.593] | 0.061 [0.025, 0.103] | −0.519 to −0.366 | 0.225 | −0.028 | 0.24 |
| F | 0.27 | 0.145 [0.091, 0.217] | 0.055 [0.023, 0.100] | −0.142 to −0.046 | 0.090 | −0.028 | 0.03 |

| | Statement | Outcome |
|---|---|---|
| Y2a | With N, opening the damper increases the fitted air-change rate (λD > 0) in ≥ 5 of 6 rooms | **Supported:** 6 of 6; interval above zero in 5 |
| Y2b | Omitting N biases the damper effect downwards in ≥ 5 of 6 rooms | **Supported:** 6 of 6; interval of the difference below zero in 5 (room B touches zero) |
| Y2c | a > 0 in all rooms | Supported. Implied volumes 268–606 m³ (nominal 5 mL/s per adult): implausibly large for single offices |
| Y2d | Window effect | Positive in all rooms with N (0.03–0.42 h⁻¹) |

Reading.
1. **Prediction confirmed in a second, independent setting.** Without the head count, the fitted damper effect shrinks by
   a factor of 1.9 to 8.3 (median 2.6), and the baseline air-change rate λ0 becomes *negative* in all six rooms, which is
   physically impossible. The mechanism is the one stated in advance: the damper opens when CO2 is high, CO2 is high when
   people are present, so without N the regression attributes part of the occupants' emission to "ventilation with the
   damper open".
2. **This is the feedback version of Proposition 1.** With ventilation controlled by the measured CO2, the bias does not
   just add noise; it has a predictable sign. Any CO2-only estimate of the effect of a demand-controlled damper will
   understate it.
3. **Magnitudes are again not recovered.** As in the classroom data, the order and sign are identified, but the scale `a`
   implies room volumes several times too large for offices, so the fitted rates (0.07–0.50 h⁻¹ for a fully open damper)
   are probably too low. Without room volumes and a reliable per-person emission, absolute ventilation is not identified.

Caveats: damper position is a control signal, not airflow; camera head counts are missing for about 45 % of the time and
the eligible period is therefore not random; one building.

## Y1. Forecasting transfer

518,049–518,169 test windows per horizon (six rooms, ten months). Skill over persistence; intervals by bootstrap over
room-weeks. Seeds averaged.

| Horizon | Model | Trained on real | Trained on noise | Real − noise (95 % interval) | Rooms real better | Model − ridge (95 % interval) |
|---|---|---|---|---|---|---|
| 5 min | Ridge | −0.070 | −0.088 | +0.018 [0.015, 0.021] | 6/6 | |
| | Trees | −0.082 | −0.051 | −0.031 [−0.043, −0.021] | 1/6 | −0.012 [−0.028, 0.002] |
| | GRU | −0.062 | −0.076 | +0.014 [0.005, 0.024] | 6/6 | +0.008 [−0.004, 0.022] |
| 15 min | Ridge | −0.137 | −0.166 | +0.029 [0.025, 0.034] | 6/6 | |
| | Trees | −0.110 | −0.124 | +0.014 [−0.009, 0.035] | 3/6 | +0.028 [0.014, 0.041] |
| | GRU | −0.106 | −0.189 | +0.083 [0.073, 0.092] | 6/6 | +0.031 [0.022, 0.042] |
| 30 min | Ridge | −0.263 | −0.282 | +0.019 [0.016, 0.023] | 6/6 | |
| | Trees | −0.137 | −0.241 | +0.104 [0.057, 0.143] | 5/6 | +0.126 [0.096, 0.150] |
| | GRU | −0.173 | −0.291 | +0.118 [0.083, 0.148] | 6/6 | +0.090 [0.063, 0.111] |
| 60 min | Ridge | −0.368 | −0.407 | +0.040 [0.035, 0.045] | 6/6 | |
| | Trees | −0.298 | −0.308 | +0.009 [−0.056, 0.062] | 5/6 | +0.069 [0.024, 0.106] |
| | GRU | −0.182 | −0.436 | +0.254 [0.233, 0.274] | 6/6 | +0.186 [0.169, 0.203] |

Per-room skill of models trained on real data: −0.004 to −0.739; **negative in every room, for every model, at every
horizon.**

| | Statement | Outcome |
|---|---|---|
| Y1a | Ridge real − noise within ±0.02 | **Rejected at 15 and 60 min** (+0.029, +0.040): here real data help the linear model a little, in all six rooms |
| Y1b | Sign of the nonlinear gain (open) | GRU: positive in 6/6 rooms at every horizon. Trees: mixed (negative at 5 min) |
| Y1c | No nonlinear model beats ridge by > 0.03 at 15–60 min | **Rejected** (trees +0.126 at 30 min; GRU +0.186 at 60 min) |
| Y1d | Persistence R² at 5 min | 0.980 (computed separately after the run, same windows); every learned model is below it |

Reading. All three comparisons are between models that are worse than persistence. The classroom-trained models predict
changes that do not happen in a low-occupancy, demand-controlled office; a plausible but untested explanation is that flexible
models learn to predict small changes at low concentrations, and that real classroom data teach this better than noise. None
of this is forecasting skill, and none of it says the models learnt office physics. The main lesson is about transfer
across building types: it failed completely. The Y1a rejection shows that Proposition 6's "up to end effects" can matter
when the test regime is far from training: small coefficient differences between the two fitted linear models are
amplified when every forecast is wrong.
