"""POST HOC: why does the occupancy term vanish in ROBOD? Expected steady-state excess per person = 3.6e6*g/Q (ppm) versus
observed association between excess and head count; share of readings at the sensor floor; lagged cross-correlation."""
import numpy as np, pandas as pd
ns = {"__file__": __file__}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "m", "exec"), ns)
for r in (3, 4, 5):
    name = f"ROBOD {r}"; raw = ns["robod"](r); d = ns["prepare"](raw, name, "p02")
    exp_pp = 3.6e6 * ns["G"][name] / d.Q[d.Q > 50].median()
    b = np.polyfit(d.N, d.x, 1)[0]
    floor = (raw.C <= 400.5).mean()
    xc = [d.x.corr(d.N.shift(k)) for k in range(0, 13)]
    print(f"{name}: median Q (when >50) {d.Q[d.Q>50].median():.0f} m3/h -> expected steady excess {exp_pp:.0f} ppm/person; observed slope of excess on N {b:.1f} ppm/person; "
          f"readings at 400-ppm floor {floor:.0%}; corr(x, N lagged 0..60 min) max {np.nanmax(xc):.2f} at lag {int(np.nanargmax(xc))*5} min; corr(dx/dt, N) {d.y.corr(d.N):.3f}")
