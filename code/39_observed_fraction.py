"""POST HOC: fraction of the predicted steady-state excess that reaches the sensor, using MEASURED airflow.
Predicted well-mixed steady excess: x_ss = 3.6e6 * g * N / Q (ppm; g L/s per person, Q m3/h). Quasi-steady slots: head count
and airflow constant (N exact; Q within 10 %) over the preceding 3 time constants V/Q (capped at 90 min), Q > 50 m3/h, N >= 1.
phi = least-squares slope of observed excess on predicted excess (through the origin); day-level bootstrap."""
import numpy as np, pandas as pd
ns = {"__file__": __file__}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "m", "exec"), ns)
rng = np.random.default_rng(0); rows = []
for name, raw in [(f"ROBOD {r}", ns["robod"](r)) for r in (3, 4, 5)] + [("Aalto", ns["aalto"]())]:
    for base in ["p02", "measured"]:
        d = ns["prepare"](raw, name, base); V = ns["VOL"][name]; g = ns["G"][name]
        step = 5 if name.startswith("ROBOD") else 1
        keep = np.zeros(len(d), bool); N = d.N.values; Q = d.Q.values; t = d.index
        for i in range(len(d)):
            if Q[i] <= 50 or N[i] < 1: continue
            tau = min(90.0, 3 * 60 * V / Q[i]); j = np.searchsorted(t, t[i] - pd.Timedelta(minutes=tau))
            if j < i and (N[j:i + 1] == N[i]).all() and (np.abs(Q[j:i + 1] / Q[i] - 1) <= .1).all() and (t[i] - t[j]).total_seconds() / 60 >= tau - step: keep[i] = True
        q = d[keep]; pred = 3.6e6 * g * q.N / q.Q; obs = q.x
        if len(q) < 20:
            rows.append(dict(room=name, baseline=base, n=len(q))); continue
        phi = (pred * obs).sum() / (pred ** 2).sum(); days = q.day.astype(str).values; ud = np.unique(days); bs = []
        for _ in range(1000):
            k = rng.choice(ud, len(ud)); m = np.concatenate([np.flatnonzero(days == z) for z in k]); bs.append((pred.values[m] * obs.values[m]).sum() / (pred.values[m] ** 2).sum())
        rows.append(dict(room=name, baseline=base, n=len(q), days=len(ud), pred_median=pred.median(), obs_median=obs.median(), phi=phi, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(rows); R.to_csv("../results/observed_fraction.csv", index=False); print(R.round(3).to_string(index=False))
