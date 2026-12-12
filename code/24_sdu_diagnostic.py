"""POST HOC diagnostic of the Z1 failure (not pre-specified). Two candidate technical causes:
 (i) derivative / timing attenuation  -> use integrated increments over windows of W minutes:
     x(t+W) - x(t) = a * int N - lam0 * int x - lamD * int x D/100
 (ii) lag between head count and sensor response -> regress on N shifted by L minutes.
If the implied emission stays ~10x too low under both, the deficit is not a derivative artefact."""
import importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("m", "23_sdu_magnitude.py")
src = open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0]
ns = {"__file__": __file__}; exec(compile(src, "m", "exec"), ns)
load, VOL, G = ns["load"], ns["VOL"], ns["G_REF"]
rows = []
for room in (1, 2, 3):
    X = load(room, "co2").join(load(room, "occupant_count")[["occupant_count"]]).join(load(room, "vav")[["vav"]])
    X = X.rename(columns={"co2": "C", "occupant_count": "N", "vav": "D"}).reset_index().sort_values(["DayId", "minute"])
    X["x"] = X.C - X.groupby("DayId").C.transform(lambda v: v.quantile(.02))
    for lag in [0, 10, 20]:
        Xl = X.copy(); Xl["N"] = Xl.groupby("DayId").N.shift(lag)
        for W in [5, 15, 30, 60]:
            parts = []
            for d, g in Xl.groupby("DayId"):
                g = g.set_index("minute")
                if g.Workday.astype(str).iloc[0] != "True": continue
                cN = g.N.cumsum() / 60.0; cx = g.x.cumsum() / 60.0; cxD = (g.x * g.D / 100).cumsum() / 60.0   # minute data -> hours
                t0 = np.arange(360, 1020 - W, W)
                ok = [t for t in t0 if t in g.index and t + W in g.index]
                t0 = np.array(ok); t1 = t0 + W
                parts.append(pd.DataFrame(dict(dx=g.x.loc[t1].values - g.x.loc[t0].values, iN=cN.loc[t1].values - cN.loc[t0].values,
                                               ix=cx.loc[t1].values - cx.loc[t0].values, ixD=cxD.loc[t1].values - cxD.loc[t0].values)))
            P = pd.concat(parts).dropna()
            b, *_ = np.linalg.lstsq(np.c_[P.iN, -P.ix, -P.ixD], P.dx, rcond=None)
            rows.append(dict(room=room, lag_min=lag, window_min=W, n=len(P), a=b[0], lam0=b[1], lamD=b[2], g_implied_mLs=b[0] * VOL[room] / 3.6e6 * 1000, ratio_V=3.6e6 * G / b[0] / VOL[room] if b[0] > 0 else np.nan))
R = pd.DataFrame(rows); R.to_csv("../results/sdu_diagnostic.csv", index=False)
print(R.pivot_table(index=["room", "lag_min"], columns="window_min", values="g_implied_mLs").round(2).to_string())
print(R.pivot_table(index=["room", "lag_min"], columns="window_min", values="lam0").round(2).to_string())
