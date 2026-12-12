"""Post-review robustness checks (NOT pre-specified). Addresses review issues 4, 7 and 15.
 A. Gap handling: ridge trained on real windows (gaps dropped) vs real gap-filled vs phase surrogates with / without
    the missing pattern re-imposed.
 B. Sensor baseline anomalies: room-days whose 01-06 h median deviates by more than 40 ppm from the room's median night
    level are removed from training and test; real-minus-phase recomputed for ridge and trees.
 C. Conservative uncertainty: intervals re-clustered by school-date (main study) and by site (external)."""
import numpy as np, pandas as pd
from prep import grid
from fc import samples, stack, fit_predict, phase_randomized, _fill, HORIZONS

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
DISC, PURGE = 0.60, 36
G = grid(); rooms = sorted(G)
sk = lambda S, p: float(1 - ((S["y"] - p) ** 2).mean() / ((S["y"] - S["last"]) ** 2).mean())


def parts(Gx):
    d, c = {}, {}
    for r in rooms:
        x = Gx[r]; n = int(len(x) * DISC); v = x.co2.values.astype(float)
        d[r] = (v[:n], x.index[:n]); c[r] = (v[n + PURGE:], x.index[n + PURGE:])
    return d, c


def phase_nofill(c, rng):
    x = _fill(c); mu = x.mean(); F = np.fft.rfft(x - mu); ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
    if len(x) % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x)) + mu


# ---------------------------------------------------------------- A
disc, conf = parts(G); rows = []
for h in HORIZONS:
    for te_s, tr_s in [("VA", "VF"), ("VF", "VA")]:
        TEST = stack([samples(*conf[r], h, r) for r in rooms if r.startswith(te_s)])
        tr = [r for r in rooms if r.startswith(tr_s)]
        worlds = {"real_dropped": [stack([samples(*disc[r], h, r) for r in tr])],
                  "real_filled": [stack([samples(_fill(disc[r][0]), disc[r][1], h, r) for r in tr])],
                  "phase_reimposed": [stack([samples(phase_randomized(disc[r][0], np.random.default_rng(4000 + s)), disc[r][1], h, r) for r in tr]) for s in range(3)],
                  "phase_filled": [stack([samples(phase_nofill(disc[r][0], np.random.default_rng(4000 + s)), disc[r][1], h, r) for r in tr]) for s in range(3)]}
        for w, sets in worlds.items():
            rows.append(dict(h=h * 5, test=te_s, world=w, n_train=int(np.mean([len(S["y"]) for S in sets])), skill=np.mean([sk(TEST, fit_predict("ridge", S, TEST, "lags")) for S in sets])))
A = pd.DataFrame(rows); A.to_csv("../results/robust_gap_handling.csv", index=False)
print("A. ridge skill by gap handling\n", A.pivot_table(index=["test", "world"], columns="h", values="skill").round(3).to_string())
print(A.groupby("world").n_train.mean().round(0).to_string())

# ---------------------------------------------------------------- B
G2 = {}; flagged = []
for r in rooms:
    x = G[r].copy(); night = x[(x.index.hour >= 1) & (x.index.hour < 6)].co2
    nm = night.groupby(night.index.date).median(); ref = nm.median()
    bad = [d for d, v in nm.items() if abs(v - ref) > 40]
    x.loc[np.isin(x.index.date, bad), "co2"] = np.nan
    flagged.append(dict(room=r, days_flagged=len(bad), days=len(nm), ref=ref)); G2[r] = x
F = pd.DataFrame(flagged); print("\nB. flagged room-days\n", F.to_string(index=False), "\n total", F.days_flagged.sum(), "of", F.days.sum())
rows = []
for name, Gx in [("all data", G), ("anomalous days removed", G2)]:
    d, c = parts(Gx)
    for h in [3, 12]:
        for te_s, tr_s in [("VA", "VF"), ("VF", "VA")]:
            TEST = stack([samples(*c[r], h, r) for r in rooms if r.startswith(te_s)]); tr = [r for r in rooms if r.startswith(tr_s)]
            real = stack([samples(*d[r], h, r) for r in tr])
            for m in ["ridge", "hgb"]:
                s_real = sk(TEST, fit_predict(m, real, TEST, "lags"))
                s_ph = np.mean([sk(TEST, fit_predict(m, stack([samples(phase_randomized(d[r][0], np.random.default_rng(5000 + s)), d[r][1], h, r) for r in tr]), TEST, "lags", seed=s)) for s in range(3)])
                rows.append(dict(data=name, h=h * 5, test=te_s, model=m, real=s_real, phase=s_ph, diff=s_real - s_ph, n_test=len(TEST["y"])))
B = pd.DataFrame(rows); B.to_csv("../results/robust_sensor_anomalies.csv", index=False); print(B.round(3).to_string(index=False))

# ---------------------------------------------------------------- C
rng = np.random.default_rng(0)
def ci(a, b, z, keys, Bn=4000):
    df = pd.DataFrame(dict(a=a, b=b, z=z, k=keys)).groupby("k").sum(); idx = rng.integers(0, len(df), (Bn, len(df)))
    d = (df.b.values[idx].sum(1) - df.a.values[idx].sum(1)) / df.z.values[idx].sum(1)
    return (df.b.sum() - df.a.sum()) / df.z.sum(), np.percentile(d, 2.5), np.percentile(d, 97.5), len(df)
D = pd.read_csv("../results/confirm_forecast_preds.csv.gz", parse_dates=["t"]); D = D[D.tag == "world"]
D["se"] = (D.y - D.p) ** 2; D["se0"] = (D.y - D["last"]) ** 2; D["sch"] = D.room.str[:2]
D["date"] = D.t.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%m%d")
M = D.groupby(["world", "model", "h", "room", "sch", "date", "t"], as_index=False)[["se", "se0"]].mean()   # average over seeds
rows = []
for model in ["ridge", "hgb", "gru"]:
    for sch in ["VA", "VF"]:
        for h in [3, 6, 12]:
            a = M[(M.world == "real") & (M.model == model) & (M.sch == sch) & (M.h == h)].sort_values(["room", "t"])
            b = M[(M.world == "phase") & (M.model == model) & (M.sch == sch) & (M.h == h)].sort_values(["room", "t"])
            r1 = ci(a.se.values, b.se.values, a.se0.values, (a.room + a.date).values); r2 = ci(a.se.values, b.se.values, a.se0.values, a.date.values)
            rows.append(dict(model=model, test=sch, h=h * 5, diff=r1[0], roomday_lo=r1[1], roomday_hi=r1[2], n_roomdays=r1[3], date_lo=r2[1], date_hi=r2[2], n_dates=r2[3]))
C = pd.DataFrame(rows); C.to_csv("../results/robust_intervals_main.csv", index=False)
print("\nC1. real - phase, main study, intervals by room-day vs by school-date\n", C.round(3).to_string(index=False))
X = pd.read_csv("../results/ext_forecast_preds.csv.gz"); X["se"] = (X.y - X.p) ** 2; X["se0"] = (X.y - X["last"]) ** 2
X["session"] = X.segment.str.split("#").str[0]; X["site"] = X.session.str.split("_").str[1]
MX = X.groupby(["world", "model", "h", "segment", "session", "site", "t"], as_index=False)[["se", "se0"]].mean()
rows = []
for model in ["ridge", "hgb", "gru"]:
    for h in [1, 3, 6, 12]:
        a = MX[(MX.world == "real") & (MX.model == model) & (MX.h == h)].sort_values(["segment", "t"]); b = MX[(MX.world == "phase") & (MX.model == model) & (MX.h == h)].sort_values(["segment", "t"])
        r1 = ci(a.se.values, b.se.values, a.se0.values, a.session.values); r2 = ci(a.se.values, b.se.values, a.se0.values, a.site.values)
        # leave ETSEIB out
        k = (a.site != "ETSEIB").values; r3 = ci(a.se.values[k], b.se.values[k], a.se0.values[k], a.site.values[k])
        rows.append(dict(model=model, h=h * 5, diff=r1[0], session_lo=r1[1], session_hi=r1[2], site_lo=r2[1], site_hi=r2[2], n_sites=r2[3], diff_noETSEIB=r3[0], noE_lo=r3[1], noE_hi=r3[2]))
CX = pd.DataFrame(rows); CX.to_csv("../results/robust_intervals_ext.csv", index=False)
print("\nC2. real - phase, external, intervals by session vs by site, and without ETSEIB\n", CX.round(3).to_string(index=False))
