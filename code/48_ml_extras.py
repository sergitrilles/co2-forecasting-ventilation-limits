"""Post-review forecasting extras on the stored confirmation predictions (protocol reports/07f_estimator_protocol.md, part B).
 1. Errors in ppm (MAE, RMSE) for persistence, an AR(1) mean-reversion baseline and the three models, per training world.
 2. AR(1) mean-reversion baseline: y - last = alpha_h + beta_h * last, fitted by OLS on the discovery data of the
    training school (leave-one-school-out, same split as the models).
 3. Skill restricted to timetable-occupied targets and to high-CO2 states (last >= 800 ppm; >= 1000 ppm has only 65 test windows per horizon).
 4. Equivalence (TOST-style) of real vs phase-randomised training for ridge (claim C1), margin +-0.02 in skill,
    90 % room-day cluster-bootstrap interval that also resamples the surrogate seed.
Output: results/ml_extras.txt, ml_extras_ppm.csv, ml_extras_subsets.csv."""
import numpy as np, pandas as pd
from prep import grid
from fc import samples, stack, HORIZONS

DISC, PURGE, B = 0.60, 36, 1000
rng = np.random.default_rng(0)
G = grid(); rooms = sorted(G)
P = pd.read_csv("../results/confirm_forecast_preds.csv.gz")
P = P[P.tag == "world"].copy()
P["t"] = pd.to_datetime(P.t, utc=True).dt.tz_convert("Europe/Madrid")
P["school"] = P.room.str[:2]; P["day"] = P.room + "|" + P.t.dt.date.astype(str)
# timetable occupancy at the target time
occ = pd.concat([pd.DataFrame(dict(room=r, tt=G[r].index, occ=G[r].occ.values.astype(bool))) for r in rooms])
P["tt"] = P.t + pd.to_timedelta(P.h * 5, unit="min")
P = P.merge(occ, on=["room", "tt"], how="left"); P["occ"] = P.occ.fillna(False).astype(bool)

# ---------------- AR(1) mean reversion fitted on the training school's discovery data
ar = {}
for h in HORIZONS:
    for s in ("VA", "VF"):
        tr = stack([samples(G[r].co2.values[:int(len(G[r]) * DISC)].astype(float), G[r].index[:int(len(G[r]) * DISC)], h, r) for r in rooms if not r.startswith(s)])
        A = np.c_[np.ones(len(tr["last"])), tr["last"]]; ar[(h, s)] = np.linalg.lstsq(A, tr["y"] - tr["last"], rcond=None)[0]
base = P[(P.world == "real") & (P.model == "ridge")].copy()
coef = np.array([ar[(h, s)] for h, s in zip(base.h, base.school)])
base["p"] = base["last"] + coef[:, 0] + coef[:, 1] * base["last"]; base["model"] = "AR(1)"; base["world"] = "real"
pers = P[(P.world == "real") & (P.model == "ridge")].copy(); pers["p"] = pers["last"]; pers["model"] = "persistence"
ALL = pd.concat([P, base, pers], ignore_index=True)
ALL["e"] = ALL.y - ALL.p; ALL["e0"] = ALL.y - ALL["last"]

# ---------------- 1+2. ppm errors (seed-averaged for surrogate worlds)
g = ALL.groupby(["h", "school", "model", "world", "seed"]).agg(MAE=("e", lambda v: v.abs().mean()), RMSE=("e", lambda v: np.sqrt((v ** 2).mean())),
                                                              skill=("e", "size"))
sk = ALL.groupby(["h", "school", "model", "world", "seed"]).apply(lambda d: 1 - (d.e ** 2).mean() / (d.e0 ** 2).mean())
g["skill"] = sk
T = g.groupby(["h", "school", "model", "world"]).mean().reset_index()
T["minutes"] = T.h * 5
T.to_csv("../results/ml_extras_ppm.csv", index=False)

# ---------------- 3. subsets
rows = []
for (h, school, model, world), d in ALL[ALL.world.isin(["real", "phase", "iaaft"])].groupby(["h", "school", "model", "world"]):
    for name, m in [("all", np.ones(len(d), bool)), ("occupied", d.occ.values), ("high_CO2_800", d["last"].values >= 800)]:
        z = d[m]
        if len(z) / z.seed.nunique() < 30: continue
        rows.append(dict(minutes=h * 5, test_school=school, model=model, world=world, subset=name, n=len(z) / z.seed.nunique(),
                         skill=1 - (z.e ** 2).mean() / (z.e0 ** 2).mean(), MAE=z.e.abs().mean(), MAE_pers=z.e0.abs().mean()))
S = pd.DataFrame(rows); S.to_csv("../results/ml_extras_subsets.csv", index=False)

# ---------------- 4. TOST-style equivalence, ridge real vs phase, per horizon and test school
out = []
for (h, school), d in ALL[(ALL.model == "ridge") & ALL.world.isin(["real", "phase"])].groupby(["h", "school"]):
    days = d.day.unique(); di = {k: i for i, k in enumerate(days)}
    real = d[d.world == "real"]; ph = d[d.world == "phase"]; seeds = sorted(ph.seed.unique())
    def agg(z):
        idx = z.day.map(di).values
        return np.bincount(idx, z.e.values ** 2, len(days)), np.bincount(idx, z.e0.values ** 2, len(days))
    rse, rse0 = agg(real); pse = {s: agg(ph[ph.seed == s])[0] for s in seeds}
    obs = np.mean([(rse.sum() - pse[s].sum()) for s in seeds]) / rse0.sum() * -1
    bs = []
    for _ in range(B):
        k = rng.integers(0, len(days), len(days)); s = seeds[rng.integers(len(seeds))]
        bs.append((pse[s][k].sum() - rse[k].sum()) / rse0[k].sum())   # skill(real) - skill(phase)
    lo, hi = np.percentile(bs, [5, 95])
    out.append(dict(minutes=h * 5, test_school=school, diff_real_minus_phase=obs, ci90_lo=lo, ci90_hi=hi, equivalent_within_0p02=bool(lo > -0.02 and hi < 0.02)))
E = pd.DataFrame(out)

with open("../results/ml_extras.txt", "w") as f:
    pd.set_option("display.width", 250)
    f.write("ppm errors and skill (seed-averaged), real training unless stated\n")
    f.write(T[T.world.isin(["real", "iaaft", "phase"])].pivot_table(index=["minutes", "school"], columns=["model", "world"], values="MAE").round(1).to_string() + "\n\n")
    f.write("RMSE ppm\n" + T[T.world.isin(["real"])].pivot_table(index=["minutes", "school"], columns="model", values="RMSE").round(1).to_string() + "\n\n")
    f.write("skill, real training\n" + T[T.world == "real"].pivot_table(index=["minutes", "school"], columns="model", values="skill").round(3).to_string() + "\n\n")
    f.write("AR(1) coefficients (alpha, beta) by horizon and held-out school\n" + str({k: np.round(v, 4).tolist() for k, v in ar.items()}) + "\n\n")
    f.write("skill by subset (real / phase / iaaft)\n" + S.pivot_table(index=["subset", "minutes", "test_school"], columns=["model", "world"], values="skill").round(3).to_string() + "\n\n")
    f.write("n per subset\n" + S[(S.model == "ridge") & (S.world == "real")].pivot_table(index=["subset", "minutes"], columns="test_school", values="n").round(0).to_string() + "\n\n")
    f.write("equivalence ridge real vs phase (margin 0.02, 90% cluster bootstrap incl. seed)\n" + E.round(4).to_string(index=False) + "\n")
print(open("../results/ml_extras.txt").read())
