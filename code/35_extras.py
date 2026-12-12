"""Additional statistics requested for the full manuscript (all on existing results; post hoc reporting additions):
 A. naive baselines on the Castellon confirmation partition: seasonal naive (same time previous day) and time-of-day
    climatology learnt on the other school's discovery data; skill relative to persistence, per test school and horizon;
 B. skill of the cross-school ridge and trees by occupancy regime (timetable occupied vs unoccupied) and horizon;
 C. Wilson 95% intervals for the key proportions;
 D. Holm-adjusted p-values for the per-room real-minus-noise contrasts (36 tests) and the per-room feedback contrasts (9).
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from prep import grid
pd.set_option("display.width", 250, "display.max_columns", 40)
G = grid(); DISC, PURGE = .6, 36; H = [1, 3, 6, 12, 24]
# ---------------- A
rows = []
for test in ["VA", "VF"]:
    train = [r for r in G if not r.startswith(test)]
    clim = pd.concat([G[r].iloc[:int(len(G[r]) * DISC)].co2.groupby(G[r].index[:int(len(G[r]) * DISC)].hour * 60 + G[r].index[:int(len(G[r]) * DISC)].minute).mean() for r in train], axis=1).mean(axis=1)
    for h in H:
        se_p = se_s = se_c = 0.0; n = 0
        for r in [r for r in G if r.startswith(test)]:
            x = G[r]; n0 = int(len(x) * DISC) + PURGE; c = x.co2.values.astype(float)
            idx = np.arange(max(n0, 288 + 12), len(c) - h)
            y = c[idx + h]; last = c[idx]; seas = c[idx + h - 288]
            mod = (x.index[idx + h].hour * 60 + x.index[idx + h].minute).values
            cl = clim.reindex(mod).values
            ok = ~np.isnan(y) & ~np.isnan(last) & ~np.isnan(seas) & ~np.isnan(np.concatenate([c[i - 11:i + 1] for i in idx]).reshape(len(idx), 12)).any(1)
            se_p += ((y - last)[ok] ** 2).sum(); se_s += ((y - seas)[ok] ** 2).sum(); se_c += ((y - cl)[ok] ** 2).sum(); n += ok.sum()
        rows.append(dict(test=test, h=h * 5, n=n, skill_seasonal_naive=1 - se_s / se_p, skill_climatology=1 - se_c / se_p))
A = pd.DataFrame(rows); A.to_csv("../results/naive_baselines.csv", index=False); print("A. naive baselines (skill over persistence)\n", A.round(3).to_string(index=False))
# ---------------- B
D = pd.read_csv("../results/confirm_forecast_preds.csv.gz", parse_dates=["t"]); D = D[(D.tag == "world") & (D.world == "real") & (D.model.isin(["ridge", "hgb", "gru"]))]
occ = pd.concat([x.occ.rename(r) for r, x in G.items()], axis=1)
D["tl"] = D.t.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid")
occ_long = occ.stack().rename("occ").reset_index().rename(columns={"level_0": "tl", "level_1": "room"})
D = D.merge(occ_long, on=["tl", "room"], how="left")
D["se"] = (D.y - D.p) ** 2; D["se0"] = (D.y - D["last"]) ** 2
B = D.groupby(["model", "h", "occ"]).apply(lambda q: pd.Series(dict(n=len(q), skill=1 - q.se.sum() / q.se0.sum(), share_se0=q.se0.sum()))).reset_index()
tot = B.groupby(["model", "h"]).share_se0.transform("sum"); B["share_of_persistence_error"] = B.share_se0 / tot
B["h"] = B.h * 5; B = B.drop(columns="share_se0"); B.to_csv("../results/skill_by_regime.csv", index=False)
print("\nB. skill by timetable regime (cross-school, trained on real)\n", B.round(3).to_string(index=False))
# ---------------- C
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - w, 3), round(c + w, 3)
props = {"UPC admissible estimates 31/42": (31, 42), "UPC ordered pairs 32/35": (32, 35), "UPC sensor order agreement 16/19": (16, 19),
         "UPC unventilated negative without N 9/9": (9, 9), "UPC single-sided negative without N 19/28": (19, 28), "UPC cross negative without N 5/30": (5, 30),
         "DCV rooms lower without N 9/9": (9, 9), "DCV rooms damper effect CI>0 with N 8/9": (8, 9)}
C = pd.DataFrame([dict(item=k, k=a, n=b, prop=round(a / b, 3), lo=wilson(a, b)[0], hi=wilson(a, b)[1]) for k, (a, b) in props.items()])
C.to_csv("../results/wilson_intervals.csv", index=False); print("\nC. Wilson intervals\n", C.to_string(index=False))
# ---------------- D
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
F = pd.read_csv("../results/room_forest.csv"); F = F[F.h == 60].copy()
se = (F.hi - F.lo) / (2 * 1.96); F["z"] = F["diff"] / se; F["p"] = 2 * norm.sf(np.abs(F.z)); F["p_holm"] = holm(F.p.values)
F.to_csv("../results/room_forest_holm.csv", index=False)
print("\nD1. per-room real-minus-noise at 60 min, Holm across 36 tests: significant after adjustment ->",
      F[F.p_holm < .05].groupby(["model"]).apply(lambda q: f"{(q['diff']>0).sum()} positive, {(q['diff']<0).sum()} negative").to_dict())
M = pd.read_csv("../results/meta_feedback.csv"); se = (M.diff_hi - M.diff_lo) / (2 * 1.96)
M["p"] = 2 * norm.sf(np.abs(M["diff"] / se)); M["p_holm"] = holm(M.p.values); M.to_csv("../results/meta_feedback_holm.csv", index=False)
print("D2. feedback contrasts, Holm across 9 rooms: significant:", int((M.p_holm < .05).sum()), "/9 ->", M[["room", "diff", "p", "p_holm"]].round(4).to_dict("records"))
