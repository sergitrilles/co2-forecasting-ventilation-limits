"""Statistics for C1-C4 from saved per-sample predictions. Cluster bootstrap over room-days."""
import numpy as np, pandas as pd, json
pd.set_option("display.width", 250, "display.max_columns", 40)
D = pd.read_csv("../results/confirm_forecast_preds.csv.gz", parse_dates=["t"])
D["day"] = D.room + "_" + D.t.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%m%d")
D["se"] = (D.y - D.p) ** 2; D["se0"] = (D.y - D["last"]) ** 2
D["cond"] = D.tag + "|" + D.world + "|" + D.model + "|" + D.kind
# per cluster sums, averaged over seeds
A = D.groupby(["cond", "h", "seed", "day", "room"], as_index=False).agg(se=("se", "sum"), se0=("se0", "sum"), n=("se", "size"))
A = A.groupby(["cond", "h", "day", "room"], as_index=False)[["se", "se0", "n"]].mean()
rng = np.random.default_rng(0); B = 2000


def table(cond, h):
    return A[(A.cond == cond) & (A.h == h)].set_index("day")


def skill_ci(cond, h):
    T = table(cond, h); se, se0 = T.se.values, T.se0.values
    idx = rng.integers(0, len(T), (B, len(T)))
    b = 1 - se[idx].sum(1) / se0[idx].sum(1)
    return 1 - se.sum() / se0.sum(), *np.percentile(b, [2.5, 97.5])


def diff_ci(c1, c2, h):
    T1, T2 = table(c1, h), table(c2, h); T2 = T2.reindex(T1.index)
    a, b_, z = T1.se.values, T2.se.values, T1.se0.values
    idx = rng.integers(0, len(T1), (B, len(T1)))
    d = (b_[idx].sum(1) - a[idx].sum(1)) / z[idx].sum(1)          # skill(c1) - skill(c2)
    rooms = T1.assign(se2=T2.se.values).groupby("room").apply(lambda q: q.se.sum() < q.se2.sum())
    return (b_.sum() - a.sum()) / z.sum(), *np.percentile(d, [2.5, 97.5]), int(rooms.sum()), int(len(rooms))


out = {}
H = sorted(A.h.unique())
print("=== skill (95% CI) by training world, LOSO, real confirmation data")
rows = []
for model in ["ridge", "hgb", "gru"]:
    for w in ["real", "phase", "iaaft", "reversed", "temperature"]:
        for h in H:
            s = skill_ci(f"world|{w}|{model}|lags", h); rows.append(dict(model=model, world=w, h=h, skill=s[0], lo=s[1], hi=s[2]))
S = pd.DataFrame(rows); S.to_csv("../results/confirm_skill_worlds.csv", index=False)
print(S.pivot_table(index=["model", "world"], columns="h", values="skill").round(3).to_string())
# R2 for the record
r2 = D[D.tag == "world"].groupby(["model", "world", "h", "seed"]).apply(lambda q: 1 - q.se.sum() / ((q.y - q.y.mean()) ** 2).sum()).groupby(["model", "world", "h"]).mean().unstack()
print("R2\n", r2.round(3).to_string()); r2.to_csv("../results/confirm_r2_worlds.csv")
print("persistence R2 by h:", D[(D.cond == "world|real|ridge|lags")].groupby("h").apply(lambda q: 1 - q.se0.sum() / ((q.y - q.y.mean()) ** 2).sum()).round(3).to_dict())
print("=== C1/C2: skill(real) - skill(surrogate world), 95% CI, rooms where real is better")
rows = []
for model in ["ridge", "hgb", "gru"]:
    for w in ["phase", "iaaft", "reversed", "temperature"]:
        for h in H:
            d = diff_ci(f"world|real|{model}|lags", f"world|{w}|{model}|lags", h)
            rows.append(dict(model=model, world=w, h=h, diff=d[0], lo=d[1], hi=d[2], rooms_real_better=d[3], rooms=d[4]))
C = pd.DataFrame(rows); C.to_csv("../results/confirm_world_diffs.csv", index=False)
print(C.round(3).to_string(index=False))
c1 = C[(C.model == "ridge") & (C.world == "phase")]
out["C1_holds"] = bool(((c1.lo >= -0.02) & (c1.hi <= 0.02)).all()); out["C1_not_rejected"] = bool((~((c1.lo > 0.02) | (c1.hi < -0.02))).all())
c2 = C[(C.model.isin(["hgb", "gru"])) & (C.world == "phase")]
out["C2_not_rejected"] = bool((c2.lo <= 0.02).all())
print("=== C3/C4")
rows = []
for h in H:
    same = diff_ci("same_rooms|real|hgb|lags+clock", "same_rooms|real|hgb|lags", h)
    loso = diff_ci("loso_clock|real|hgb|lags+clock", "world|real|hgb|lags", h)
    rows.append(dict(h=h, clock_gain_same_rooms=same[0], lo1=same[1], hi1=same[2], rooms1=same[3], clock_gain_loso=loso[0], lo2=loso[1], hi2=loso[2], rooms2=loso[3],
                     skill_random=skill_ci("random_split|real|hgb|lags+clock", h)[0], skill_same=skill_ci("same_rooms|real|hgb|lags+clock", h)[0],
                     skill_loso=skill_ci("loso_clock|real|hgb|lags+clock", h)[0],
                     skill_random_lags=skill_ci("random_split|real|hgb|lags", h)[0], skill_same_lags=skill_ci("same_rooms|real|hgb|lags", h)[0], skill_loso_lags=skill_ci("world|real|hgb|lags", h)[0]))
K = pd.DataFrame(rows); K.to_csv("../results/confirm_clock_split.csv", index=False); print(K.round(3).to_string(index=False))
k = K[K.h == 12].iloc[0]
out["C3_holds"] = bool(k.lo1 > 0 and k.hi2 < 0); out["C3_rejected"] = bool(k.hi1 < 0 or k.lo2 > 0)
out["C4_holds"] = bool(k.skill_random > k.skill_same > k.skill_loso)
# secondary: where does the error live?
print("=== share of squared error carried by the 10% largest true changes (ridge, real world)")
for h in H:
    q = D[(D.cond == "world|real|ridge|lags") & (D.h == h)]; ch = (q.y - q["last"]).abs(); top = ch >= ch.quantile(.9)
    print(h, "share of persistence SE:", round(q.se0[top].sum() / q.se0.sum(), 3), "| share of model SE:", round(q.se[top].sum() / q.se.sum(), 3),
          "| skill on top10%:", round(1 - q.se[top].sum() / q.se0[top].sum(), 3), "| skill on rest:", round(1 - q.se[~top].sum() / q.se0[~top].sum(), 3))
print(json.dumps(out, indent=1)); json.dump(out, open("../results/confirm_decisions.json", "w"), indent=1)
