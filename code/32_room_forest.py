"""Per-room real-minus-noise skill (main study, confirmation partition, cross-school transfer), with a day-level
bootstrap within each room (2,000). Also per-room skill of each model trained on real data."""
import numpy as np, pandas as pd
D = pd.read_csv("../results/confirm_forecast_preds.csv.gz", parse_dates=["t"]); D = D[(D.tag == "world") & (D.world.isin(["real", "phase"]))]
D["se"] = (D.y - D.p) ** 2; D["se0"] = (D.y - D["last"]) ** 2
D["day"] = D.t.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%m%d")
A = D.groupby(["world", "model", "h", "room", "day", "seed"], as_index=False)[["se", "se0"]].sum().groupby(["world", "model", "h", "room", "day"], as_index=False)[["se", "se0"]].mean()
rng = np.random.default_rng(0); rows = []
for (m, h, r), g in A.groupby(["model", "h", "room"]):
    a = g[g.world == "real"].set_index("day"); b = g[g.world == "phase"].set_index("day").reindex(a.index)
    idx = rng.integers(0, len(a), (2000, len(a)))
    d = (b.se.values[idx].sum(1) - a.se.values[idx].sum(1)) / a.se0.values[idx].sum(1)
    rows.append(dict(model=m, h=h * 5, room=r, school=r[:2], days=len(a), skill_real=1 - a.se.sum() / a.se0.sum(), skill_phase=1 - b.se.sum() / a.se0.sum(),
                     diff=(b.se.sum() - a.se.sum()) / a.se0.sum(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
R = pd.DataFrame(rows); R.to_csv("../results/room_forest.csv", index=False)
print(R[R.h == 60].pivot_table(index="room", columns="model", values="diff").round(3).to_string())
for m in ["ridge", "hgb", "gru"]:
    q = R[(R.h == 60) & (R.model == m)]
    print(m, "rooms real better:", (q["diff"] > 0).sum(), "/12; CI above 0:", (q.lo > 0).sum(), "; CI below 0:", (q.hi < 0).sum(),
          "| by test school, real better:", q.groupby("school").apply(lambda z: f"{(z['diff']>0).sum()}/6").to_dict())
