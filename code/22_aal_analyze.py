"""Y1 statistics from room-week error sums: pooled skill, real - noise, nonlinear - ridge, per room."""
import numpy as np, pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
D = pd.read_csv("../results/aal_forecast_roomweek.csv")
A = D.groupby(["world", "model", "h", "room", "week"], as_index=False)[["se", "se0", "n"]].mean()   # average seeds
A["k"] = A.room + "|" + A.week
rng = np.random.default_rng(0)
def T(w, m, h): return A[(A.world == w) & (A.model == m) & (A.h == h)].set_index("k").sort_index()
def boot(a, b, z, B=2000):
    idx = rng.integers(0, len(a), (B, len(a))); d = (b[idx].sum(1) - a[idx].sum(1)) / z[idx].sum(1)
    return (b.sum() - a.sum()) / z.sum(), np.percentile(d, 2.5), np.percentile(d, 97.5)
rows = []
for h in sorted(A.h.unique()):
    for m in ["ridge", "hgb", "gru"]:
        r_, p_ = T("real", m, h), T("phase", m, h).reindex(T("real", m, h).index)
        d = boot(r_.se.values, p_.se.values, r_.se0.values)
        pr = r_.groupby("room")[["se", "se0"]].sum(); pp = p_.groupby("room")[["se"]].sum()
        row = dict(h=h * 5, model=m, skill_real=1 - r_.se.sum() / r_.se0.sum(), skill_phase=1 - p_.se.sum() / r_.se0.sum(),
                   real_minus_phase=d[0], lo=d[1], hi=d[2], rooms_real_better=int((pr.se < pp.se).sum()),
                   room_skill_real_min=(1 - pr.se / pr.se0).min(), room_skill_real_max=(1 - pr.se / pr.se0).max(), windows=int(r_.n.sum()))
        if m != "ridge":
            rr = T("real", "ridge", h).reindex(r_.index); e = boot(r_.se.values, rr.se.values, r_.se0.values)
            row.update(minus_ridge=e[0], mr_lo=e[1], mr_hi=e[2])   # skill(model) - skill(ridge)
        rows.append(row)
R = pd.DataFrame(rows); R.to_csv("../results/aal_forecast_summary.csv", index=False); print(R.round(3).to_string(index=False))
P = A[A.world == "real"].groupby(["h", "model", "room"])[["se", "se0"]].sum(); P["skill"] = 1 - P.se / P.se0
print(P.skill.unstack("room").round(3).to_string())
