"""X1 statistics: pooled and per site, cluster bootstrap over sessions."""
import numpy as np, pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
D = pd.read_csv("../results/ext_forecast_preds.csv.gz")
D["session"] = D.segment.str.split("#").str[0]; D["site"] = D.session.str.split("_").str[1]
D["se"] = (D.y - D.p) ** 2; D["se0"] = (D.y - D["last"]) ** 2; D["cond"] = D.world + "|" + D.model
A = D.groupby(["cond", "h", "seed", "session", "site"], as_index=False)[["se", "se0"]].sum().groupby(["cond", "h", "session", "site"], as_index=False)[["se", "se0"]].mean()
N = D[(D.cond == "real|ridge")].groupby("h").agg(windows=("y", "size"), sessions=("session", "nunique"), sites=("site", "nunique"))
print(N.to_string())
print("R2 persistence / ridge-real by h:")
for h, q in D[D.cond == "real|ridge"].groupby("h"):
    tss = ((q.y - q.y.mean()) ** 2).sum(); print(" ", h, round(1 - q.se0.sum() / tss, 3), round(1 - q.se.sum() / tss, 3))
rng = np.random.default_rng(0); B = 2000
def tab(c, h): return A[(A.cond == c) & (A.h == h)].set_index("session")
def diff(c1, c2, h):
    a, b = tab(c1, h), tab(c2, h).reindex(tab(c1, h).index)
    idx = rng.integers(0, len(a), (B, len(a)))
    d = (b.se.values[idx].sum(1) - a.se.values[idx].sum(1)) / a.se0.values[idx].sum(1)
    return (b.se.sum() - a.se.sum()) / a.se0.sum(), *np.percentile(d, [2.5, 97.5])
rows = []
for h in sorted(A.h.unique()):
    for m in ["ridge", "hgb", "gru"]:
        t = tab(f"real|{m}", h); tp = tab(f"phase|{m}", h)
        d = diff(f"real|{m}", f"phase|{m}", h)
        r = dict(h=h * 5, model=m, skill_real=1 - t.se.sum() / t.se0.sum(), skill_phase=1 - tp.se.sum() / tp.se0.sum(), real_minus_phase=d[0], lo=d[1], hi=d[2])
        # per site sign
        s = pd.DataFrame(dict(site=t.site, a=t.se, b=tp.reindex(t.index).se, z=t.se0)).groupby("site").sum()
        s = s[s.z > 0]; r["sites_real_better"] = int((s.a < s.b).sum()); r["sites"] = len(s)
        if m != "ridge":
            e = diff(f"real|{m}", "real|ridge", h); r.update(vs_ridge=e[0], vs_lo=e[1], vs_hi=e[2])
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv("../results/ext_forecast_summary.csv", index=False); print(R.round(3).to_string(index=False))
# per-site table at 30 min
h = 6
S = []
for m in ["ridge", "hgb", "gru"]:
    t = tab(f"real|{m}", h); tp = tab(f"phase|{m}", h).reindex(t.index)
    s = pd.DataFrame(dict(site=t.site, a=t.se, b=tp.se, z=t.se0)).groupby("site").sum()
    S.append(pd.DataFrame({f"{m}_real": 1 - s.a / s.z, f"{m}_phase": 1 - s.b / s.z}))
S = pd.concat(S, axis=1); S["sessions"] = tab("real|ridge", h).groupby("site").size(); S.to_csv("../results/ext_forecast_by_site_30min.csv"); print(S.round(3).to_string())
