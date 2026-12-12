"""Post-review: nonlinear minus ridge (both trained on real classrooms) on external data, clustered by site."""
import numpy as np, pandas as pd
X = pd.read_csv("../results/ext_forecast_preds.csv.gz"); X = X[X.world == "real"]
X["se"] = (X.y - X.p) ** 2; X["se0"] = (X.y - X["last"]) ** 2
X["site"] = X.segment.str.split("#").str[0].str.split("_").str[1]
M = X.groupby(["model", "h", "segment", "site", "t"], as_index=False)[["se", "se0"]].mean()
rng = np.random.default_rng(0); rows = []
for m in ["hgb", "gru"]:
    for h in [1, 3, 6, 12]:
        a = M[(M.model == "ridge") & (M.h == h)].sort_values(["segment", "t"]); b = M[(M.model == m) & (M.h == h)].sort_values(["segment", "t"])
        for excl in [False, True]:
            k = (a.site != "ETSEIB").values if excl else np.ones(len(a), bool)
            df = pd.DataFrame(dict(a=a.se.values[k], b=b.se.values[k], z=a.se0.values[k], s=a.site.values[k])).groupby("s").sum()
            idx = rng.integers(0, len(df), (4000, len(df))); d = (df.a.values[idx].sum(1) - df.b.values[idx].sum(1)) / df.z.values[idx].sum(1)
            rows.append(dict(model=m, h=h * 5, without_ETSEIB=excl, minus_ridge=(df.a.sum() - df.b.sum()) / df.z.sum(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), sites=len(df)))
R = pd.DataFrame(rows); R.to_csv("../results/robust_ext_vs_ridge_site.csv", index=False); print(R.round(3).to_string(index=False))
