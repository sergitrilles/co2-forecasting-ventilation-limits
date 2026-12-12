"""X2: with measured head counts, is the single-zone model identifiable in practice?
Protocol: reports/07b_external_validation_protocol.md, Section 4. Run once."""
import numpy as np, pandas as pd
from scipy.stats import binomtest
from ext import load_ext

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
E, _ = load_ext()
ORDER = {"None_v": 0, "SS": 1, "Cross": 2}
G_NOM = 0.0045 * 3.6          # m3/h per person (4.5 mL/s, nominal, unverified)


def design(sess, ce_rule):
    rows = []
    co2_all = sess.co2.dropna()
    ce = {"main": min(420.0, co2_all.quantile(.02)), "c400": 400.0, "min": co2_all.min() - 1.0}[ce_rule]
    for _, g in sess.groupby("segment"):
        s = g.set_index("Datetime")
        idx = pd.date_range(s.index.min(), s.index.max(), freq="1min"); s = s.reindex(idx)
        xs = (s.co2 - ce).rolling(5, center=True, min_periods=5).mean()
        y = (xs.shift(-3) - xs.shift(2)) / (5 / 60.0)                       # ppm/h over a 5-min difference
        xm = (s.co2 - ce).rolling(6, min_periods=6).mean().shift(-3)        # mean over t-2..t+3
        nm = s.Occupancy.rolling(6, min_periods=6).mean().shift(-3)
        rows.append(pd.DataFrame(dict(y=y, x=xm, N=nm, vent=s.Ventilation)))
    D = pd.concat(rows).dropna(subset=["y", "x", "N", "vent"])
    return D, ce


def fit(D, use_N=True):
    labs = [m for m, n in D.vent.value_counts().items() if n >= 15]
    D = D[D.vent.isin(labs)]
    if len(D) < 30 or not labs:
        return None
    X = np.column_stack(([D.N.values] if use_N else []) + [-(D.x.values * (D.vent.values == m)) for m in labs])
    beta, *_ = np.linalg.lstsq(X, D.y.values, rcond=None)
    res = D.y.values - X @ beta
    out = dict(n=len(D), rss=float((res ** 2).sum()), tss=float((D.y.values ** 2).sum()), r2=1 - (res ** 2).sum() / ((D.y.values - D.y.values.mean()) ** 2).sum())
    k = 0
    if use_N:
        out["a"] = beta[0]; k = 1
    for j, m in enumerate(labs):
        out["lam_" + m] = beta[k + j]
    out["labs"] = labs
    return out


def run(ce_rule):
    R = []
    for mid, sess in E.groupby("Measure_ID"):
        valid = sess.dropna(subset=["co2", "Occupancy"])
        if len(valid) < 60 or valid.Occupancy.max() - valid.Occupancy.min() < 5:
            continue
        D, ce = design(sess, ce_rule)
        f = fit(D, True); f0 = fit(D, False)
        if f is None:
            continue
        r = dict(session=mid, site=sess.site.iloc[0], ce=ce, n=f["n"], r2=f["r2"], a=f["a"], r2_noN=f0["r2"], rss_ratio=f0["rss"] / f["rss"])
        for m in f["labs"]:
            r["lam_" + m] = f["lam_" + m]; r["lam0_" + m] = f0["lam_" + m]
        R.append(r)
    return pd.DataFrame(R)


for rule in ["main", "c400", "min"]:
    R = run(rule); lam = [c for c in R if c.startswith("lam_")]
    if rule == "main":
        R.to_csv("../results/ext_identifiability.csv", index=False); print(R.round(2).to_string())
    adm = (R.a > 0) & (R[lam].fillna(1) > 0).all(axis=1)
    pairs = []
    for _, r in R.iterrows():
        ms = [m for m in ORDER if ("lam_" + m) in r and not pd.isna(r["lam_" + m])]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                pairs.append(r["lam_" + ms[j]] > r["lam_" + ms[i]])      # ms follows ORDER, so j should exceed i
    V = G_NOM * 1e6 / R.a[R.a > 0]
    bt = binomtest(int(sum(pairs)), len(pairs), 0.5, alternative="greater") if pairs else None
    print(f"\n[C_e rule = {rule}] eligible sessions {len(R)} (sites {R.site.nunique()})")
    print(f"  X2a admissible (a>0 and all lambda>0): {adm.sum()}/{len(R)} = {adm.mean():.2f};  a>0: {(R.a>0).mean():.2f}")
    print(f"  X2b ordered pairs: {sum(pairs)}/{len(pairs)} = {np.mean(pairs) if pairs else float('nan'):.2f}; one-sided binomial p = {bt.pvalue if bt else float('nan'):.3f}")
    print(f"  X2c implied volume (m3), sessions with a>0: median {V.median():.0f}, IQR {V.quantile(.25):.0f}-{V.quantile(.75):.0f}, range {V.min():.0f}-{V.max():.0f}")
    print(f"  X2d residual sum of squares without N / with N: median {R.rss_ratio.median():.2f}; R2 with N median {R.r2.median():.2f}, without {R.r2_noN.median():.2f}")
    for m in ORDER:
        if "lam_" + m in R:
            print(f"     lambda {m}: with N median {R['lam_'+m].median():.2f} (n={R['lam_'+m].notna().sum()}), without N median {R['lam0_'+m].median():.2f}, negative with N: {(R['lam_'+m]<0).sum()}, without: {(R['lam0_'+m]<0).sum()}")
    if "lam_Mech" in R:
        print(f"     lambda Mech: with N median {R['lam_Mech'].median():.2f} (n={R['lam_Mech'].notna().sum()})")
