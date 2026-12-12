"""POST HOC (not pre-specified). Does the fitted emission scale depend on sensor position within the same room and time?
UPC sessions have up to three usable CO2 sensors (C1, C2, D) at known grid positions (1-3 window side, 4-6 door side;
columns C1, C2, D give the position). For every session with >= 2 sensors, the model dx/dt = a N - lambda_m x is fitted
separately per sensor on the common time stamps. Stated before running:
  if the scale deficit seen elsewhere were mainly a mixing / sensor-position effect, the coefficient a should differ
  substantially between sensors in the same session (ratio max/min well above 1.5); if a is similar across sensors,
  within-room position does not explain it."""
import numpy as np, pandas as pd
from ext import load_ext
pd.set_option("display.width", 250, "display.max_columns", 40)
E, _ = load_ext()
SENS = {"CO2C1": "C1", "CO2C2": "C2", "CO2D": "D"}


def design(sess, col):
    rows = []
    v = sess[col]; ce = min(420.0, v.dropna().quantile(.02)) if v.notna().sum() else np.nan
    for _, g in sess.groupby("segment"):
        s = g.set_index("Datetime"); s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
        x = s[col] - ce
        xs = x.rolling(5, center=True, min_periods=5).mean()
        y = (xs.shift(-3) - xs.shift(2)) / (5 / 60.0)
        xm = x.rolling(6, min_periods=6).mean().shift(-3); nm = s.Occupancy.rolling(6, min_periods=6).mean().shift(-3)
        rows.append(pd.DataFrame(dict(y=y, x=xm, N=nm, vent=s.Ventilation)))
    return pd.concat(rows)


def fit(D):
    labs = [m for m, n in D.vent.value_counts().items() if n >= 15]; D = D[D.vent.isin(labs)]
    if len(D) < 30: return None
    X = np.column_stack([D.N.values] + [-(D.x.values * (D.vent.values == m)) for m in labs])
    b, *_ = np.linalg.lstsq(X, D.y.values, rcond=None)
    return dict(a=b[0], **{"lam_" + m: b[1 + j] for j, m in enumerate(labs)})


rows = []
for mid, sess in E.groupby("Measure_ID"):
    ok = [c for c in SENS if sess[c].notna().sum() >= 60]
    if len(ok) < 2 or sess.Occupancy.max() - sess.Occupancy.min() < 5: continue
    Ds = {c: design(sess, c) for c in ok}
    idx = None
    for c in ok:
        good = Ds[c].dropna(subset=["y", "x", "N", "vent"]).index
        idx = good if idx is None else idx.intersection(good)
    if idx is None or len(idx) < 60: continue
    for c in ok:
        f = fit(Ds[c].loc[idx])
        if f is None: continue
        pos = sess[SENS[c]].dropna().iloc[0] if sess[SENS[c]].notna().any() else np.nan
        rows.append(dict(session=mid, site=sess.site.iloc[0], sensor=SENS[c], position=pos, n=len(idx), **f))
R = pd.DataFrame(rows); R.to_csv("../results/ext_sensor_position.csv", index=False)
S = R[R.a > 0].groupby("session").agg(k=("a", "size"), a_min=("a", "min"), a_max=("a", "max"))
S = S[S.k >= 2]; S["ratio"] = S.a_max / S.a_min
print("sessions with >=2 sensors and positive a:", len(S), "| sessions in table:", R.session.nunique())
print("max/min ratio of a across sensors within a session: median %.2f, IQR %.2f-%.2f, share > 1.5: %.2f, share > 2: %.2f" % (
    S.ratio.median(), S.ratio.quantile(.25), S.ratio.quantile(.75), (S.ratio > 1.5).mean(), (S.ratio > 2).mean()))
# position effect: window side (1-3) vs door side (4-6), paired within session
R["side"] = np.where(R.position <= 3, "window", np.where(R.position >= 4, "door", "unknown"))
P = R[(R.a > 0) & (R.side != "unknown")].groupby(["session", "side"]).a.mean().unstack().dropna()
if len(P):
    lr = np.log(P.window / P.door)
    print(f"paired sessions with both sides: {len(P)}; median a(window)/a(door) = {np.exp(lr.median()):.2f}; window higher in {(lr > 0).sum()}/{len(lr)}")
# does the ventilation ORDER agree across sensors?
agree = []; tot = 0
for mid, g in R.groupby("session"):
    labs = [c for c in g.columns if c.startswith("lam_") and g[c].notna().all()]
    if len(labs) < 2: continue
    orders = [tuple(np.argsort(g.iloc[i][labs].values)) for i in range(len(g))]
    tot += 1; agree.append(len(set(orders)) == 1)
print(f"sessions with >=2 labels and >=2 sensors: {tot}; same ordering of air-change rates across all sensors: {sum(agree)}/{tot}")
print(R.round(2).to_string(index=False))

# co-scaling: across sensor pairs in the same session, does log(a_i/a_j) track log(lambda_i/lambda_j)?
from itertools import combinations
from scipy.stats import spearmanr
pairs = []
for mid, g in R[R.a > 0].groupby("session"):
    labs = [c for c in g.columns if c.startswith("lam_")]
    for (_, r1), (_, r2) in combinations(g.iterrows(), 2):
        for l in labs:
            if pd.notna(r1[l]) and pd.notna(r2[l]) and r1[l] > 0 and r2[l] > 0:
                pairs.append(dict(session=mid, label=l, la=np.log(r1.a / r2.a), ll=np.log(r1[l] / r2[l])))
Pp = pd.DataFrame(pairs); Pp.to_csv("../results/ext_sensor_coscaling.csv", index=False)
rho = spearmanr(Pp.la, Pp.ll)
slope = np.polyfit(Pp.la, Pp.ll, 1)[0]
print(f"co-scaling across sensor pairs: n={len(Pp)} pairs in {Pp.session.nunique()} sessions; Spearman rho={rho[0]:.2f} (p={rho[1]:.1e}); OLS slope of log-lambda ratio on log-a ratio={slope:.2f}")
