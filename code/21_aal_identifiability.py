"""Y2: with demand-controlled ventilation, does knowing occupancy matter? Protocol: reports/07c_aalborg_protocol.md, S4."""
import numpy as np, pandas as pd
from aal import load_aal

pd.set_option("display.width", 250, "display.max_columns", 40)
A = load_aal(); rng = np.random.default_rng(0)


def design(x):
    x = x.copy()
    day = x.index.date
    p2 = x.co2.groupby(day).transform(lambda v: v.quantile(.02))
    x["ex"] = x.co2 - np.minimum(420.0, p2)
    x["y"] = (x.ex.shift(-1) - x.ex.shift(1)) / (10 / 60.0)
    dt_ok = (x.index.to_series().diff(-1).abs() == pd.Timedelta("5min")) & (x.index.to_series().diff(1) == pd.Timedelta("5min"))
    m = (x.index.dayofweek < 5) & (x.index.hour >= 7) & (x.index.hour < 19) & dt_ok.values
    x = x[m].dropna(subset=["y", "ex", "N", "D", "W"])
    x["day"] = x.index.date
    return x


def fit(x, use_N=True):
    cols = ([x.N.values] if use_N else []) + [-x.ex.values, -x.ex.values * x.D.values / 100.0, -x.ex.values * (x.W.values > 0)]
    X = np.column_stack(cols); b, *_ = np.linalg.lstsq(X, x.y.values, rcond=None)
    names = (["a"] if use_N else []) + ["lam0", "lamD", "lamW"]
    return dict(zip(names, b))


rows = []
for r, raw in A.items():
    x = design(raw)
    f1, f0 = fit(x, True), fit(x, False)
    days = np.array(sorted(set(x.day))); grp = {d: np.flatnonzero(x.day.values == d) for d in days}
    B1, B0 = [], []
    for _ in range(1000):
        idx = np.concatenate([grp[d] for d in rng.choice(days, len(days))]); xb = x.iloc[idx]
        B1.append(fit(xb, True)["lamD"]); B0.append(fit(xb, False)["lamD"])
    B1, B0 = np.array(B1), np.array(B0)
    rows.append(dict(room=r, n=len(x), days=len(days), occ_frac=(x.N > 0).mean(), damper_open=(x.D > 50).mean(), a=f1["a"], V_implied=18000 / f1["a"] if f1["a"] > 0 else np.nan,
                     lam0=f1["lam0"], lamD=f1["lamD"], lamD_lo=np.percentile(B1, 2.5), lamD_hi=np.percentile(B1, 97.5), lamW=f1["lamW"],
                     lamD_noN=f0["lamD"], noN_lo=np.percentile(B0, 2.5), noN_hi=np.percentile(B0, 97.5), lam0_noN=f0["lam0"], lamW_noN=f0["lamW"],
                     diff_lo=np.percentile(B0 - B1, 2.5), diff_hi=np.percentile(B0 - B1, 97.5),
                     corr_N_D=np.corrcoef(x.N, x.D)[0, 1], corr_ex_D=np.corrcoef(x.ex, x.D)[0, 1]))
R = pd.DataFrame(rows); R.to_csv("../results/aal_identifiability.csv", index=False); print(R.round(3).to_string(index=False))
print(f"\nY2a lamD>0 with N: {(R.lamD>0).sum()}/6 (interval above 0: {(R.lamD_lo>0).sum()}/6)")
print(f"Y2b lamD without N < with N: {(R.lamD_noN<R.lamD).sum()}/6 (difference interval below 0: {(R.diff_hi<0).sum()}/6)")
print(f"Y2c a>0: {(R.a>0).sum()}/6; implied volume (m3): {R.V_implied.round(0).tolist()}")
print(f"Y2d lamW with N: {R.lamW.round(2).tolist()}")
