"""Z: does knowing occupancy recover the MAGNITUDE of the emission term when the volume is known?
Protocol: reports/07d_sdu_protocol.md. Run once."""
from pathlib import Path
import numpy as np, pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 40)
SDU = Path(__file__).resolve().parents[1] / "data" / "external" / "sdu_9959417" / "extracted" / "filleddata"
VOL = {1: 461.48, 2: 418.75, 3: 418.75}
G_REF = 0.0042 * 295 / 273          # L/s per person
rng = np.random.default_rng(0)


def load(room, var):
    d = pd.read_csv(SDU / f"{var}_room_{room}.csv")
    d["minute"] = pd.to_timedelta(d.Time).dt.total_seconds() // 60
    return d.set_index(["DayId", "minute"])[[f"room_{room}", "Workday"]].rename(columns={f"room_{room}": var})


def room_frame(room, step=5, q=0.02):
    X = load(room, "co2").join(load(room, "occupant_count")[["occupant_count"]]).join(load(room, "vav")[["vav"]])
    X = X.rename(columns={"co2": "C", "occupant_count": "N", "vav": "D"}).reset_index()
    X = X[X.minute % step == 0].sort_values(["DayId", "minute"])
    X["Ce"] = X.groupby("DayId").C.transform(lambda v: v.quantile(q))
    X["x"] = X.C - X.Ce
    g = X.groupby("DayId")
    X["y"] = (g.x.shift(-1) - g.x.shift(1)) / (2 * step / 60.0)
    X = X[(X.Workday.astype(str) == "True") & (X.minute >= 360) & (X.minute < 1020)].dropna(subset=["y", "x", "N", "D"])
    return X


def fit(X, use_N=True):
    Z = np.column_stack(([X.N.values] if use_N else []) + [-X.x.values, -X.x.values * X.D.values / 100.0])
    b, *_ = np.linalg.lstsq(Z, X.y.values, rcond=None)
    return dict(zip((["a"] if use_N else []) + ["lam0", "lamD"], b))


def run(step=5, q=0.02, B=1000, tag="main"):
    rows = []
    for room in (1, 2, 3):
        X = room_frame(room, step, q); f1, f0 = fit(X), fit(X, False)
        days = X.DayId.unique(); idx = {d: np.flatnonzero(X.DayId.values == d) for d in days}
        bs = []
        for _ in range(B):
            Xb = X.iloc[np.concatenate([idx[d] for d in rng.choice(days, len(days))])]
            b1, b0 = fit(Xb), fit(Xb, False); bs.append((b1["a"], b1["lamD"], b0["lamD"]))
        bs = np.array(bs); V = VOL[room]
        Vhat = 3.6e6 * G_REF / f1["a"] if f1["a"] > 0 else np.nan
        rows.append(dict(tag=tag, room=room, n=len(X), days=len(days), occ_mean=X.N.mean(), occ_max=X.N.max(), excess_p90=X.x.quantile(.9),
                         a=f1["a"], a_lo=np.percentile(bs[:, 0], 2.5), a_hi=np.percentile(bs[:, 0], 97.5),
                         V_true=V, V_hat=Vhat, ratio=Vhat / V,
                         ratio_lo=3.6e6 * G_REF / np.percentile(bs[:, 0], 97.5) / V, ratio_hi=3.6e6 * G_REF / max(np.percentile(bs[:, 0], 2.5), 1e-9) / V,
                         g_implied_mLs=f1["a"] * V / 3.6e6 * 1000, lam0=f1["lam0"], lamD=f1["lamD"],
                         lamD_lo=np.percentile(bs[:, 1], 2.5), lamD_hi=np.percentile(bs[:, 1], 97.5),
                         lamD_noN=f0["lamD"], lam0_noN=f0["lam0"], diff_lo=np.percentile(bs[:, 2] - bs[:, 1], 2.5), diff_hi=np.percentile(bs[:, 2] - bs[:, 1], 97.5)))
    return pd.DataFrame(rows)


R = run()
S = pd.concat([run(5, 0.05, 200, "Ce=p05"), run(10, 0.02, 200, "deriv+-10min"), run(1, 0.02, 200, "1-min data")])
R.to_csv("../results/sdu_magnitude.csv", index=False); S.to_csv("../results/sdu_magnitude_sensitivity.csv", index=False)
print(R.round(3).to_string(index=False)); print()
print(S[["tag", "room", "a", "ratio", "g_implied_mLs", "lamD", "lamD_noN"]].round(3).to_string(index=False))
ok = R.ratio.between(0.7, 1.43); low = (R.ratio < 0.7) | (R.ratio > 1.43)
print(f"\nZ1 magnitude recovered (ratio in [0.7,1.43]): {ok.sum()}/3; outside: {low.sum()}/3 -> {'RECOVERED' if ok.sum() >= 2 else ('NOT RECOVERED' if low.sum() >= 2 else 'undecided')}")
print(f"   implied emission per person (mL/s, plausible 3.6-5.6): {R.g_implied_mLs.round(2).tolist()}")
print(f"Z2 lamD>0 with N: {(R.lamD > 0).sum()}/3 (interval above 0: {(R.lamD_lo > 0).sum()}/3)")
print(f"Z3 lamD(noN) < lamD(N): {(R.lamD_noN < R.lamD).sum()}/3 (difference interval below 0: {(R.diff_hi < 0).sum()}/3)")
