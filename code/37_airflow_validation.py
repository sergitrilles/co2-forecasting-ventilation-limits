"""W1-W4: validation against measured airflow (ROBOD rooms 3-5, Aalto lab room). Protocol: reports/07e_airflow_protocol.md."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
pd.set_option("display.width", 250, "display.max_columns", 40)
ROOT = Path(__file__).resolve().parents[1] / "data" / "external"
VOL = {"ROBOD 3": 413.2, "ROBOD 4": 581.7, "ROBOD 5": 1363.3, "Aalto": 2.69 * 2.71 * 3.0}
G = {"ROBOD 3": 0.0046, "ROBOD 4": 0.0046, "ROBOD 5": 0.0046, "Aalto": 0.0045}
rng = np.random.default_rng(0); B = 1000


def robod(r):
    d = pd.read_csv(ROOT / "robod_19234530" / f"combined_Room{r}.csv")
    t = pd.to_datetime(d.timestamp.str.slice(0, 16))
    d = pd.DataFrame(dict(C=d.indoor_co2.values, Cout=d.outdoor_co2.values, Q=d.supply_air_flow.values, N=d.occupant_count.values), index=t)
    d["day"] = d.index.date
    d["y_step"] = 5
    return d


def aalto():
    parts = []
    for f in ["training_data_1.csv", "training_data_2.csv", "ventilation_test.csv"]:
        d = pd.read_csv(ROOT / "aalto_18299691" / f)
        t = pd.to_datetime(d.time)
        x = pd.DataFrame(dict(C=d["Room CO2 (ppm)"].values, Q=np.clip(d["Supply airflow (l/s)"].values, 0, None) * 3.6, N=d["Occupant count"].values,
                              Cout=d["Supply air CO2 (ppm)"].values if "Supply air CO2 (ppm)" in d else np.nan), index=t)
        x["file"] = f; parts.append(x)
    d = pd.concat(parts); d = d[~d.index.duplicated()].sort_index(); d["day"] = d.file + "_" + pd.Series(d.index.date, index=d.index).astype(str)
    return d


def prepare(d, name, baseline="p02"):
    d = d.copy()
    if baseline == "p02":
        d["Ce"] = d.groupby("day").C.transform(lambda v: v.quantile(.02))
    else:
        d["Ce"] = d.Cout
    d["x"] = d.C - d.Ce
    step = 5 if name.startswith("ROBOD") else 5          # minutes
    s = d.x
    if name.startswith("ROBOD"):
        d = d.asfreq("5min") if False else d
        lead, lag = s.shift(-1), s.shift(1); span = (d.index.to_series().shift(-1) - d.index.to_series().shift(1)).dt.total_seconds() / 3600
    else:
        lead, lag = s.shift(-5), s.shift(5); span = (d.index.to_series().shift(-5) - d.index.to_series().shift(5)).dt.total_seconds() / 3600
    d["y"] = (lead - lag) / span
    expected = 10 / 60
    d = d[(span - expected).abs() < 1e-6]
    if name.startswith("ROBOD"):
        h = d.index.hour; d = d[(d.index.dayofweek < 5) & (h >= 7) & (h < 20)]
    return d.dropna(subset=["y", "x", "Q", "N"])


def suff(X, y, day):
    return {k: (X[day == k].T @ X[day == k], X[day == k].T @ y[day == k]) for k in np.unique(day)}


def solve(S, ks):
    return np.linalg.lstsq(sum(S[k][0] for k in ks), sum(S[k][1] for k in ks), rcond=None)[0]


def meas_fit(d, name):
    V = VOL[name]; aphys = 3.6e6 * G[name] / V
    X1 = np.column_stack([d.N.values, -(d.Q.values / V) * d.x.values, -d.x.values]); X0 = X1[:, 1:]
    day = d.day.astype(str).values; S1, S0 = suff(X1, d.y.values, day), suff(X0, d.y.values, day); days = np.unique(day)
    b1, b0 = solve(S1, days), solve(S0, days); bs = []
    for _ in range(B):
        k = rng.choice(days, len(days)); c1, c0 = solve(S1, k), solve(S0, k); bs.append((c1[0] / aphys, c1[1], c0[0], c1[1] / (c1[0] / aphys) if c1[0] > 0 else np.nan))
    bs = np.array(bs)
    q = lambda j: (np.nanpercentile(bs[:, j], 2.5), np.nanpercentile(bs[:, j], 97.5))
    return dict(room=name, n=len(d), days=len(days), occ_mean=d.N.mean(), Q_mean_m3h=d.Q.mean(), x_p90=d.x.quantile(.9),
                a=b1[0], a_phys=aphys, c_a=b1[0] / aphys, c_a_ci=q(0), k=b1[1], k_ci=q(1), lam0=b1[2], k_over_ca=b1[1] / (b1[0] / aphys), k_over_ca_ci=q(3),
                k_noN=b0[0], k_noN_ci=q(2), lam0_noN=b0[1])


rows, rows_s = [], []
data = {f"ROBOD {r}": robod(r) for r in (3, 4, 5)}; data["Aalto"] = aalto()
for name, raw in data.items():
    rows.append(meas_fit(prepare(raw, name, "p02"), name))
    try:
        rows_s.append(meas_fit(prepare(raw, name, "measured"), name))
    except Exception as e:
        print("sensitivity failed for", name, e)
R = pd.DataFrame(rows); Rs = pd.DataFrame(rows_s)
R.to_csv("../results/airflow_validation.csv", index=False); Rs.to_csv("../results/airflow_validation_sensitivity.csv", index=False)
show = ["room", "n", "days", "occ_mean", "Q_mean_m3h", "x_p90", "c_a", "c_a_ci", "k", "k_ci", "k_over_ca", "k_over_ca_ci", "lam0", "k_noN", "k_noN_ci", "lam0_noN"]
fmt = lambda v: tuple(round(z, 3) for z in v) if isinstance(v, tuple) else (round(v, 3) if isinstance(v, float) else v)
print(R[show].applymap(fmt).to_string(index=False)); print("\nsensitivity (measured outdoor / supply baseline)"); print(Rs[show].applymap(fmt).to_string(index=False))
inr = lambda v, lo, hi: (v >= lo) & (v <= hi)
w1 = inr(R.c_a, .7, 1.43); w2 = inr(R.k_over_ca, .67, 1.5); w4 = R.k_noN < R.k
print(f"\nW1 scale recovered (c_a in [0.7,1.43]): {w1.sum()}/4 -> {'RECOVERED' if w1.sum() >= 3 else ('NOT RECOVERED' if (~w1).sum() >= 3 else 'undecided')}")
print(f"W2 co-scaling (k/c_a in [0.67,1.5]): {w2.sum()}/4 -> {'SUPPORTED' if w2.sum() >= 3 else 'NOT SUPPORTED'}")
print(f"W4 omission lowers k: {w4.sum()}/4 -> {'SUPPORTED' if w4.sum() >= 3 else 'NOT SUPPORTED'}")
# ---------------- W3 blind daily airflow (ROBOD)
w3 = []
for name in ["ROBOD 3", "ROBOD 4", "ROBOD 5"]:
    d = prepare(data[name], name, "p02"); V = VOL[name]
    good = [k for k, g in d.groupby("day") if len(g) >= 60 and g.N.max() - g.N.min() >= 3]
    d = d[d.day.isin(good)]; days = sorted(good)
    cols = [d.N.values] + [-(d.x.values * (d.day.values == k)) for k in days]
    b = np.linalg.lstsq(np.column_stack(cols), d.y.values, rcond=None)[0]; a = b[0]; lam = b[1:]
    Qhat = 3.6e6 * G[name] * lam / a; Qmeas = np.array([d[d.day == k].Q.mean() for k in days])
    ok = np.isfinite(Qhat)
    rho = spearmanr(Qhat[ok], Qmeas[ok]); ratio = np.median(Qhat[ok] / np.where(Qmeas[ok] > 0, Qmeas[ok], np.nan))
    w3.append(dict(room=name, days=len(days), a=a, c_a=a / (3.6e6 * G[name] / V), rho=rho[0], p=rho[1], median_ratio=ratio, Qmeas_med=np.median(Qmeas), Qhat_med=np.median(Qhat)))
    pd.DataFrame(dict(day=[str(k) for k in days], Qhat=Qhat, Qmeas=Qmeas, lam=lam)).to_csv(f"../results/airflow_blind_{name.replace(' ', '')}.csv", index=False)
W3 = pd.DataFrame(w3); W3.to_csv("../results/airflow_blind_summary.csv", index=False); print("\nW3 blind daily airflow\n", W3.round(3).to_string(index=False))
print(f"W3a correlation >0, p<0.05: {((W3.rho > 0) & (W3.p < .05)).sum()}/3; W3b median ratio in [0.67,1.5]: {inr(W3.median_ratio, .67, 1.5).sum()}/3")
