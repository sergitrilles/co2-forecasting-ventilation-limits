"""Aalto room: the five estimators with all parameters (a, k, lam0), total removal against measured airflow, trajectory
RMSE and bootstrap parameter correlations (second internal review, points 4.4-4.5). Day-block bootstrap, BOOT resamples.
E1 centred differences + OLS (unconstrained); E2 integrated balance, 10-min windows + OLS (unconstrained);
E3 exact one-step NLS (a >= 0, k in [0, 20], lam0 in [-5, 20]); E4 output error (oe7; a >= 0, lam0 in [-5, 50],
k in [-50, 50]; free initial state per segment); E5 = E4 with a first-order sensor response (tau in [0.1, 120] min,
sensor state initialised at the room state).
Outputs: results/aalto_estimators_v7.csv (bootstrap), results/aalto_estimators_v7_summary.csv, results/aalto_files.csv"""
import os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.optimize import least_squares
from importlib.util import spec_from_file_location, module_from_spec
import oe7
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {}; exec(compile(open(os.path.join(HERE, "43_estimators.py"), encoding="utf-8").read().split("# --------------------------------------------------------------------------- simulation")[0], "e", "exec"), ns)
spec = spec_from_file_location("oe45", os.path.join(HERE, "45_output_error.py")); O45 = module_from_spec(spec); spec.loader.exec_module(O45)
B = int(os.environ.get("BOOT", 500))
x, N, Z, seg, dt, meta = O45.build("Aalto"); V = meta["V"]; APHYS = 3.6e6 * meta["g"] / V; DAY = meta["day"]; Q = Z[:, 0] * V


def lagged(p, X, NN, ZZ, DC, tau):
    """Sensor output s (first-order response to the room state), initial room state profiled out, s0 = x0."""
    a, lam0, k = p; F, H = oe7.responses(a, lam0, np.array([k]), NN, ZZ, DC, dt)
    w = 1 - np.exp(-dt / tau); Fs = np.zeros_like(F); Hs = np.ones_like(H)
    for t in range(1, F.shape[1]):
        Fs[:, t] = Fs[:, t - 1] + w * (F[:, t - 1] - Fs[:, t - 1]); Hs[:, t] = Hs[:, t - 1] + w * (H[:, t - 1] - Hs[:, t - 1])
    obs = np.isfinite(X); x0 = np.where(obs, Hs * (np.nan_to_num(X) - Fs), 0).sum(1) / np.maximum(np.where(obs, Hs * Hs, 0).sum(1), 1e-12)
    return Fs + Hs * x0[:, None]


def all_fits(x, N, Q, seg):
    Zm = (Q / V)[:, None]; X, NN, ZZ, DC = oe7.pad(x, N, Zm, seg); obs = np.isfinite(X); out = {}
    rm = lambda a, k, l0: float(np.sqrt(np.mean((oe7.trajectory([a, l0, k], X, NN, ZZ, DC, dt)[0] - X)[obs] ** 2)))
    for nm, f in [("E1", ns["e1"]), ("E2", ns["e2"]), ("E3", ns["e3"])]:
        d = f(x, N, Q, V, dt, seg); out[nm] = dict(a=d["a"], k=d["k"], lam0=d["lam0"], rmse=rm(d["a"], d["k"], d["lam0"]), tau=np.nan)
    e1 = out["E1"]; p, info = oe7.fit(X, NN, ZZ, DC, dt, True, [max(e1["a"], 1.0), e1["lam0"], e1["k"]], full=True)
    out["E4"] = dict(a=p[0], k=p[2], lam0=p[1], rmse=info["rmse"], tau=np.nan, status=info["status"], at_bound=info["at_bound"])
    r = lambda q: (lagged(q[:3], X, NN, ZZ, DC, q[3]) - X)[obs]
    f = least_squares(r, np.r_[p, 2 / 60], bounds=([0, -5, -50, 0.1 / 60], [np.inf, 50, 50, 2.0]), max_nfev=300)
    out["E5"] = dict(a=f.x[0], k=f.x[2], lam0=f.x[1], rmse=float(np.sqrt(np.mean(f.fun ** 2))), tau=f.x[3] * 60, status=int(f.status),
                     at_bound=bool(abs(f.x[3] - 0.1 / 60) < 1e-7 or abs(f.x[3] - 2.0) < 1e-7 or f.x[0] < 1e-7))
    lm = (Q / V).mean()
    for d in out.values(): d["c_a"] = d["a"] / APHYS; d["removal_ratio"] = (d["k"] * lm + d["lam0"]) / lm
    return out


def task(rep):
    days = np.unique(DAY)
    if rep == 0: idx, sg = np.arange(len(x)), seg
    else:
        rng = np.random.default_rng([rep, len(days)]); rows = {d: np.flatnonzero(DAY == d) for d in days}; pick = rng.choice(days, len(days))
        idx = np.concatenate([rows[d] for d in pick]); sg = np.concatenate([i * 100000 + seg[rows[d]] for i, d in enumerate(pick)])
    o = all_fits(x[idx], N[idx], Q[idx], sg)
    return [dict(rep=rep, est=k, **v) for k, v in o.items()]


if __name__ == "__main__":
    d = meta["frame"]; rows = []
    for f, g in d.groupby("file"):
        rows.append(dict(file=f, hours=len(g) / 60, days=g.day.nunique(), N_mean=g.N.mean(), N_max=g.N.max(), Q_mean_Ls=g.Q.mean() / 3.6, Q_sd_Ls=g.Q.std() / 3.6,
                         corr_N_Q=np.corrcoef(g.N, g.Q)[0, 1], x_mean=g.x.mean(), x_p95=g.x.quantile(.95), supply_co2=bool(g.Cout.notna().any()),
                         first=str(g.index.min())[:10], last=str(g.index.max())[:10]))
    Fi = pd.DataFrame(rows); Fi.to_csv("../results/aalto_files.csv", index=False); print(Fi.round(2).to_string())
    with Pool(int(os.environ.get("NPROC", 6))) as pool:
        R = pd.DataFrame([r for rr in pool.map(task, range(B + 1), chunksize=2) for r in rr])
    R.to_csv("../results/aalto_estimators_v7.csv", index=False)
    P = R[R.rep == 0].set_index("est"); Bt = R[R.rep > 0]; S = []
    for e in ["E1", "E2", "E3", "E4", "E5"]:
        b = Bt[Bt.est == e]; row = dict(est=e)
        for c in ["c_a", "k", "lam0", "removal_ratio", "rmse", "tau"]:
            row[c] = P.loc[e, c]; row[c + "_lo"], row[c + "_hi"] = np.nanpercentile(b[c], [2.5, 97.5])
        cc = b[["c_a", "k", "lam0"]].corr(); row.update(r_a_k=cc.loc["c_a", "k"], r_a_lam0=cc.loc["c_a", "lam0"], r_k_lam0=cc.loc["k", "lam0"])
        row["boot_at_bound"] = float(b.at_bound.fillna(False).astype(bool).mean()) if "at_bound" in b else 0.0
        row["boot_not_converged"] = float((b.status.fillna(1) <= 0).mean()) if "status" in b else 0.0
        S.append(row)
    S = pd.DataFrame(S); S.to_csv("../results/aalto_estimators_v7_summary.csv", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 40); print(S.round(3).to_string())
