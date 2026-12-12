"""Output-error re-analysis of all ventilation-inference results (post-review; protocol reports/07f_estimator_protocol.md, part A).
Model: x_{t+1} = exp(-lam_t dt) x_t + a N_t / lam_t (1 - exp(-lam_t dt)),  lam_t = lam0 + sum_j beta_j z_j(t).
Each contiguous daily segment is simulated from its first observed value (mean of the first 3 slots); the parameters
(a, lam0, beta) are fitted by nonlinear least squares on all observations. 'Without N' fixes a = 0.
E1 (centred differences + OLS) is refitted on the same slots for comparison. Day-level bootstrap (100 resamples).
Datasets: Aalborg (damper, window), SDU (damper), ROBOD (measured airflow, true volume), Aalto (measured airflow),
closed-loop simulation (damper policies). Runs in parallel (multiprocessing)."""
import os, sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
B = int(os.environ.get("BOOT", 100))


def segments_matrix(x, N, Z, seg):
    """Pad segments into (S, L) arrays for vectorised simulation."""
    ids = np.unique(seg); L = max((seg == s).sum() for s in ids)
    S = len(ids); X = np.full((S, L), np.nan); NN = np.zeros((S, L)); ZZ = np.zeros((Z.shape[1], S, L)); M = np.zeros((S, L), bool)
    for i, s in enumerate(ids):
        m = np.flatnonzero(seg == s); n = len(m)
        X[i, :n] = x[m]; NN[i, :n] = N[m]; ZZ[:, i, :n] = Z[m].T; M[i, :n] = True
    return X, NN, ZZ, M


def sim(p, X, NN, ZZ, M, dt, useN):
    a = p[0] if useN else 0.0; lam0 = p[1 if useN else 0]; beta = np.asarray(p[2 if useN else 1:])
    S, L = X.shape; out = np.full((S, L), np.nan)
    x0 = np.nanmean(X[:, :3], axis=1); xc = np.nan_to_num(x0)
    for t in range(L):
        out[:, t] = xc
        lam = np.maximum(lam0 + np.tensordot(beta, ZZ[:, :, t], axes=1), 1e-4); e = np.exp(-lam * dt)
        xc = e * xc + a * NN[:, t] / lam * (1 - e)
    return out


def fit_oe(X, NN, ZZ, M, dt, useN, p0):
    obs = M & np.isfinite(X)
    r = lambda p: (sim(p, X, NN, ZZ, M, dt, useN) - X)[obs]
    lb = ([0.0] if useN else []) + [-5.0] + [-50.0] * ZZ.shape[0]; ub = ([np.inf] if useN else []) + [50.0] + [50.0] * ZZ.shape[0]
    p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    return least_squares(r, p0, bounds=(lb, ub), max_nfev=200).x


def fit_e1(x, N, Z, seg, dt, useN):
    rows = []
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        if len(m) < 3: continue
        i = m[1:-1]; rows.append(np.c_[(x[i + 1] - x[i - 1]) / (2 * dt), N[i], -x[i][:, None] * np.c_[np.ones(len(i)), Z[i]]])
    A = np.vstack(rows); cols = A[:, 1:] if useN else A[:, 2:]
    return np.linalg.lstsq(cols, A[:, 0], rcond=None)[0]


# --------------------------------------------------------------------------- dataset builders: x, N, Z, seg(day), dt(h), meta
def contiguous_seg(index, day, step_min):
    t = pd.Series(index); brk = (t.diff().dt.total_seconds() != step_min * 60).values | (pd.Series(day).astype(str) != pd.Series(day).astype(str).shift()).values
    return np.cumsum(brk)


def build(name):
    if name.startswith("AAL"):
        from aal import load_aal
        ns = {"__file__": "21_aal_identifiability.py"}; exec(compile(open("21_aal_identifiability.py", encoding="utf-8").read().split("\nrows = []")[0], "a", "exec"), ns)
        X = ns["design"](load_aal()[name])
        Z = np.c_[X.D.values / 100.0, (X.W.values > 0).astype(float)]
        return X.ex.values, X.N.values.astype(float), Z, contiguous_seg(X.index, X.day.values, 5), 5 / 60, dict(zlabels=["D", "W"], day=np.array([str(d) for d in X.day.values]))
    if name.startswith("SDU"):
        ns = {"__file__": "23_sdu_magnitude.py"}; exec(compile(open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0], "s", "exec"), ns)
        X = ns["room_frame"](int(name[-1])).sort_values(["DayId", "minute"])
        idx = pd.to_datetime("2020-01-01") + pd.to_timedelta(X.DayId.astype(int) * 1440 + X.minute, unit="min")
        return X.x.values, X.N.values.astype(float), np.c_[X.D.values / 100.0], contiguous_seg(idx, X.DayId.values, 5), 5 / 60, dict(zlabels=["D"], V=ns["VOL"][int(name[-1])], g=ns["G_REF"], day=X.DayId.values.astype(int).astype(str))
    if name.startswith("ROBOD") or name == "Aalto":
        ns = {"__file__": "37_airflow_validation.py"}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "r", "exec"), ns)
        raw = ns["robod"](int(name[-1])) if name.startswith("ROBOD") else ns["aalto"]()
        d = ns["prepare"](raw, name, "p02"); V = ns["VOL"][name]
        step = 5 if name.startswith("ROBOD") else 1
        return d.x.values, d.N.values.astype(float), np.c_[d.Q.values / V], contiguous_seg(d.index, d.day.values, step), step / 60, dict(zlabels=["Q/V"], V=V, g=ns["G"][name], day=np.array([str(z) for z in d.day.values]), frame=d)
    raise ValueError(name)


def task(args):
    name, rep = args
    x, N, Z, seg, dt, meta = build(name)
    rng = np.random.default_rng(rep)
    segs = np.unique(seg)
    if rep > 0:
        pick = rng.choice(segs, len(segs)); parts = [np.flatnonzero(seg == s) for s in pick]
        idx = np.concatenate(parts); newseg = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
        x, N, Z, seg = x[idx], N[idx], Z[idx], newseg
    Xm, NN, ZZ, M = segments_matrix(x, N, Z, seg)
    e1N, e10 = fit_e1(x, N, Z, seg, dt, True), fit_e1(x, N, Z, seg, dt, False)
    p0N = np.r_[max(e1N[0], 1.0), e1N[1:]]; p00 = e10
    oeN = fit_oe(Xm, NN, ZZ, M, dt, True, p0N); oe0 = fit_oe(Xm, NN, ZZ, M, dt, False, p00)
    zl = meta["zlabels"]
    out = dict(name=name, rep=rep, n=int(np.isfinite(x).sum()), segments=len(np.unique(seg)))
    for tag, pN, p0_ in [("E1", e1N, e10), ("OE", oeN, oe0)]:
        out[f"{tag}_a"] = pN[0]; out[f"{tag}_lam0"] = pN[1]; out[f"{tag}_lam0_noN"] = p0_[0]
        for j, z in enumerate(zl):
            out[f"{tag}_{z}"] = pN[2 + j]; out[f"{tag}_{z}_noN"] = p0_[1 + j]
        if "V" in meta: out[f"{tag}_g_mLs"] = pN[0] * meta["V"] / 3.6e6 * 1000; out[f"{tag}_c_a"] = pN[0] / (3.6e6 * meta["g"] / meta["V"])
    return out


if __name__ == "__main__":
    names = ["AAL_" + r for r in "ABCDEF"] + ["SDU 1", "SDU 2", "SDU 3", "ROBOD 3", "ROBOD 4", "ROBOD 5", "Aalto"]
    jobs = [(n, r) for n in names for r in range(B + 1)]
    res = []
    with Pool(int(os.environ.get("NPROC", 11))) as pool:
        for i, o in enumerate(pool.imap_unordered(task, jobs)):
            res.append(o)
            if o["rep"] == 0: print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
            if i % 50 == 0: pd.DataFrame(res).to_csv("../results/output_error.csv", index=False)
    pd.DataFrame(res).to_csv("../results/output_error.csv", index=False); print("ALL DONE", flush=True)
