"""Estimator comparison (post-review experiment, protocol in reports/07f_estimator_protocol.md).
Model with measured airflow: dx/dt = a N - (lam0 + k Q/V) x, truth k = 1.
Estimators:
  E1  centred differences + OLS (the estimator used so far)
  E2  integrated mass balance over windows of W minutes + OLS
  E3  exact one-step discretisation, nonlinear least squares on x_{t+1} given x_t
  E4  output error: simulate each contiguous segment from a fitted initial state, NLS on the observations
  E5  E4 plus a first-order sensor response with time constant tau (fitted)
Simulation: known parameters, sensor noise 0 or 10 ppm, sensor lag 0 or 5 min, sampling 1 min; Aalto-like room.
Real data: Aalto, per file and pooled."""
import numpy as np, pandas as pd, warnings
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)


# --------------------------------------------------------------------------- estimators
def e1(y, N, Q, V, dt, seg):
    out = []
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        if len(m) < 3: continue
        i = m[1:-1]; out.append(np.c_[(y[i + 1] - y[i - 1]) / (2 * dt), N[i], -(Q[i] / V) * y[i], -y[i]])
    A = np.vstack(out); b, *_ = np.linalg.lstsq(A[:, 1:], A[:, 0], rcond=None)
    return dict(a=b[0], k=b[1], lam0=b[2])


def e2(y, N, Q, V, dt, seg, W=10):
    out = []
    for s in np.unique(seg):
        m = np.flatnonzero(seg == s)
        for st in range(0, len(m) - W, W):
            j = m[st:st + W + 1]
            out.append([y[j[-1]] - y[j[0]], N[j[:-1]].sum() * dt, -(Q[j[:-1]] / V * y[j[:-1]]).sum() * dt, -y[j[:-1]].sum() * dt])
    A = np.array(out); b, *_ = np.linalg.lstsq(A[:, 1:], A[:, 0], rcond=None)
    return dict(a=b[0], k=b[1], lam0=b[2])


def step(x, N, Q, V, dt, a, k, lam0):
    lam = np.maximum(lam0 + k * Q / V, 1e-6); e = np.exp(-lam * dt)
    return e * x + a * N / lam * (1 - e)


def e3(y, N, Q, V, dt, seg, x0=None):
    idx = np.flatnonzero(seg[1:] == seg[:-1])
    p0 = x0 or [e1(y, N, Q, V, dt, seg)[z] for z in ("a", "k", "lam0")]
    r = lambda p: y[idx + 1] - step(y[idx], N[idx], Q[idx], V, dt, *p)
    f = least_squares(r, p0, bounds=([0, 0, -5], [np.inf, 20, 20]))
    return dict(a=f.x[0], k=f.x[1], lam0=f.x[2])


def simulate(x0, N, Q, V, dt, a, k, lam0, tau=0.0):
    x = np.empty(len(N)); s = np.empty(len(N)); xc, sc = x0, x0
    for t in range(len(N)):
        x[t] = xc; s[t] = sc
        xn = step(xc, N[t], Q[t], V, dt, a, k, lam0)
        if tau > 0: sc = sc + (1 - np.exp(-dt / tau)) * (xc - sc)
        else: sc = xn
        xc = xn
    return s if tau > 0 else x


def e45(y, N, Q, V, dt, seg, fit_tau=False):
    segs = [np.flatnonzero(seg == s) for s in np.unique(seg)]
    segs = [m for m in segs if len(m) >= 10]
    base = e3(y, N, Q, V, dt, seg)
    p0 = [base["a"], base["k"], base["lam0"]] + ([5 / 60] if fit_tau else []) + [y[m[0]] for m in segs]
    np_ = 4 if fit_tau else 3
    def r(p):
        a, k, lam0 = p[:3]; tau = p[3] if fit_tau else 0.0
        res = []
        for i, m in enumerate(segs):
            res.append(y[m] - simulate(p[np_ + i], N[m], Q[m], V, dt, a, k, lam0, tau))
        return np.concatenate(res)
    lb = [0, 0, -5] + ([0.0] if fit_tau else []) + [-200] * len(segs)
    ub = [np.inf, 20, 20] + ([2.0] if fit_tau else []) + [5000] * len(segs)
    p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    f = least_squares(r, p0, bounds=(lb, ub), max_nfev=400)
    d = dict(a=f.x[0], k=f.x[1], lam0=f.x[2])
    if fit_tau: d["tau_min"] = f.x[3] * 60
    return d


EST = {"E1 diff+OLS": e1, "E2 integrated": e2, "E3 exact one-step": e3,
       "E4 output error": lambda *a: e45(*a), "E5 output error + sensor lag": lambda *a: e45(*a, fit_tau=True)}


# --------------------------------------------------------------------------- simulation (Aalto-like)
def scenario(rng, hours=72, dt=1 / 60, V=21.9, g=0.0045):
    n = int(hours / dt); N = np.zeros(n); Q = np.zeros(n)
    t = 0
    while t < n:
        dur = int(rng.uniform(20, 120)); N[t:t + dur] = rng.integers(0, 5); t += dur
    Q[:] = (3 + 6 * N) * 3.6                                     # m3/h, occupancy-based control
    Q *= rng.uniform(.9, 1.1, n).cumsum() / np.arange(1, n + 1)   # mild drift
    a = 3.6e6 * g / V
    return N, Q, V, dt, a


rows = []
for rep in range(8):
    N, Q, V, dt, a_true = scenario(np.random.default_rng(rep))
    seg = (np.arange(len(N)) // (12 * 60)).astype(int)            # 12-h segments
    for noise in (0.0, 10.0):
        for tau in (0.0, 5 / 60):
            x = simulate(200.0, N, Q, V, dt, a_true, 1.0, 0.3, tau)
            y = x + np.random.default_rng(100 + rep).normal(0, noise, len(x))
            for name, f in EST.items():
                try:
                    d = f(y, N, Q, V, dt, seg)
                except Exception as e:
                    d = dict(a=np.nan, k=np.nan, lam0=np.nan)
                rows.append(dict(rep=rep, noise=noise, tau_min=tau * 60, est=name, c_a=d["a"] / a_true, k=d["k"], lam0=d["lam0"], tau_hat=d.get("tau_min", np.nan)))
    print("rep", rep, "done", flush=True)
S = pd.DataFrame(rows); S.to_csv("../results/estimators_sim.csv", index=False)
print(S.groupby(["noise", "tau_min", "est"])[["c_a", "k", "lam0", "tau_hat"]].median().round(3).to_string())

# --------------------------------------------------------------------------- Aalto real data
ns = {"__file__": __file__}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "m", "exec"), ns)
raw = ns["aalto"](); V = ns["VOL"]["Aalto"]; g = ns["G"]["Aalto"]; a_phys = 3.6e6 * g / V
rows = []
for fname in ["training_data_1.csv", "training_data_2.csv", "ventilation_test.csv", "ALL"]:
    d = raw if fname == "ALL" else raw[raw.file == fname]
    for base in ["p02", "supply"]:
        if base == "supply" and d.Cout.isna().all(): continue
        d2 = d.copy()
        d2["Ce"] = d2.groupby("day").C.transform(lambda v: v.quantile(.02)) if base == "p02" else d2.Cout
        d2 = d2.dropna(subset=["C", "Ce", "Q", "N"])
        y = (d2.C - d2.Ce).values; N = d2.N.values.astype(float); Q = d2.Q.values
        t = d2.index.to_series(); gap = (t.diff().dt.total_seconds() != 60).values
        seg = np.cumsum(gap)
        for name, f in EST.items():
            try:
                dd = f(y, N, Q, V, 1 / 60, seg)
            except Exception as e:
                dd = dict(a=np.nan, k=np.nan, lam0=np.nan)
            lam_meas = (Q / V).mean()
            rows.append(dict(file=fname, baseline=base, n=len(y), segments=len(np.unique(seg)), est=name, c_a=dd["a"] / a_phys, k=dd["k"], lam0=dd["lam0"],
                             removal_ratio=(dd["k"] * lam_meas + dd["lam0"]) / lam_meas, tau_min=dd.get("tau_min", np.nan),
                             implied_airflow_ratio=((dd["k"] * lam_meas + dd["lam0"]) / lam_meas) / (dd["a"] / a_phys) if dd["a"] else np.nan))
        print(fname, base, "done", flush=True)
A = pd.DataFrame(rows); A.to_csv("../results/estimators_aalto.csv", index=False)
print(A.round(3).to_string(index=False))
