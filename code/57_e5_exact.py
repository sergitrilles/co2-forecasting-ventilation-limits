"""POST HOC (v13, third internal review): E5 with the exact discretisation of the coupled room-sensor system.
53_aalto_estimators_v7.py updates the sensor state with the room state held constant over the step (zero-order hold):
    y_{n+1} = y_n + (1 - B)(x_n - y_n),                        B = exp(-dt/tau).
With inputs constant over the step the room state is x(t) = xinf + (x_n - xinf) exp(-lam t), xinf = a N / lam, and the
sensor equation tau dy/dt = x - y has the exact solution
    y_{n+1} = B y_n + (1 - B) xinf + c (x_n - xinf),           c = (A - B) / (1 - lam tau),  A = exp(-lam dt),
with c -> (dt/tau) exp(-dt/tau) when lam tau -> 1. As tau -> 0 this gives y_{n+1} = x_{n+1}; the zero-order hold gives x_n.
The script (i) checks the formula against a fine-step numerical integration, (ii) refits E5 on the Aalto room with both
updates, on the full sample and on the same day-block bootstrap resamples as script 53.
Outputs: results/e5_exact_v13.csv (bootstrap), results/e5_exact_v13_summary.csv"""
import os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.optimize import least_squares
from importlib.util import spec_from_file_location, module_from_spec
import oe7
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = spec_from_file_location("a53", os.path.join(HERE, "53_aalto_estimators_v7.py")); A53 = module_from_spec(spec); spec.loader.exec_module(A53)
x, N, Q, seg, dt, V, APHYS, DAY = A53.x, A53.N, A53.Q, A53.seg, A53.dt, A53.V, A53.APHYS, A53.DAY
B = int(os.environ.get("BOOT", 1000))


def coupled(p, NN, ZZ, tau, exact):
    """Forced and homogeneous responses of the sensor state (unit and zero initial room state; sensor starts at the room state)."""
    a, lam0, k = p; S, L = NN.shape
    F = np.zeros((S, L)); H = np.ones((S, L)); Fs = np.zeros((S, L)); Hs = np.ones((S, L)); Bq = np.exp(-dt / tau)
    for t in range(L - 1):
        lam = np.maximum(lam0 + k * ZZ[0, :, t], oe7.LAM_FLOOR); A = np.exp(-lam * dt); xinf = a * NN[:, t] / lam
        F[:, t + 1] = A * F[:, t] + xinf * (1 - A); H[:, t + 1] = A * H[:, t]
        if exact:
            d = 1 - lam * tau; c = np.where(np.abs(d) > 1e-6, (A - Bq) / np.where(np.abs(d) > 1e-6, d, 1.0), dt / tau * Bq)
            Fs[:, t + 1] = Bq * Fs[:, t] + (1 - Bq) * xinf + c * (F[:, t] - xinf); Hs[:, t + 1] = Bq * Hs[:, t] + c * H[:, t]
        else:
            Fs[:, t + 1] = Fs[:, t] + (1 - Bq) * (F[:, t] - Fs[:, t]); Hs[:, t + 1] = Hs[:, t] + (1 - Bq) * (H[:, t] - Hs[:, t])
    return Fs, Hs


def sensor(p, X, NN, ZZ, tau, exact):
    Fs, Hs = coupled(p, NN, ZZ, tau, exact); obs = np.isfinite(X)
    x0 = np.where(obs, Hs * (np.nan_to_num(X) - Fs), 0).sum(1) / np.maximum(np.where(obs, Hs * Hs, 0).sum(1), 1e-12)
    return Fs + Hs * x0[:, None]


def fits(xx, NNv, QQ, sg):
    Zm = (QQ / V)[:, None]; X, NN, ZZ, DC = oe7.pad(xx, NNv, Zm, sg); obs = np.isfinite(X); lm = (QQ / V).mean(); out = []
    e1 = A53.ns["e1"](xx, NNv, QQ, V, dt, sg)
    p4 = oe7.fit(X, NN, ZZ, DC, dt, True, [max(e1["a"], 1.0), e1["lam0"], e1["k"]])
    for nm, ex in [("E5 zero-order hold", False), ("E5 exact", True)]:
        r = lambda q: (sensor(q[:3], X, NN, ZZ, q[3], ex) - X)[obs]
        best = None
        for t0 in (2 / 60, 0.5 / 60, 8 / 60):                            # three starting values of tau (2, 0.5 and 8 minutes)
            f = least_squares(r, np.r_[p4, t0], bounds=([0, -5, -50, 0.1 / 60], [np.inf, 50, 50, 2.0]), max_nfev=300)
            if best is None or f.cost < best.cost - 1e-9: best = f
            if nm.endswith("hold"): break                                # the original fit used the single start of 2 minutes
        f = best
        out.append(dict(est=nm, c_a=f.x[0] / APHYS, k=f.x[2], lam0=f.x[1], tau=f.x[3] * 60, removal_ratio=(f.x[2] * lm + f.x[1]) / lm,
                        rmse=float(np.sqrt(np.mean(f.fun ** 2))), status=int(f.status), tau_at_bound=bool(abs(f.x[3] - 0.1 / 60) < 1e-7 or abs(f.x[3] - 2.0) < 1e-7)))
    return out


def task(rep):
    days = np.unique(DAY)
    if rep == 0: idx, sg = np.arange(len(x)), seg
    else:
        rng = np.random.default_rng([rep, len(days)]); rows = {d: np.flatnonzero(DAY == d) for d in days}; pick = rng.choice(days, len(days))
        idx = np.concatenate([rows[d] for d in pick]); sg = np.concatenate([i * 100000 + seg[rows[d]] for i, d in enumerate(pick)])
    return [dict(rep=rep, **o) for o in fits(x[idx], N[idx], Q[idx], sg)]


def unit_test():
    """Exact update against a fine-step (dt/2000) integration of the coupled system with piecewise-constant inputs."""
    rng = np.random.default_rng(0); L = 60; NN = rng.integers(0, 4, (1, L)).astype(float); ZZ = rng.uniform(0, 6, (1, 1, L)); worst = {}
    for tau in (0.2 / 60, 1.1 / 60, 5 / 60, 20 / 60):
        a, lam0, k = 500.0, 0.3, 0.8; xr = 300.0; y = 300.0; ref = [y]; m = 2000; hstep = dt / m
        for t in range(L - 1):
            lam = lam0 + k * ZZ[0, 0, t]; xinf = a * NN[0, t] / lam
            for _ in range(m):                                           # exact room step, trapezoidal sensor step
                xn = xinf + (xr - xinf) * np.exp(-lam * hstep); y = (y * (1 - hstep / (2 * tau)) + hstep / (2 * tau) * (xr + xn)) / (1 + hstep / (2 * tau)); xr = xn
            ref.append(y)
        ref = np.array(ref)
        for ex in (True, False):
            Fs, Hs = coupled((a, lam0, k), NN, ZZ, tau, ex); worst[(round(tau * 60, 1), "exact" if ex else "hold")] = float(np.abs(Fs[0] + 300.0 * Hs[0] - ref).max())
    return worst


if __name__ == "__main__":
    for kk, v in unit_test().items(): print("unit test, tau (min) and update:", kk, "max abs error (ppm):", round(v, 4))
    with Pool(int(os.environ.get("NPROC", 8))) as pool:
        R = pd.DataFrame([r for rr in pool.map(task, range(B + 1), chunksize=2) for r in rr])
    R.to_csv("../results/e5_exact_v13.csv", index=False); P = R[R.rep == 0].set_index("est"); S = []
    for e in P.index:
        b = R[(R.rep > 0) & (R.est == e)]; row = dict(est=e)
        for c in ["c_a", "k", "lam0", "tau", "removal_ratio", "rmse"]:
            row[c] = P.loc[e, c]; row[c + "_lo"], row[c + "_hi"] = np.percentile(b[c], [2.5, 97.5])
        row["boot_tau_at_bound"] = float(b.tau_at_bound.mean()); row["boot_not_converged"] = float((b.status <= 0).mean()); S.append(row)
    S = pd.DataFrame(S); S.to_csv("../results/e5_exact_v13_summary.csv", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 40); print(S.round(3).to_string())
