"""Extended closed-loop simulation (protocol reports/07f_estimator_protocol.md, part C; v7 revision).
Same room and occupancy generator as 27_sim_closed_loop.py.
  * duty cycles matched: the independent schedule is drawn with the duty cycle realised by the closed-loop (open_c) or
    by the occupancy-scheduled policy (open_o) in the same replicate;
  * sensor noise 0 / 5 / 20 ppm and sampling interval 1 / 5 / 15 min;
  * two estimators: E1 (centred differences + OLS) and OE (output error, exact discretisation, daily segments, free
    initial state);
  * Frisch-Waugh terms of the omission difference on the E1 design: partial correlation rho between N and x*D given x,
    the residual standard deviations, and the predicted difference -a_hat * rho * sd(N_perp) / sd(xD_perp).
v7 correction: the generator advances x[t-1] -> x[t] with (N[t], D[t]); the logger therefore stores, for the step from
sample i to i+1, the mean of the inputs over minutes i*step+1 ... (i+1)*step. The v6 script stored minutes
i*step ... (i+1)*step-1, a one-minute misalignment that biased OE by 1-8 % in the noise-free case. `ALIGN=0` reproduces v6.
Unit test (printed): with aligned inputs, 1-min sampling and no noise, the OE residual at the true parameters is zero.
Truth: lam0 = 0.5 h-1, lamD = 3.0 h-1, a = 81 ppm/h per person. 20 replicates per cell."""
import os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
import oe7
warnings.filterwarnings("ignore")

V, g, CE = 200.0, 0.0045, 420.0
A_TRUE = g * 3.6e6 / V; LAM0, LAMD = 0.5, 3.0
DAYS = 40
ALIGN = int(os.environ.get("ALIGN", 1))


def occupancy(rng):
    N = np.zeros(DAYS * 1440)
    for d in range(DAYS):
        if d % 7 >= 5: continue
        for start, end in [(8.5, 10.5), (11, 13), (14.5, 16.5)]:
            s, e = int((d * 24 + start + rng.normal(0, .15)) * 60), int((d * 24 + end + rng.normal(0, .15)) * 60)
            N[s:e] = max(0, int(rng.normal(18, 5)))
            k = rng.integers(s, e, 3); N[k[0]:k[0] + 20] = max(0, N[s] - rng.integers(3, 10))
    return N


def truth(policy, N, rng, duty=None):
    n = len(N); x = np.zeros(n); D = np.zeros(n); on = False
    if policy == "open": sched = (rng.random(n // 30 + 1) < duty).repeat(30)[:n]
    for t in range(1, n):
        c = CE + x[t - 1]
        if policy == "closed": on = (c > 800) if not on else (c > 650)
        elif policy == "open": on = bool(sched[t])
        elif policy == "occupancy": on = N[t] > 0
        D[t] = 1.0 if on else 0.0
        lam = LAM0 + LAMD * D[t]; e = np.exp(-lam / 60)
        x[t] = e * x[t - 1] + A_TRUE * N[t] / lam * (1 - e)
    return x, D


def observe(x, N, D, step, noise, rng):
    """Sensor reads the state every `step` minutes; N and D are means over the interval that follows the reading."""
    m = len(x) // step
    y = x[:m * step:step] + rng.normal(0, noise, m)
    o = 1 if ALIGN else 0
    Np = np.r_[N, np.repeat(N[-1], step)]; Dp = np.r_[D, np.repeat(D[-1], step)]
    Nb = Np[o:o + m * step].reshape(m, step).mean(1); Db = Dp[o:o + m * step].reshape(m, step).mean(1)
    seg = np.arange(m) * step // 1440
    return y, Nb, Db, seg


def fwl(y, N, D, seg):
    """Frisch-Waugh terms on the E1 rows (interior points of each segment), no intercept, as in the regression."""
    i = np.flatnonzero((np.r_[seg[1:], -1] == seg) & (np.r_[-1, seg[:-1]] == seg))
    x = y[i]; n = N[i]; xd = x * D[i]
    rn = n - x * (x @ n) / (x @ x); rd = xd - x * (x @ xd) / (x @ x)
    sn, sd = np.sqrt(np.mean(rn ** 2)), np.sqrt(np.mean(rd ** 2))
    rho = float(np.mean(rn * rd) / (sn * sd)) if sn > 0 and sd > 0 else np.nan
    return rho, sn, sd


def cell(args):
    policy, rep, noise, step = args
    rng = np.random.default_rng(rep); N = occupancy(rng)
    if policy.startswith("open"):
        ref = "closed" if policy == "open_c" else "occupancy"
        _, Dref = truth(ref, N, np.random.default_rng(rep))
        x, D = truth("open", N, np.random.default_rng(1000 + rep), duty=Dref.mean())
    else:
        x, D = truth(policy, N, rng)
    y, Nb, Db, seg = observe(x, N, D, step, noise, np.random.default_rng(2000 + rep))
    dt = step / 60; Z = Db[:, None]
    e1N, e10 = oe7.fit_e1(y, Nb, Z, seg, dt, True), oe7.fit_e1(y, Nb, Z, seg, dt, False)
    Xm, NN, ZZ, DC = oe7.pad(y, Nb, Z, seg)
    ptrue = np.array([A_TRUE, LAM0, LAMD])
    res_true = float(np.sqrt(np.nanmean((oe7.trajectory(ptrue, Xm, NN, ZZ, DC, dt)[0] - Xm) ** 2)))
    oeN, info = oe7.fit(Xm, NN, ZZ, DC, dt, True, np.r_[max(e1N[0], 1.0), e1N[1:]], full=True)
    oe0 = oe7.fit(Xm, NN, ZZ, DC, dt, False, e10)
    rho, sn, sd = fwl(y, Nb, Db, seg)
    return dict(policy=policy, rep=rep, noise=noise, step=step, duty=D.mean(), pcorr=rho, sdN=sn, sdxD=sd,
                fwl_pred=-e1N[0] * rho * sn / sd, rmse_at_truth=res_true, oe_rmse=info["rmse"], oe_status=info["status"], oe_at_bound=info["at_bound"],
                E1_a=e1N[0] / A_TRUE, E1_lam0=e1N[1], E1_lamD=e1N[2], E1_lam0_noN=e10[0], E1_lamD_noN=e10[1],
                OE_a=oeN[0] / A_TRUE, OE_lam0=oeN[1], OE_lamD=oeN[2], OE_lam0_noN=oe0[0], OE_lamD_noN=oe0[1])


if __name__ == "__main__":
    REPS = int(os.environ.get("REPS", 20))
    jobs = [(p, r, nz, st) for p in ["closed", "occupancy", "open_c", "open_o"] for nz in (0.0, 5.0, 20.0) for st in (1, 5, 15) for r in range(REPS)]
    with Pool(int(os.environ.get("NPROC", 11))) as pool:
        R = pd.DataFrame(pool.map(cell, jobs, chunksize=1))
    out = "../results/sim_sweep.csv" if ALIGN else "../results/sim_sweep_v6align.csv"
    R.to_csv(out, index=False)
    S = R.groupby(["policy", "noise", "step"]).median(numeric_only=True).drop(columns="rep")
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print(f"ALIGN={ALIGN} truth: c_a=1, lam0={LAM0}, lamD={LAMD}")
    print(S.round(3).to_string())
    d = R.E1_lamD_noN - R.E1_lamD
    print("max |FWL predicted - observed omission difference|:", float((R.fwl_pred - d).abs().max()))
    print("corr(pcorr, diff):", round(float(np.corrcoef(R.pcorr, d)[0, 1]), 3), " corr(pcorr*sdN/sdxD, diff):", round(float(np.corrcoef(R.pcorr * R.sdN / R.sdxD, d)[0, 1]), 3))
    print("ALL DONE", flush=True)
