"""Synthetic ground truth for the occupancy-omission bias. Single well-mixed zone, known parameters.
Only the damper policy changes between conditions:
  closed loop  : damper opens when CO2 exceeds a set-point (demand-controlled ventilation, with hysteresis)
  open loop    : damper follows a random schedule with the same duty cycle, independent of CO2
  occupancy-scheduled : damper open whenever people are present (common in practice; also correlated with N)
For each condition the regression dx/dt = a N - x (lam0 + lamD D) is fitted with and without N.
Prediction (Proposition 7): omitting N biases lamD downwards and lam0 downwards whenever N is positively associated with
x*D given x; this holds under closed loop and occupancy scheduling, and vanishes under the independent schedule."""
import numpy as np, pandas as pd

V, g, CE = 200.0, 0.0045, 420.0                 # m3, L/s per person, ppm
a_true = g * 3.6e6 / V                           # ppm/h per person
lam0_true, lamD_true = 0.5, 3.0                  # h-1
dt = 1 / 60                                       # 1 min


def occupancy(rng, days=40):
    N = np.zeros(days * 1440)
    for d in range(days):
        if d % 7 >= 5: continue
        for start, end in [(8.5, 10.5), (11, 13), (14.5, 16.5)]:
            s, e = int((d * 24 + start + rng.normal(0, .15)) * 60), int((d * 24 + end + rng.normal(0, .15)) * 60)
            N[s:e] = max(0, int(rng.normal(18, 5)))
            k = rng.integers(s, e, 3); N[k[0]:k[0] + 20] = max(0, N[s] - rng.integers(3, 10))   # some leave for a while
    return N


def simulate(policy, rng, noise=5.0):
    N = occupancy(rng); n = len(N); x = np.zeros(n); D = np.zeros(n); on = False
    sched = (rng.random(n // 30 + 1) < 0.3).repeat(30)[:n]
    for t in range(1, n):
        c = CE + x[t - 1]
        if policy == "closed":
            on = (c > 800) if not on else (c > 650)
        elif policy == "open":
            on = bool(sched[t])
        elif policy == "occupancy":
            on = N[t] > 0
        D[t] = 1.0 if on else 0.0
        x[t] = x[t - 1] + dt * (a_true * N[t] - (lam0_true + lamD_true * D[t]) * x[t - 1])
    y5 = x[::5] + rng.normal(0, noise, n // 5 + (n % 5 > 0))           # 5-min sensor readings
    N5, D5 = N[::5], D[::5]
    return y5, N5, D5


def fit(y, N, D, use_N):
    dy = (y[2:] - y[:-2]) / (10 / 60); xm = y[1:-1]; Nm = N[1:-1]; Dm = D[1:-1]
    Z = np.column_stack(([Nm] if use_N else []) + [-xm, -xm * Dm])
    b, *_ = np.linalg.lstsq(Z, dy, rcond=None)
    out = dict(zip((["a"] if use_N else []) + ["lam0", "lamD"], b))
    # auxiliary regression of N on the ventilation regressors (Frisch-Waugh): omitted-variable bias = a * Pi
    Pi, *_ = np.linalg.lstsq(np.column_stack([-xm, -xm * Dm]), Nm, rcond=None)
    out["Pi_lam0"], out["Pi_lamD"] = Pi
    return out


rows = []
for policy in ["closed", "occupancy", "open"]:
    for rep in range(30):
        rng = np.random.default_rng(rep)
        y, N, D = simulate(policy, rng)
        f1, f0 = fit(y, N, D, True), fit(y, N, D, False)
        rows.append(dict(policy=policy, rep=rep, duty=D.mean(), a=f1["a"], lam0=f1["lam0"], lamD=f1["lamD"], lam0_noN=f0["lam0"], lamD_noN=f0["lamD"],
                         Pi_lamD=f0["Pi_lamD"], Pi_lam0=f0["Pi_lam0"], predicted_bias_lamD=f1["a"] * f0["Pi_lamD"], observed_bias_lamD=f0["lamD"] - f1["lamD"]))
R = pd.DataFrame(rows); R.to_csv("../results/sim_closed_loop.csv", index=False)
S = R.groupby("policy").agg(duty=("duty", "mean"), a=("a", "median"), lam0=("lam0", "median"), lamD=("lamD", "median"),
                            lam0_noN=("lam0_noN", "median"), lamD_noN=("lamD_noN", "median"),
                            lamD_noN_q05=("lamD_noN", lambda v: v.quantile(.05)), lamD_noN_q95=("lamD_noN", lambda v: v.quantile(.95)),
                            Pi_lamD=("Pi_lamD", "median"), frac_lamD_noN_below_true=("lamD_noN", lambda v: (v < lamD_true).mean()))
print(f"true: a={a_true:.2f} ppm/h per person, lam0={lam0_true}, lamD={lamD_true}")
print(S.round(3).to_string())
print("max |predicted - observed| bias (Frisch-Waugh identity check):", float((R.predicted_bias_lamD - R.observed_bias_lamD).abs().max()))
