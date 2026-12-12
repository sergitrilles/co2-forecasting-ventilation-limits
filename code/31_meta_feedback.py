"""Random-effects meta-analysis of the occupancy-omission effect on the damper coefficient across the nine
demand-controlled rooms (6 Aalborg offices, 3 SDU rooms). Effect per room: log(lambdaD_without_N / lambdaD_with_N).
Per-room uncertainty from a day-level bootstrap computed with per-day sufficient statistics (X'X, X'y), 2,000 resamples.
Rooms where lambdaD_without_N <= 0 in a resample are handled by also reporting the difference lambdaD_noN - lambdaD.
Pooling: DerSimonian-Laird; also a sign test. Post hoc pooling of pre-specified per-room estimates."""
import numpy as np, pandas as pd
from scipy.stats import binomtest, norm
from aal import load_aal
import importlib.util
rng = np.random.default_rng(0); B = 2000


def suff(X, y, day):
    out = {}
    for d in np.unique(day):
        m = day == d; out[d] = (X[m].T @ X[m], X[m].T @ y[m])
    return out


def solve(S, days):
    A = sum(S[d][0] for d in days); b = sum(S[d][1] for d in days)
    return np.linalg.solve(A, b)


def room_effect(name, x, y, N, D, W, day):
    Z = [-x, -x * D] + ([-x * W] if W is not None else [])
    X1 = np.column_stack([N] + Z); X0 = np.column_stack(Z)
    S1, S0 = suff(X1, y, day), suff(X0, y, day); days = np.unique(day)
    b1, b0 = solve(S1, days), solve(S0, days)
    lD1, lD0 = b1[2], b0[1]
    bs = []
    for _ in range(B):
        k = rng.choice(days, len(days)); bs.append((solve(S1, k)[2], solve(S0, k)[1]))
    bs = np.array(bs)
    lr = np.log(np.clip(bs[:, 1], 1e-6, None) / np.clip(bs[:, 0], 1e-6, None))
    return dict(room=name, n=len(y), days=len(days), lamD=lD1, lamD_noN=lD0, diff=lD0 - lD1,
                diff_lo=np.percentile(bs[:, 1] - bs[:, 0], 2.5), diff_hi=np.percentile(bs[:, 1] - bs[:, 0], 97.5),
                logratio=np.log(lD0 / lD1) if lD0 > 0 and lD1 > 0 else np.nan, se_logratio=np.std(lr), share_noN_nonpos=(bs[:, 1] <= 0).mean())


rows = []
# Aalborg: same design as 21_aal_identifiability.py
spec = importlib.util.spec_from_file_location("aid", "21_aal_identifiability.py")
src = open("21_aal_identifiability.py", encoding="utf-8").read().split("\nrows = []")[0]
ns = {"__file__": __file__}; exec(compile(src, "aid", "exec"), ns)
for r, raw in load_aal().items():
    X = ns["design"](raw)
    rows.append(room_effect(r.replace("AAL_", "office "), X.ex.values, X.y.values, X.N.values, X.D.values / 100.0, (X.W.values > 0).astype(float), np.array([str(d) for d in X.day])))
# SDU: same design as 23_sdu_magnitude.py
src = open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0]
ns2 = {"__file__": __file__}; exec(compile(src, "sdu", "exec"), ns2)
for room in (1, 2, 3):
    X = ns2["room_frame"](room)
    rows.append(room_effect(f"SDU {room}", X.x.values, X.y.values, X.N.values, X.D.values / 100.0, None, X.DayId.values.astype(str)))
R = pd.DataFrame(rows)
# DerSimonian-Laird on log ratios
k = R.dropna(subset=["logratio"]); y = k.logratio.values; v = k.se_logratio.values ** 2; w = 1 / v
yf = (w * y).sum() / w.sum(); Qc = (w * (y - yf) ** 2).sum(); dfree = len(y) - 1
tau2 = max(0.0, (Qc - dfree) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (v + tau2)
yr = (ws * y).sum() / ws.sum(); se = np.sqrt(1 / ws.sum()); I2 = max(0.0, (Qc - dfree) / Qc) if Qc > 0 else 0.0
R["weight_re"] = np.nan; R.loc[k.index, "weight_re"] = ws / ws.sum()
R.to_csv("../results/meta_feedback.csv", index=False)
print(R.round(3).to_string(index=False))
print(f"\nRandom-effects pooled ratio lambdaD(without N)/lambdaD(with N) = {np.exp(yr):.2f} [95% {np.exp(yr - 1.96 * se):.2f}, {np.exp(yr + 1.96 * se):.2f}], "
      f"z = {yr / se:.2f}, p = {2 * norm.sf(abs(yr / se)):.1e}; tau^2 = {tau2:.3f}; I^2 = {100 * I2:.0f}%; k = {len(y)}")
print(f"Sign test (difference < 0): {(R['diff'] < 0).sum()}/{len(R)}, one-sided p = {binomtest(int((R['diff'] < 0).sum()), len(R), 0.5, alternative='greater').pvalue:.4f}")
open("../results/meta_feedback.txt", "w").write(f"pooled_ratio={np.exp(yr):.3f};lo={np.exp(yr-1.96*se):.3f};hi={np.exp(yr+1.96*se):.3f};z={yr/se:.2f};tau2={tau2:.3f};I2={100*I2:.0f};k={len(y)}\n")
