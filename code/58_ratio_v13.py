"""POST HOC (v13, third internal review): omission effect on the damper coefficient when the with-occupancy coefficient
is close to zero. Same E1 designs and joint-day bootstrap as section B of 54_stats_v7.py (days drawn once per building,
2,000 resamples). Reports, per room, the share of resamples in which either coefficient is non-positive (log ratio
undefined); a DerSimonian-Laird synthesis of the SIGNED DIFFERENCES (defined in every resample); and the ratio summaries
with and without the rooms whose ratio is undefined in some resamples.
Outputs: results/ratio_v13_rooms.csv, results/ratio_v13.txt"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from aal import load_aal
rng = np.random.default_rng(7); B = 2000
out = open("../results/ratio_v13.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(v) for v in a); print(s, flush=True); out.write(s + "\n")
q = lambda v: tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 3))
def suff(X, y, day): return {d: (X[day == d].T @ X[day == d], X[day == d].T @ y[day == d]) for d in np.unique(day)}
def solve(S, days):
    A = sum(S[d][0] for d in days if d in S); b = sum(S[d][1] for d in days if d in S); return np.linalg.lstsq(A, b, rcond=None)[0]
def stats(x, y, N, D, W, day):
    Z = [-x, -x * D] + ([-x * W] if W is not None else [])
    return suff(np.column_stack([N] + Z), y, day), suff(np.column_stack(Z), y, day)
def dl(y, v):
    w = 1 / v; yf = (w * y).sum() / w.sum(); Qc = (w * (y - yf) ** 2).sum(); k = len(y)
    tau2 = max(0.0, (Qc - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (v + tau2); m = (ws * y).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
    return m, m - 1.96 * se, m + 1.96 * se, (100 * max(0.0, (Qc - (k - 1)) / Qc) if Qc > 0 else 0.0)

ns = {"__file__": "21_aal_identifiability.py"}; exec(compile(open("21_aal_identifiability.py", encoding="utf-8").read().split("\nrows = []")[0], "aid", "exec"), ns)
ns2 = {"__file__": "23_sdu_magnitude.py"}; exec(compile(open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0], "sdu", "exec"), ns2)
bld = {"Aalborg": {}, "SDU": {}}
for r, raw in load_aal().items():
    X = ns["design"](raw); bld["Aalborg"][r] = stats(X.ex.values, X.y.values, X.N.values, X.D.values / 100.0, (X.W.values > 0).astype(float), np.array([str(d) for d in X.day]))
for room in (1, 2, 3):
    X = ns2["room_frame"](room); bld["SDU"][f"SDU {room}"] = stats(X.x.values, X.y.values, X.N.values, X.D.values / 100.0, None, X.DayId.values.astype(int).astype(str))
rows = []; keep = {}
for b, rooms in bld.items():
    uni = np.array(sorted(set().union(*[set(S1) for S1, _ in rooms.values()])))
    def est(days):
        return np.array([solve(S1, days)[2] for S1, _ in rooms.values()]), np.array([solve(S0, days)[1] for _, S0 in rooms.values()])
    w0, o0 = est(uni); bs = np.array([np.r_[est(rng.choice(uni, len(uni)))] for _ in range(B)]); k = len(rooms); W_, O_ = bs[:, :k], bs[:, k:]
    keep[b] = (w0, o0, W_, O_, list(rooms))
    for i, r in enumerate(rooms):
        d = O_[:, i] - W_[:, i]
        rows.append(dict(building=b, room=r, lamD=w0[i], lamD_lo=q(W_[:, i])[0], lamD_hi=q(W_[:, i])[1], lamD_noN=o0[i], diff=o0[i] - w0[i], diff_lo=q(d)[0], diff_hi=q(d)[1], se_diff=d.std(),
                         share_with_nonpos=float((W_[:, i] <= 0).mean()), share_without_nonpos=float((O_[:, i] <= 0).mean()), share_diff_negative=float((d < 0).mean()),
                         ratio=o0[i] / w0[i] if w0[i] > 0 and o0[i] > 0 else np.nan))
R = pd.DataFrame(rows); R.to_csv("../results/ratio_v13_rooms.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30); P(R.round(3).to_string(index=False))
P("\nDerSimonian-Laird synthesis of the signed differences without - with N (h-1), per-room SE from the joint-day bootstrap:")
for name, sel in [("Aalborg", R.building == "Aalborg"), ("SDU", R.building == "SDU"), ("all nine rooms", R.building != "")]:
    m, lo, hi, I2 = dl(R[sel]["diff"].values, R[sel].se_diff.values ** 2); P(f"   {name}: {m:.3f} [{lo:.3f}, {hi:.3f}], I2 = {I2:.0f}%, k = {sel.sum()}")
bad = R[(R.share_with_nonpos > 0) | (R.share_without_nonpos > 0)].room.tolist(); P("\nRooms with a non-positive coefficient in some resample:", bad)
for b, (w0, o0, W_, O_, names) in keep.items():
    ok = np.array([n not in bad for n in names])
    P(f"{b}: ratio of summed coefficients, all rooms {o0.sum() / w0.sum():.3f}, CI {q(O_.sum(1) / W_.sum(1))}; share of resamples with a non-positive sum {float(((W_.sum(1) <= 0) | (O_.sum(1) <= 0)).mean()):.3f}")
    if (~ok).any():
        P(f"   without {[n for n in names if n in bad]}: {o0[ok].sum() / w0[ok].sum():.3f}, CI {q(O_[:, ok].sum(1) / W_[:, ok].sum(1))}")
        P(f"   mean signed difference, all rooms {np.mean(o0 - w0):.3f}, CI {q((O_ - W_).mean(1))}; without them {np.mean((o0 - w0)[ok]):.3f}, CI {q((O_ - W_)[:, ok].mean(1))}")
ok = R[~R.room.isin(bad)]; lr = np.log(ok.ratio.values)
selw = {b: np.array([n not in bad for n in v[4]]) for b, v in keep.items()}
se = np.concatenate([np.log(keep[b][3][:, selw[b]] / keep[b][2][:, selw[b]]).std(0) for b in keep])
m, lo, hi, I2 = dl(lr, se ** 2); P(f"\nDerSimonian-Laird pooled ratio over the {len(ok)} rooms with a defined log ratio in every resample: {np.exp(m):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}], I2 = {I2:.0f}%")
out.close()
