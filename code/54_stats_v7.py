"""v7 statistical additions (second internal review, reports/23_chatgpt_review_v6.md). Local, no GPU.
 A. UPC: proportion of correctly ordered ventilation pairs with session- and institution-clustered bootstrap intervals.
 B. Omission effect (E1, primary analysis of 31_meta_feedback.py): day bootstrap with days drawn jointly for all rooms
    of a building; building-level summaries.
 C. Full leave-one-institution-out (UPC) and leave-one-office-out (Aalborg) tables from results/transfer_extra.csv.gz.
 D. Sensor-pair co-scaling slope with a session-clustered bootstrap interval.
 E. Surrogate fidelity diagnostics (spectrum, autocorrelation lags 1-12, marginal distribution after re-imposing the
    missing-data mask) and second-moment (Gram) matrices of the forecasting design, real vs surrogate.
Outputs: results/v7_stats.txt and results/v7_*.csv"""
import numpy as np, pandas as pd, warnings
from scipy.stats import ks_2samp
warnings.filterwarnings("ignore")
rng = np.random.default_rng(7); B = 5000
out = open("../results/v7_stats.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n")
q = lambda v: tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 3))

# ------------------------------------------------------------------ A. UPC ordered pairs
ORDER = ["None_v", "SS", "Cross"]
R = pd.read_csv("../results/ext_identifiability.csv"); rows = []
for _, r in R.iterrows():
    ms = [m for m in ORDER if pd.notna(r.get("lam_" + m))]
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)): rows.append(dict(session=r.session, site=r.site, ok=bool(r["lam_" + ms[j]] > r["lam_" + ms[i]])))
Pr = pd.DataFrame(rows); Pr.to_csv("../results/v7_upc_pairs.csv", index=False)
P(f"A. UPC ordered pairs: {Pr.ok.sum()}/{len(Pr)} = {Pr.ok.mean():.3f}; sessions with pairs {Pr.session.nunique()}, institutions {Pr.site.nunique()}")
for unit in ["session", "site"]:
    g = Pr.groupby(unit).ok.agg(["sum", "size"]); k = len(g)
    bs = [(lambda z: z["sum"].sum() / z["size"].sum())(g.iloc[rng.integers(0, k, k)]) for _ in range(B)]
    P(f"   cluster bootstrap by {unit} (k={k}): 95% CI {q(bs)}")
sess_all = Pr.groupby("session").ok.all()
P(f"   sessions with every pair correctly ordered: {sess_all.sum()}/{len(sess_all)}; institutions with all pairs correct: {int(Pr.groupby('site').ok.all().sum())}/{Pr.site.nunique()}")

# ------------------------------------------------------------------ B. joint-day bootstrap per building (E1)
from aal import load_aal
def suff(X, y, day): return {d: (X[day == d].T @ X[day == d], X[day == d].T @ y[day == d]) for d in np.unique(day)}
def solve(S, days):
    A = sum(S[d][0] for d in days if d in S); b = sum(S[d][1] for d in days if d in S); return np.linalg.lstsq(A, b, rcond=None)[0]
def stats(x, y, N, D, W, day):
    Z = [-x, -x * D] + ([-x * W] if W is not None else [])
    return suff(np.column_stack([N] + Z), y, day), suff(np.column_stack(Z), y, day)
ns = {"__file__": "21_aal_identifiability.py"}; exec(compile(open("21_aal_identifiability.py", encoding="utf-8").read().split("\nrows = []")[0], "aid", "exec"), ns)
ns2 = {"__file__": "23_sdu_magnitude.py"}; exec(compile(open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0], "sdu", "exec"), ns2)
bld = {"Aalborg": {}, "SDU": {}}
for r, raw in load_aal().items():
    X = ns["design"](raw); bld["Aalborg"][r] = stats(X.ex.values, X.y.values, X.N.values, X.D.values / 100.0, (X.W.values > 0).astype(float), np.array([str(d) for d in X.day]))
for room in (1, 2, 3):
    X = ns2["room_frame"](room); bld["SDU"][f"SDU {room}"] = stats(X.x.values, X.y.values, X.N.values, X.D.values / 100.0, None, X.DayId.values.astype(int).astype(str))
rowsB = []
for b, rooms in bld.items():
    uni = np.array(sorted(set().union(*[set(S1) for S1, _ in rooms.values()])))
    shared = np.mean([len(S1) for S1, _ in rooms.values()]) / len(uni)
    def est(days):
        w = np.array([solve(S1, days)[2] for S1, _ in rooms.values()]); o = np.array([solve(S0, days)[1] for _, S0 in rooms.values()]); return w, o
    w0, o0 = est(uni); bs = np.array([np.r_[est(rng.choice(uni, len(uni)))] for _ in range(2000)]); k = len(rooms)
    W_, O_ = bs[:, :k], bs[:, k:]
    lr = np.where((W_ > 0) & (O_ > 0), np.log(np.clip(O_, 1e-9, None) / np.clip(W_, 1e-9, None)), np.nan)
    P(f"B. {b}: {k} rooms, {len(uni)} calendar days (mean share of days per room {shared:.2f})")
    P(f"   mean difference without-with N (h-1): {np.mean(o0 - w0):.3f}, joint-day 95% CI {q((O_ - W_).mean(1))}")
    P(f"   ratio of summed coefficients: {o0.sum() / w0.sum():.3f}, CI {q(O_.sum(1) / W_.sum(1))}")
    P(f"   geometric-mean ratio: {np.exp(np.mean(np.log(o0 / w0))) if (o0 > 0).all() and (w0 > 0).all() else np.nan:.3f}, CI {q(np.exp(np.nanmean(lr, 1)))}; resamples with a non-positive coefficient: {np.isnan(lr).any(1).mean():.3f}")
    P(f"   rooms with negative difference in every resample: share of resamples with all rooms negative = {((O_ - W_) < 0).all(1).mean():.3f}")
    c = np.corrcoef((O_ - W_).T); P(f"   between-room correlation of bootstrap differences: mean off-diagonal {c[np.triu_indices(k, 1)].mean():.2f}")
    for i, r in enumerate(rooms): rowsB.append(dict(building=b, room=r, lamD=w0[i], lamD_noN=o0[i], diff=o0[i] - w0[i], lo=q((O_ - W_)[:, i])[0], hi=q((O_ - W_)[:, i])[1]))
pd.DataFrame(rowsB).to_csv("../results/v7_joint_building.csv", index=False)

# ------------------------------------------------------------------ C. LOIO / LOOO tables
T = pd.read_csv("../results/transfer_extra.csv.gz"); T = T[T.exp.isin(["upc_loio", "aal_looo"])]
u = T.groupby(["exp", "held", "h", "model", "world", "seed"], as_index=False)[["se", "se0", "ae", "ae0", "n"]].sum()
u = u.groupby(["exp", "held", "h", "model", "world"], as_index=False)[["se", "se0", "ae", "ae0", "n"]].mean()       # seed average
u["skill"] = 1 - u.se / u.se0; u["rmse"] = np.sqrt(u.se / u.n); u["rmse_pers"] = np.sqrt(u.se0 / u.n); u["mae"] = u.ae / u.n; u["mae_pers"] = u.ae0 / u.n; u["minutes"] = u.h * 5
u.to_csv("../results/v7_loo_units.csv", index=False)
rowsC = []
for (e, h, m), g in u.groupby(["exp", "h", "model"]):
    piv = {w: g[g.world == w].set_index("held") for w in ["real", "phase", "iaaft"]}; units = piv["real"].index.values; k = len(units)
    sk = lambda w, idx: 1 - piv[w].se.values[idx].sum() / piv[w].se0.values[idx].sum()
    al = np.arange(k); bs = np.array([[sk("real", i), sk("real", i) - sk("phase", i), sk("real", i) - sk("iaaft", i)] for i in (rng.integers(0, k, k) for _ in range(2000))])
    rowsC.append(dict(exp=e, minutes=h * 5, model=m, units=k, n=int(piv["real"].n.sum()), skill_real=sk("real", al), skill_lo=q(bs[:, 0])[0], skill_hi=q(bs[:, 0])[1],
                      skill_phase=sk("phase", al), skill_iaaft=sk("iaaft", al), real_minus_phase=sk("real", al) - sk("phase", al), rp_lo=q(bs[:, 1])[0], rp_hi=q(bs[:, 1])[1],
                      real_minus_iaaft=sk("real", al) - sk("iaaft", al), ri_lo=q(bs[:, 2])[0], ri_hi=q(bs[:, 2])[1],
                      units_positive=int((piv["real"].skill > 0).sum()), units_real_gt_phase=int((piv["real"].skill.values > piv["phase"].reindex(units).skill.values).sum()),
                      rmse=np.sqrt(piv["real"].se.sum() / piv["real"].n.sum()), rmse_pers=np.sqrt(piv["real"].se0.sum() / piv["real"].n.sum()),
                      mae=piv["real"].ae.sum() / piv["real"].n.sum(), mae_pers=piv["real"].ae0.sum() / piv["real"].n.sum()))
C = pd.DataFrame(rowsC); C.to_csv("../results/v7_loo_summary.csv", index=False)
pd.set_option("display.width", 300, "display.max_columns", 40); P("C. leave-one-unit-out summary (unit bootstrap, 2000)\n" + C.round(3).to_string(index=False))

# ------------------------------------------------------------------ D. co-scaling slope
Pp = pd.read_csv("../results/ext_sensor_coscaling.csv"); ss = Pp.session.unique(); gi = {s: Pp[Pp.session == s] for s in ss}
sl = [np.polyfit(z.la, z.ll, 1)[0] for z in (pd.concat([gi[s] for s in rng.choice(ss, len(ss))]) for _ in range(2000))]
P(f"D. co-scaling slope {np.polyfit(Pp.la, Pp.ll, 1)[0]:.3f}, session-clustered 95% CI {q(sl)}; pairs {len(Pp)}, sessions {len(ss)}")

# ------------------------------------------------------------------ E. surrogate fidelity
from prep import grid
from fc import samples, stack, feats, phase_randomized, iaaft, _fill
from ext import load_ext
G = grid(); E, _ = load_ext(); A = load_aal()
series = {"Castellon": [G[r].co2.values.astype(float) for r in sorted(G)], "Aalborg": [x.co2.values.astype(float) for x in A.values()], "UPC": []}
for seg, g in E.groupby("segment"):
    s = g.set_index("Datetime").co2; s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
    for off in range(5):
        c = s.iloc[off::5].values.astype(float)
        if np.isfinite(c).sum() >= 30: series["UPC"].append(c)
def acf(c, L=12):
    z = c - np.nanmean(c); v = np.nanmean(z * z); return np.array([np.nanmean(z[l:] * z[:-l]) / v for l in range(1, L + 1)])
def gram(cs, h=3):
    S = stack([samples(c, pd.date_range("2020-01-01", periods=len(c), freq="5min"), h, "r") for c in cs if len(c) >= 12 + h + 1])
    M = np.c_[feats(S, "lags"), S["y"] - S["last"]]; M = M - M.mean(0); return M.T @ M / len(M), len(M)
rowsE = []
for name, cs in series.items():
    Gr, n = gram(cs)
    for wname, f in [("phase", phase_randomized), ("iaaft", iaaft)]:
        r2 = np.random.default_rng(11); sur = [f(c, r2) for c in cs]; d = []
        for c, s in zip(cs, sur):
            x = _fill(c); a0 = np.abs(np.fft.rfft(x - x.mean())); a1 = np.abs(np.fft.rfft(_fill(s) - np.nanmean(s)))
            ok = np.isfinite(c)
            d.append((np.linalg.norm(a1 - a0) / max(np.linalg.norm(a0), 1e-12), np.nanmax(np.abs(acf(c) - acf(s))) if ok.sum() > 30 else np.nan, ks_2samp(c[ok], s[ok]).statistic, len(c)))
        d = np.array(d); Gs, _ = gram(sur)
        # ridge coefficients implied by the two Gram matrices (alpha = 1 on the raw scale is negligible here): b = Sxx^-1 Sxy
        b_r = np.linalg.solve(Gr[:-1, :-1], Gr[:-1, -1]); b_s = np.linalg.solve(Gs[:-1, :-1], Gs[:-1, -1])
        mse = lambda b: Gr[-1, -1] - 2 * b @ Gr[:-1, -1] + b @ Gr[:-1, :-1] @ b
        rowsE.append(dict(dataset=name, world=wname, series=len(cs), median_len=int(np.median(d[:, 3])), windows=n, spectrum_rel_err=np.nanmedian(d[:, 0]), acf_max_abs_diff=np.nanmedian(d[:, 1]),
                          ks_marginal=np.nanmedian(d[:, 2]), gram_rel_frobenius=np.linalg.norm(Gs - Gr) / np.linalg.norm(Gr),
                          insample_skill_real_coef=1 - mse(b_r) / Gr[-1, -1], insample_skill_surrogate_coef=1 - mse(b_s) / Gr[-1, -1]))
Ef = pd.DataFrame(rowsE); Ef.to_csv("../results/v7_surrogate_fidelity.csv", index=False)
P("E. surrogate fidelity (medians over series; Gram of 12-lag design + 15-min increment)\n" + Ef.round(4).to_string(index=False))
out.close()
