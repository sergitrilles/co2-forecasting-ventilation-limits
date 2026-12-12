"""Final main figures for the manuscript (vector PDF + PNG). Inputs: results/ only (and the raw grid for panel 1a)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prep import grid
from fc import phase_randomized

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "xtick.major.width": .6, "ytick.major.width": .6})
K, BL, SB, OR, VE, RE, PU, GR = "#000000", "#0072B2", "#56B4E9", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7f7f7f"
R = "../results/"


def lab(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def save(fig, name):
    fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=220); plt.close(fig)


# =========================================================== Figure 1: the phenomenon
G = grid()
fig = plt.figure(figsize=(6.5, 5.9)); gs = fig.add_gridspec(2, 3, hspace=.5, wspace=.75, width_ratios=[1.1, 1, 1], height_ratios=[1, 1.25])
ax = fig.add_subplot(gs[0, :]); x = G["VA_03"]; n = int(len(x) * .6); c = x.co2.values[:n].astype(float)
sur = phase_randomized(c, np.random.default_rng(1000)); a, b = 288 * 6, 288 * 10; t = np.arange(b - a) / 288
ax.plot(t, c[a:b], color=K, label="measured CO$_2$, classroom VA_03")
ax.plot(t, sur[a:b], color=BL, lw=.8, label="phase-randomised surrogate of the same record (same power spectrum)")
ax.set_xlabel("time (days)"); ax.set_ylabel("CO$_2$ (ppm)"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=7.5); lab(ax, "a", -0.07)
# 1b: R2 of persistence vs best model at 5 min, three test sets
ax = fig.add_subplot(gs[1, 0])
sets = ["2 schools\n(cross)", "UPC\n(13 inst.)", "Aalborg\n(6 offices)"]
pers = [0.924, 0.973, 0.980]; best = [0.927, 0.979, np.nan]
xx = np.arange(3); ax.bar(xx - .18, pers, .34, color=GR, label="persistence")
ax.bar(xx[:2] + .18, best[:2], .34, color=K, label="best learned model")
ax.text(2.18, .905, "all models below persistence", ha="center", va="bottom", fontsize=6.8, rotation=90)
ax.set_xticks(xx); ax.set_xticklabels(sets, fontsize=7); ax.set_ylim(.9, 1.02); ax.set_yticks([.9, .92, .94, .96, .98, 1.0]); ax.set_ylabel("R$^2$ at 5 min (axis from 0.9)"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24)); lab(ax, "b", -0.3)
# 1c: ridge real vs noise across all test sets and horizons
ax = fig.add_subplot(gs[1, 1])
SS = pd.read_csv(R + "confirm_skill_by_school.csv").rename(columns=str)
def sk(cond, sch): return SS[(SS.cond == cond) & (SS.sch == sch)].iloc[0]
pts = []
for sch, mk, col in [("VA", "o", K), ("VF", "s", K)]:
    for h, hm in [("3", 15), ("6", 30), ("12", 60)]:
        pts.append(("cross-school", sk("world|real|ridge|lags", sch)[h], sk("world|phase|ridge|lags", sch)[h], mk, col))
E = pd.read_csv(R + "ext_forecast_summary.csv"); A = pd.read_csv(R + "aal_forecast_summary.csv")
for _, r in E[E.model == "ridge"].iterrows(): pts.append(("UPC", r.skill_real, r.skill_phase, "^", OR))
for _, r in A[A.model == "ridge"].iterrows(): pts.append(("Aalborg", r.skill_real, r.skill_phase, "D", RE))
seen = set()
for name, re_, ph, mk, col in pts:
    ax.plot(ph, re_, mk, color=col, ms=3.5, mfc="white" if name == "cross-school" and mk == "s" else col, label=None if name in seen else name); seen.add(name)
lim = [-0.45, 0.4]; ax.plot(lim, lim, color=GR, lw=.6, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("skill, trained on noise"); ax.set_ylabel("skill, trained on real rooms"); ax.set_title("linear forecaster", fontsize=7.5)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1); lab(ax, "c", -0.3)
# 1d: same for trees and GRU
ax = fig.add_subplot(gs[1, 2])
pts = []
for m, col in [("hgb", BL), ("gru", OR)]:
    for sch in ("VA", "VF"):
        for h in ("3", "6", "12"):
            pts.append((m, sk(f"world|real|{m}|lags", sch)[h], sk(f"world|phase|{m}|lags", sch)[h], "o", col))
    for _, r in E[E.model == m].iterrows(): pts.append((m, r.skill_real, r.skill_phase, "^", col))
    for _, r in A[A.model == m].iterrows(): pts.append((m, r.skill_real, r.skill_phase, "D", col))
seen = set()
for m, re_, ph, mk, col in pts:
    ax.plot(ph, re_, mk, color=col, ms=3.5, label=None if m in seen else {"hgb": "gradient-boosted trees", "gru": "recurrent network"}[m]); seen.add(m)
ax.plot(lim, lim, color=GR, lw=.6, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("skill, trained on noise"); ax.set_title("nonlinear forecasters", fontsize=7.5); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1); lab(ax, "d", -0.25)
save(fig, "final_fig1")

# =========================================================== Figure 2: transfer of what nonlinear models learn
MB = pd.read_csv(R + "confirm_real_minus_phase_by_school.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.84), gridspec_kw=dict(wspace=.35))
for ax, (m, title) in zip(axs, [("hgb", "gradient-boosted trees"), ("gru", "recurrent network (GRU)")]):
    rows = []
    for sch, nm in [("VA", "VF→VA"), ("VF", "VA→VF")]:
        for h in (3, 12):
            r = MB[(MB.model == m) & (MB.test_school == sch) & (MB.h == h)].iloc[0]; rows.append((nm, h * 5, r.real_minus_phase, r.lo, r.hi))
    for h in (15, 60):
        r = E[(E.model == m) & (E.h == h)].iloc[0]; rows.append(("12 rooms→UPC", h, r.real_minus_phase, r.lo, r.hi))
        r = A[(A.model == m) & (A.h == h)].iloc[0]; rows.append(("12 rooms→Aalborg", h, r.real_minus_phase, r.lo, r.hi))
    order = ["VF→VA", "VA→VF", "12 rooms→UPC", "12 rooms→Aalborg"]
    for i, nm in enumerate(order):
        for j, (h, col) in enumerate([(15, SB), (60, BL)]):
            q = [r for r in rows if r[0] == nm and r[1] == h][0]
            ax.errorbar(i + (j - .5) * .25, q[2], yerr=[[q[2] - q[3]], [q[4] - q[2]]], fmt="o", ms=4, color=col, capsize=1.5, label=f"{h} min" if i == 0 else None)
    ax.axhline(0, color=GR, lw=.6, ls=":"); ax.axhspan(-.02, .02, color=GR, alpha=.15, lw=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(["school VF\n→ school VA", "school VA\n→ school VF", "12 classrooms\n→ 14 institutions", "12 classrooms\n→ 6 offices"], fontsize=6.3)
    ax.set_title(title, fontsize=7.5); ax.set_ylim(-0.5, 0.32)
    if m == "hgb": ax.set_ylabel("skill(trained on real) − skill(trained on noise)"); ax.legend(fontsize=6.5, loc="lower left", title="horizon", title_fontsize=6.5)
    lab(ax, "ab"[m == "gru"], -0.15)
save(fig, "final_fig2")

# =========================================================== Figure 3: the orbit and what a head count buys
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.1), gridspec_kw=dict(wspace=.55, width_ratios=[1, 1, 1.2]))
x = G["VA_04"]; d = x.loc["2021-06-08 08:00":"2021-06-08 15:00"].co2.interpolate(limit=2)
base = x.loc["2021-06-08"].co2.quantile(.05); ex = (d - base).clip(lower=5).rolling(3, center=True, min_periods=1).median()
tt = np.arange(len(ex)) / 12 + 8; dx = np.gradient(ex.values, 1 / 12); lam_min = np.maximum(0, -dx / ex.values)
lamA = np.full(len(ex), lam_min.max() * 1.02); sA = dx + lamA * ex.values
s0 = np.maximum(dx, 0).max() * 1.05; lamB = (s0 - dx) / ex.values
ax = axs[0]; ax.plot(tt, d.values, color=K); ax.set_ylabel("CO$_2$ (ppm)"); ax.set_xlabel("local time (h)"); ax.set_title("one classroom, one morning", fontsize=7.5); lab(ax, "a", -0.3)
ax = axs[1]; ax.fill_between(tt, lam_min, 300, color=BL, alpha=.12, lw=0, label="admissible set")
ax.plot(tt, lam_min, color=BL, lw=.7, label="$\\lambda_{min}=\\max(0,-\\dot x/x)$"); ax.plot(tt, lamA, color=RE, label="A: constant $\\lambda$")
ax.plot(tt, lamB, color=VE, label="B: constant emission"); ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 300)
ax.set_ylabel("air-change rate $\\lambda$ (h$^{-1}$)"); ax.set_xlabel("local time (h)"); ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1); ax.set_title("both satisfy the\ndiscretised mass balance", fontsize=7.5); lab(ax, "b", -0.3)
ax = axs[2]; U = pd.read_csv(R + "ext_identifiability.csv")
for k, (lbl, col) in enumerate([("None_v", K), ("SS", BL), ("Cross", OR)]):
    for j, (pref, mk) in enumerate([("lam_", "o"), ("lam0_", "x")]):
        v = U[pref + lbl].dropna().values; xs = k * 1.0 + (j - .5) * .38 + np.random.default_rng(k * 10 + j).normal(0, .04, len(v))
        ax.plot(xs, v, mk, color=col, ms=2.8, alpha=.75, mfc="none" if mk == "o" else col)
        ax.plot([k + (j - .5) * .38 - .13, k + (j - .5) * .38 + .13], [np.median(v)] * 2, color=col, lw=1.6)
ax.axhline(0, color=GR, lw=.6, ls=":"); ax.set_xticks(range(3)); ax.set_xticklabels(["windows\nclosed", "single-\nsided", "cross"], fontsize=6.8)
ax.set_ylim(-3, 9.5); ax.set_ylabel("fitted air-change rate (h$^{-1}$)")
ax.plot([], [], "o", color=GR, mfc="none", ms=3, label="with head count"); ax.plot([], [], "x", color=GR, ms=3, label="without head count")
ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1); ax.set_title("42 sessions, 13 institutions", fontsize=7.5); lab(ax, "c", -0.3)
save(fig, "final_fig3")

# =========================================================== Figure 4: occupancy-feedback bias and the missing scale
AL = pd.read_csv(R + "aal_identifiability.csv"); SD = pd.read_csv(R + "sdu_magnitude.csv")
SV = pd.read_csv(R + "sdu_magnitude_sensitivity.csv"); DG = pd.read_csv(R + "sdu_diagnostic.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.94), gridspec_kw=dict(wspace=.38, width_ratios=[1.35, 1]))
ax = axs[0]
names = [f"office {r[-1]}" for r in AL.room] + [f"SDU {i}" for i in (1, 2, 3)]
w = np.r_[AL.lamD.values, SD.lamD.values]; wlo = np.r_[AL.lamD_lo.values, SD.lamD_lo.values]; whi = np.r_[AL.lamD_hi.values, SD.lamD_hi.values]
wo = np.r_[AL.lamD_noN.values, SD.lamD_noN.values]
xx = np.arange(len(w))
ax.errorbar(xx - .12, w, yerr=[w - wlo, whi - w], fmt="o", ms=4, color=K, capsize=1.5, label="with head count")
ax.plot(xx + .12, wo, "o", ms=4, color=RE, mfc="white", label="without head count")
for i in xx: ax.plot([i - .12, i + .12], [w[i], wo[i]], color=GR, lw=.6)
ax.axvline(5.5, color=GR, lw=.5, ls="--"); ax.axhline(0, color=GR, lw=.6, ls=":")
ax.set_xticks(xx); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=6.5)
ax.set_ylabel("damper effect $\\lambda_D$ (h$^{-1}$, fully open)"); ax.legend(fontsize=6.5, loc="upper left")
ax.set_title("demand-controlled rooms: Aalborg (6) and SDU (3)", fontsize=7.5); lab(ax, "a", -0.13)
ax = axs[1]
for room, col in zip((1, 2, 3), (K, BL, OR)):
    vals = [SD[SD.room == room].g_implied_mLs.iloc[0]] + list(SV[SV.room == room].g_implied_mLs) + list(DG[(DG.room == room) & (DG.g_implied_mLs > 0)].g_implied_mLs)
    ax.plot(np.full(len(vals), room) + np.random.default_rng(room).normal(0, .05, len(vals)), vals, "o", ms=2.8, color=col, alpha=.7)
    ax.plot(room, SD[SD.room == room].g_implied_mLs.iloc[0], "D", ms=5, color=col)
ax.axhspan(3.1, 6.0, color=VE, alpha=.2, lw=0); ax.text(0.55, 4.3, "physiological range\n(Persily & de Jonge 2017)", fontsize=6, va="center")
ax.set_yscale("log"); ax.set_ylim(.1, 10); ax.set_xlim(.4, 3.5); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["lecture\n461 m$^3$", "study\n419 m$^3$", "study\n419 m$^3$"], fontsize=6.5)
ax.set_ylabel("implied CO$_2$ emission per person (mL s$^{-1}$)"); ax.set_title("known volume, known head count", fontsize=7.5); lab(ax, "b", -0.25)
save(fig, "final_fig4")
print("final figures written")
