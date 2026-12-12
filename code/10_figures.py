"""Main figures (vector PDF + PNG). All inputs are files in results/ or the raw data."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prep import grid, meta
from fc import phase_randomized

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
OI = {"real": "#000000", "phase": "#0072B2", "iaaft": "#56B4E9", "reversed": "#E69F00", "temperature": "#D55E00"}
LAB = {"real": "real classrooms", "phase": "phase-randomised noise", "iaaft": "IAAFT noise", "reversed": "time-reversed", "temperature": "temperature record"}
HM = {1: 5, 3: 15, 6: 30, 12: 60, 24: 120}
G = grid(); M = meta()


def lab(ax, s): ax.text(-0.22, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def save(fig, name):
    fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ Figure 1
S = pd.read_csv("../results/confirm_skill_worlds.csv"); R2 = pd.read_csv("../results/confirm_r2_worlds.csv", header=[0], index_col=[0, 1])
fig = plt.figure(figsize=(6.5, 6.21)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=.5, wspace=.38)
ax = fig.add_subplot(gs[0, :2]); x = G["VA_03"]; n = int(len(x) * .6); c = x.co2.values[:n].astype(float)
sur = phase_randomized(c, np.random.default_rng(1000)); a, b = 288 * 6, 288 * 10; hrs = np.arange(b - a) / 12 / 24
ax.plot(hrs, c[a:b], color=OI["real"], label="measured CO$_2$ (room VA_03)"); ax.plot(hrs, sur[a:b], color=OI["phase"], lw=.9, label="phase-randomised surrogate (same power spectrum)")
ax.set_xlabel("time (days)"); ax.set_ylabel("CO$_2$ (ppm)"); ax.legend(loc="upper right", fontsize=7); lab(ax, "a")
ax = fig.add_subplot(gs[0, 2]); pr = {1: None}
r2 = R2.loc[("ridge", "real")].values; r2p = R2.loc[("ridge", "phase")].values; hh = [HM[int(float(k))] for k in R2.columns]
ax.plot(hh, r2, "o-", color=OI["real"], ms=3, label="trained on real"); ax.plot(hh, r2p, "s--", color=OI["phase"], ms=3, label="trained on noise")
ax.set_xscale("log"); ax.set_xticks(hh); ax.set_xticklabels(hh); ax.set_xlabel("horizon (min)"); ax.set_ylabel("R$^2$ on real held-out data"); ax.set_ylim(0, 1); ax.legend(fontsize=7); lab(ax, "b")
for j, model in enumerate(["ridge", "hgb", "gru"]):
    ax = fig.add_subplot(gs[1, j])
    for w in ["real", "phase", "iaaft", "reversed", "temperature"]:
        q = S[(S.model == model) & (S.world == w)].sort_values("h"); xx = [HM[h] for h in q.h]
        off = {"real": 0.94, "phase": 0.97, "iaaft": 1.0, "reversed": 1.03, "temperature": 1.06}[w]
        ax.errorbar(np.array(xx) * off, q.skill, yerr=[q.skill - q.lo, q.hi - q.skill], fmt="o-", ms=3, lw=1, color=OI[w], label=LAB[w], capsize=1.5)
    ax.axhline(0, color="grey", lw=.6, ls=":"); ax.set_xscale("log"); ax.set_xticks([5, 15, 30, 60, 120]); ax.set_xticklabels([5, 15, 30, 60, 120])
    ax.set_xlabel("horizon (min)"); ax.set_title({"ridge": "linear (ridge)", "hgb": "gradient-boosted trees", "gru": "recurrent network (GRU)"}[model], fontsize=8)
    ax.set_ylim(-0.6, 0.45)
    if j == 0: ax.set_ylabel("skill over persistence\n(unseen school, 12 rooms)"); ax.legend(fontsize=6.5, loc="lower left", title="training data", title_fontsize=6.5)
    lab(ax, "cde"[j])
save(fig, "fig1_phenomenon")

# ------------------------------------------------------------------ Figure 2
K = pd.read_csv("../results/confirm_clock_split.csv"); hh = [HM[h] for h in K.h]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.3), gridspec_kw=dict(wspace=.7))
ax = axs[0]
ax.errorbar(hh, K.clock_gain_same_rooms, yerr=[K.clock_gain_same_rooms - K.lo1, K.hi1 - K.clock_gain_same_rooms], fmt="o-", ms=3, color="#009E73", capsize=1.5, label="same rooms, later weeks")
ax.errorbar(hh, K.clock_gain_loso, yerr=[K.clock_gain_loso - K.lo2, K.hi2 - K.clock_gain_loso], fmt="s-", ms=3, color="#CC79A7", capsize=1.5, label="unseen school")
ax.axhline(0, color="grey", lw=.6, ls=":"); ax.set_xscale("log"); ax.set_xticks(hh); ax.set_xticklabels(hh); ax.set_xlabel("horizon (min)"); ax.set_ylabel("change in skill from adding\nclock and calendar features"); ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24)); lab(ax, "a")
ax = axs[1]
for col, l, c_, m in [("skill_random", "random rows", "#D55E00", "o"), ("skill_same", "same rooms, later weeks", "#009E73", "s"), ("skill_loso", "unseen school", "#CC79A7", "^")]:
    ax.plot(hh, K[col], m + "-", ms=3, color=c_, label=l)
ax.axhline(0, color="grey", lw=.6, ls=":"); ax.set_xscale("log"); ax.set_xticks(hh); ax.set_xticklabels(hh); ax.set_xlabel("horizon (min)"); ax.set_ylabel("skill over persistence\n(trees, lags + clock)"); ax.legend(fontsize=6.5, title="evaluation protocol", title_fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24)); lab(ax, "b")
ax = axs[2]; C = pd.read_csv("../results/confirm_real_minus_phase_by_school.csv")
for model, m, c_ in [("ridge", "o", "#000000"), ("hgb", "s", "#0072B2"), ("gru", "^", "#E69F00")]:
    for sch, fill, off0 in [("VA", c_, .93), ("VF", "white", 1.0)]:
        z = C[(C.model == model) & (C.test_school == sch)].sort_values("h"); off = off0 * {"ridge": 1, "hgb": 1.035, "gru": 1.07}[model]
        ax.errorbar(np.array([HM[h] for h in z.h]) * off, z.real_minus_phase, yerr=[z.real_minus_phase - z.lo, z.hi - z.real_minus_phase], fmt=m, ms=3.5, color=c_, mfc=fill, capsize=1.5, lw=.8,
                    label={"ridge": "ridge", "hgb": "trees", "gru": "GRU"}[model] + (" (test VA)" if sch == "VA" else " (test VF)"))
ax.axhspan(-.02, .02, color="grey", alpha=.2, lw=0); ax.axhline(0, color="grey", lw=.6, ls=":"); ax.set_xscale("log"); ax.set_xticks(hh); ax.set_xticklabels(hh)
ax.set_xlabel("horizon (min)"); ax.set_ylabel("skill(real) − skill(phase)"); ax.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=.6, handletextpad=.2); lab(ax, "c")
save(fig, "fig2_shortcuts")

# ------------------------------------------------------------------ Figure 3: the orbit on a real day
x = G["VA_04"]; d = x.loc["2021-06-08 08:00":"2021-06-08 15:00"].co2.interpolate(limit=2)
base = x.loc["2021-06-08"].co2.quantile(.05); ex = (d - base).clip(lower=5).rolling(3, center=True, min_periods=1).median()
t = np.arange(len(ex)) / 12 + 8; dx = np.gradient(ex.values, 1 / 12)
lam_min = np.maximum(0, -dx / ex.values)
lamA = np.full(len(ex), max(lam_min.max(), 0.1) * 1.02); sA = dx + lamA * ex.values           # constant ventilation, variable emission
s0 = np.maximum(dx, 0).max() * 1.05; sB = np.full(len(ex), s0); lamB = (sB - dx) / ex.values  # constant emission, variable ventilation
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.88), gridspec_kw=dict(wspace=.5))
axs[0].plot(t, d.values, color="k"); axs[0].axhline(base, color="grey", ls=":", lw=.7); axs[0].set_ylabel("CO$_2$ (ppm)"); axs[0].set_xlabel("local time (h)"); lab(axs[0], "a")
axs[1].fill_between(t, lam_min, 40, color="#0072B2", alpha=.12, lw=0, label="admissible set")
axs[1].plot(t, lam_min, color="#0072B2", lw=.8, label="lower bound $\\lambda_{min}$"); axs[1].plot(t, lamA, color="#D55E00", label="explanation A"); axs[1].plot(t, lamB, color="#009E73", label="explanation B")
axs[1].set_yscale("symlog", linthresh=1); axs[1].set_ylim(0, 40); axs[1].set_ylabel("ventilation rate $\\lambda$ (h$^{-1}$)"); axs[1].set_xlabel("local time (h)"); axs[1].legend(fontsize=5.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=.8); lab(axs[1], "b")
axs[2].plot(t, sA, color="#D55E00", label="A: constant ventilation"); axs[2].plot(t, sB, color="#009E73", label="B: constant emission")
axs[2].set_ylabel("emission $s$ (ppm h$^{-1}$)"); axs[2].set_xlabel("local time (h)"); axs[2].set_yscale("symlog", linthresh=1000); axs[2].legend(fontsize=6); lab(axs[2], "c")
save(fig, "fig3_orbit"); print("orbit day: lamA", lamA[0].round(2), "s0", round(s0), "lamB range", np.round([lamB.min(), lamB.max()], 2), "sA range", np.round([sA.min(), sA.max()]))

# ------------------------------------------------------------------ Figure 4: physical consistency
E = pd.read_csv("../results/confirm_decay_events.csv"); E["g"] = E.gA * 3.0 * 1000   # mL/s per person, 3 m ceiling
Sm = pd.read_csv("../results/sim_estimator.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.22), gridspec_kw=dict(wspace=.85, width_ratios=[1, 1.1]))
ax = axs[0]; pos = 0; ticks = []
for part in ["discovery", "confirmation"]:
    for s, c_ in [("VF", "#0072B2"), ("VA", "#D55E00")]:
        v = E[(E.part == part) & (E.school == s)].g.values
        ax.boxplot(v, positions=[pos], widths=.6, showfliers=False, medianprops=dict(color="k"), boxprops=dict(color=c_), whiskerprops=dict(color=c_), capprops=dict(color=c_))
        ax.plot(np.random.default_rng(pos).normal(pos, .08, len(v)), v, ".", ms=2, color=c_, alpha=.4); ticks.append(f"{s}\n{part[:4]}.\nn={len(v)}"); pos += 1
ax.axhspan(3.0, 4.5, color="grey", alpha=.25, lw=0); ax.text(-0.4, 4.4, "expected range (Persily & de Jonge 2017)", fontsize=6, ha="left", va="top")
ax.axhline(0, color="grey", lw=.6, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels(ticks, fontsize=6.5); ax.set_ylim(-3, 9); ax.set_ylabel("implied CO$_2$ emission per person (mL s$^{-1}$)"); lab(ax, "a")
ax = axs[1]; order = ["ideal", "noise 10 ppm", "exit over 10 min", "baseline 30 ppm too low", "ventilation halves at exit", "two-zone, exchange 6 /h", "two-zone, exchange 2 /h", "ventilation doubles at exit"]
for k, (lam, c_) in enumerate([(1.5, "#56B4E9"), (3.0, "#0072B2"), (6.0, "#000000")]):
    q = Sm[Sm.lam_occ == lam].set_index("case").reindex(order); y = np.arange(len(order)) + (k - 1) * .22
    ax.errorbar(q.ratio_med, y, xerr=[q.ratio_med - q.q10, q.q90 - q.ratio_med], fmt="o", ms=3, color=c_, capsize=1.5, label=f"$\\lambda$ = {lam:g} h$^{{-1}}$")
ax.axvline(1, color="grey", lw=.6, ls=":"); ax.axvspan(0.3, 0.45, color="#D55E00", alpha=.15, lw=0)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.5); ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xticks([.2, .5, 1, 2]); ax.set_xticklabels([.2, .5, 1, 2])
ax.set_xlabel("implied / true emission (simulation)"); ax.legend(fontsize=6.5, loc="lower right"); lab(ax, "b")
save(fig, "fig4_consistency")
print("figures written")
