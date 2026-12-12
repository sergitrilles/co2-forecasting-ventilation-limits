"""Figures for manuscript v6 (post-review): estimators, omission effect by building, transfer with IAAFT."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib.util import spec_from_file_location, module_from_spec
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
K, BL, OR, VE, RE, GR, PU = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f", "#CC79A7"
R = "../results/"


def lab(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def save(fig, name):
    fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=220); plt.close(fig)


# =========================================================================== Figure: estimators
spec = spec_from_file_location("oe", "45_output_error.py"); OE = module_from_spec(spec); spec.loader.exec_module(OE)
S = pd.read_csv(R + "estimators_sim.csv"); A = pd.read_csv(R + "estimators_aalto.csv"); O = pd.read_csv(R + "output_error.csv")
fig = plt.figure(figsize=(6.5, 6.72)); gs = fig.add_gridspec(4, 3, height_ratios=[1, 0.62, 0.22, 0.22], hspace=.75, wspace=.45)
ests = ["E1 diff+OLS", "E2 integrated", "E3 exact one-step", "E4 output error", "E5 output error + sensor lag"]
short = ["E1", "E2", "E3", "E4", "E5"]
# a: simulation
ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
conds = [(0.0, 0.0, "no noise,\nno lag", K), (10.0, 0.0, "10 ppm noise", BL), (10.0, 5.0, "10 ppm noise,\n5-min lag", RE)]
for j, (nz, tau, name, col) in enumerate(conds):
    m = S[(S.noise == nz) & (S.tau_min == tau)].groupby("est").c_a.median().reindex(ests)
    ax.plot(np.arange(5) + (j - 1) * .18, m.values, "o", ms=4, color=col, label=name.replace("\n", " "))
ax.axhline(1, color=GR, ls="--", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(short)
ax.set_ylabel("emission scale $c_a$ (truth 1)"); ax.set_title("Simulation (truth known)", fontsize=7.5); ax.set_ylim(0.4, 1.5)
ax.legend(fontsize=5.8, loc="upper left")
# b: Aalto per file
ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
files = [("training_data_1.csv", "train 1"), ("training_data_2.csv", "train 2"), ("ventilation_test.csv", "vent. test"), ("ALL", "all")]
for j, (f, nm) in enumerate(files):
    d = A[(A.file == f) & (A.baseline == "p02")].set_index("est")
    for i, e in enumerate(["E1 diff+OLS", "E4 output error", "E5 output error + sensor lag"]):
        col = [RE, BL, VE][i]
        ax.plot(j + (i - 1) * .2, d.loc[e, "c_a"], "o", ms=4, color=col, label=["E1", "E4", "E5"][i] + " $c_a$" if j == 0 else None)
        ax.plot(j + (i - 1) * .2, d.loc[e, "k"], "^", ms=4, mfc="white", color=col, label=["E1", "E4", "E5"][i] + " $k$" if j == 0 else None)
ax.axhline(1, color=GR, ls="--", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n in files], fontsize=6.3)
ax.set_ylabel("ratio to physical value"); ax.set_ylim(0.3, 1.45); ax.text(.5, 1.27, "Aalto room, measured airflow", transform=ax.transAxes, ha="center", fontsize=7.5)
ax.legend(fontsize=5.6, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.07), handletextpad=.2, columnspacing=.6)
# c: emission scale across rooms, E1 vs OE, bootstrap CI
ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
rooms = ["Aalto", "SDU 1", "SDU 2", "SDU 3", "ROBOD 3", "ROBOD 4", "ROBOD 5"]
for i, r in enumerate(rooms):
    d = O[O.name == r]; p = d[d.rep == 0].iloc[0]; b = d[d.rep > 0]
    for tag, col, dx in [("E1", RE, -.15), ("OE", BL, .15)]:
        v = p[f"{tag}_c_a"]; lo, hi = b[f"{tag}_c_a"].quantile([.025, .975])
        ax.errorbar(i + dx, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="o", ms=3.5, color=col, lw=.9, capsize=1.5,
                    label=("E1 diff+OLS" if tag == "E1" else "output error") if i == 0 else None)
ax.axhline(1, color=GR, ls="--", lw=.8); ax.axhline(0, color=GR, lw=.5)
ax.set_xticks(range(len(rooms))); ax.set_xticklabels(rooms, rotation=50, ha="right", fontsize=6.3)
ax.set_ylabel("emission scale $c_a$"); ax.set_title("Rooms of known volume", fontsize=7.5); ax.legend(fontsize=5.8, loc="upper right")
# d: Aalto time trace, one day
x, N, Z, seg, dt, meta = OE.build("Aalto")
ns = {"__file__": "37_airflow_validation.py"}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "r", "exec"), ns)
dd = ns["prepare"](ns["aalto"](), "Aalto", "p02")
p0 = O[(O.name == "Aalto") & (O.rep == 0)].iloc[0]
segs, cnt = np.unique(seg, return_counts=True)
# pick the longest segment with at least 3 different head counts
best = max(segs, key=lambda s: (len(np.unique(N[seg == s])) >= 3) * (seg == s).sum())
m = np.flatnonzero(seg == best)
Xm, NN, ZZ, M = OE.segments_matrix(x[m], N[m], Z[m], np.zeros(len(m), int))
sim_oe = OE.sim([p0.OE_a, p0.OE_lam0, p0["OE_Q/V"]], Xm, NN, ZZ, M, dt, True)[0]
sim_e1 = OE.sim([p0.E1_a, p0.E1_lam0, p0["E1_Q/V"]], Xm, NN, ZZ, M, dt, True)[0]
t = dd.index[m]; hrs = (t - t[0]).total_seconds() / 3600
ax = fig.add_subplot(gs[1, :]); lab(ax, "d", x=-0.05)
ax.plot(hrs, x[m], color=K, lw=.9, label="observed excess")
ax.plot(hrs, sim_oe, color=BL, lw=1.1, label="output-error fit (simulated from the start)")
ax.plot(hrs, sim_e1, color=RE, lw=1.1, ls="--", label="E1 parameters, simulated")
ax.set_ylabel("excess CO$_2$ (ppm)"); ax.legend(fontsize=6, ncol=1, loc="upper right"); ax.set_ylim(-20, 720); ax.set_xlim(hrs[0], hrs[-1])
ax.text(0, 1.04, f"Aalto, {t[0]:%d %b %Y}: one contiguous segment of {len(m)} min, parameters fitted on all days", transform=ax.transAxes, fontsize=7.5); ax.tick_params(labelbottom=False)
ax2 = fig.add_subplot(gs[2, :], sharex=ax)
ax2.step(hrs, N[m], where="post", color=VE, lw=1); ax2.set_ylabel("occupants", fontsize=6); ax2.tick_params(labelbottom=False)
ax3 = fig.add_subplot(gs[3, :], sharex=ax)
ax3.plot(hrs, dd.Q.values[m] / 3.6, color=PU, lw=1); ax3.set_ylabel("airflow\n(L s$^{-1}$)", fontsize=6); ax3.set_xlabel("hours from segment start")
save(fig, "v6_fig_estimators")
print("trace segment", t[0], len(m), "N levels", np.unique(N[m]))

# =========================================================================== Figure: omission effect
W = pd.read_csv(R + "sim_sweep.csv"); W["omit"] = W.E1_lamD_noN - W.E1_lamD
MF = pd.read_csv(R + "meta_feedback.csv"); ME = pd.read_csv(R + "meta_feedback_extra.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.15), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.38))
ax = axs[0]; lab(ax, "a")
pol = [("closed", "demand control", RE), ("occupancy", "occupancy schedule", OR), ("open_c", "independent (duty of DCV)", BL), ("open_o", "independent (duty of occ.)", VE)]
for p, nm, col in pol:
    for st, mk in [(1, "o"), (5, "s"), (15, "^")]:
        d = W[(W.policy == p) & (W.step == st)]
        ax.plot(d.pcorr, d.omit, mk, ms=2.6, color=col, alpha=.55, mew=0, label=nm if st == 5 else None)
ax.axhline(0, color=GR, lw=.6)
ax.set_xlabel("partial correlation of $N$ with $xD$ given $x$"); ax.set_ylabel("$\\hat\\lambda_D$ without $N$ minus with $N$ (h$^{-1}$)")
ax.legend(fontsize=5.8, loc="lower left", markerscale=2)
ax.text(.97, .95, f"r = {np.corrcoef(W.pcorr, W.omit)[0, 1]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
ax = axs[1]; lab(ax, "b", x=-0.32)
rows = [(r.room.replace("office", "Office"), r.logratio, r.se_logratio, BL if r.room.startswith("office") else VE) for r in MF.itertuples()]
y = 0; ticks = []; labels = []
for name, lr, se, col in rows:
    lo, hi = np.exp(lr - 1.96 * se), np.exp(lr + 1.96 * se)
    ax.plot([max(lo, 0.02), min(hi, 5)], [y, y], color=col, lw=.9); ax.plot(np.exp(lr), y, "s", color=col, ms=3.5)
    ticks.append(y); labels.append(name); y -= 1
y -= .5
for grp, nm, col in [("Aalborg offices", "Offices (6)", BL), ("SDU rooms", "SDU (3)", VE), ("all nine", "All nine (exploratory)", K)]:
    g = ME[ME.group == grp].iloc[0]
    ax.plot([g.pi_lo, g.pi_hi], [y, y], color=col, lw=3, alpha=.25, solid_capstyle="butt")
    ax.plot([g.dl_lo, g.dl_hi], [y, y], color=col, lw=1.4); ax.plot(g.ratio, y, "D", color=col, ms=5)
    ticks.append(y); labels.append(f"{nm}: {g.ratio:.2f}"); y -= 1
ax.axvline(1, color=GR, ls="--", lw=.8); ax.set_xscale("log"); ax.set_xlim(.02, 5)
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=6.3)
ax.set_xlabel("damper effect without / with head count (log scale)")

save(fig, "v6_fig_feedback")

# =========================================================================== Figure: transfer with IAAFT (cross-school)
P = pd.read_csv(R + "confirm_forecast_preds.csv.gz", usecols=["room", "t", "y", "last", "p", "h", "tag", "world", "model", "seed"])
P = P[(P.tag == "world") & P.world.isin(["real", "phase", "iaaft"]) & P.h.isin([3, 12])]
P["school"] = P.room.str[:2]; P["day"] = P.room + P.t.str[:10]
rng = np.random.default_rng(1); B = 1000; out = []
for (model, school, h), d in P.groupby(["model", "school", "h"]):
    days = d.day.unique(); di = {k: i for i, k in enumerate(days)}
    def agg(z):
        idx = z.day.map(di).values; return np.bincount(idx, (z.y - z.p).values ** 2, len(days)), np.bincount(idx, (z.y - z["last"]).values ** 2, len(days))
    r_se, se0 = agg(d[d.world == "real"])
    for w in ["phase", "iaaft"]:
        dw = d[d.world == w]; seeds = sorted(dw.seed.unique()); wse = {s: agg(dw[dw.seed == s])[0] for s in seeds}
        obs = np.mean([(wse[s].sum() - r_se.sum()) / se0.sum() for s in seeds]); bs = []
        for _ in range(B):
            k = rng.integers(0, len(days), len(days)); s = seeds[rng.integers(len(seeds))]
            bs.append((wse[s][k].sum() - r_se[k].sum()) / se0[k].sum())
        out.append(dict(model=model, school=school, minutes=h * 5, world=w, diff=obs, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
T = pd.DataFrame(out); T.to_csv(R + "real_minus_surrogate_by_school.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.2), sharey=False, gridspec_kw=dict(wspace=.42))
for ax, model, nm, L in zip(axs, ["ridge", "hgb", "gru"], ["Linear (ridge)", "Gradient-boosted trees", "GRU network"], "abc"):
    lab(ax, L); xs = 0
    for school, sname in [("VA", "VF$\\to$VA"), ("VF", "VA$\\to$VF")]:
        for mi in [15, 60]:
            for w, col, dx, mk in [("phase", OR, -.12, "o"), ("iaaft", PU, .12, "s")]:
                r = T[(T.model == model) & (T.school == school) & (T.minutes == mi) & (T.world == w)].iloc[0]
                ax.errorbar(xs + dx, r["diff"], yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt=mk, ms=3.5, color=col, lw=.9, capsize=1.5,
                            label=("real minus phase-randomised" if w == "phase" else "real minus IAAFT") if xs == 0 else None)
            xs += 1
    ax.axhspan(-.02, .02, color=GR, alpha=.15, lw=0); ax.axhline(0, color=GR, lw=.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["VF→VA\n15 min", "VF→VA\n60 min", "VA→VF\n15 min", "VA→VF\n60 min"], fontsize=6)
    ax.set_title(nm, fontsize=7.5)
    if model == "ridge": ax.set_ylabel("skill: real minus surrogate training"); ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2)
save(fig, "v6_fig_transfer")
print(T.round(3).to_string(index=False))
