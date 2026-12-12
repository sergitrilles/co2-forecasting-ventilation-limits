"""New main figures for the full manuscript: study design and data overview; per-room forest; feedback bias with
meta-analysis; scale versus airflow. Inputs: raw data loaders and results/ files."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from prep import grid, meta
from ext import load_ext
from aal import load_aal

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
K, BL, SB, OR, VE, RE, PU, GR = "#000000", "#0072B2", "#56B4E9", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7f7f7f"
DS = {"Castellón": BL, "UPC": OR, "Aalborg": RE, "SDU": VE}
R = "../results/"


def lab(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def save(fig, name):
    fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=220); plt.close(fig)


# ===================================================================== Figure: study design and data
G = grid(); E, _ = load_ext(); A = load_aal()
import importlib.util
src = open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0]; ns = {"__file__": __file__}; exec(compile(src, "s", "exec"), ns)
SDU = {r: ns["room_frame"](r) for r in (1, 2, 3)}
fig = plt.figure(figsize=(6.5, 6.72)); gsp = fig.add_gridspec(3, 3, height_ratios=[1.1, .9, 1], hspace=.62, wspace=.8)
ax = fig.add_subplot(gsp[0, :]); ax.set_xlim(0, 100); ax.set_ylim(-6, 30); ax.axis("off"); lab(ax, "a", -0.02, 1.0)
def box(x, y, w, h, txt, col, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col + "22", ec=col, lw=.8)); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
box(0, 17, 23, 11, "Castellón (training)\n12 classrooms, 2 schools\n5 min, May–Jun 2021\ntimetables, class sizes", BL)
box(0, 1, 23, 12, "External test data\nUPC: 53 sessions, 14 institutions\nAalborg: 6 DCV offices\nSDU: 3 DCV rooms, known volume", OR)
box(28, 17, 35, 11, "Forecasting audit\ntrain on real rooms or on phase-randomised\nsurrogates; ridge, trees, GRU;\nskill over persistence, 5–120 min", PU)
box(28, 1, 35, 12, "Identifiability\nmass balance with / without head count;\ndamper and window terms; closed-loop\nsimulation; rooms of known volume", VE)
box(68, 17, 32, 11, "Q1  What does forecast accuracy\nreflect, and does it transfer?", K)
box(68, 1, 32, 12, "Q2  What can be inferred about\nventilation: order, bias, scale?", K)
for y0 in (22.5, 7):
    ax.annotate("", xy=(27.3, y0), xytext=(23.8, y0), arrowprops=dict(arrowstyle="->", lw=.8)); ax.annotate("", xy=(67.3, y0), xytext=(63.8, y0), arrowprops=dict(arrowstyle="->", lw=.8))
ax.text(50, -4.8, "Each dataset analysed under a protocol fixed before modelling; post hoc analyses are labelled as such.", ha="center", fontsize=6.3, style="italic", color=GR)
# b: coverage timelines
ax = fig.add_subplot(gsp[1, :]); y = 0; ticks = []
for r, x in sorted(G.items()):
    d = x.co2.notna().resample("1D").mean(); ok = d[d > .5].index
    ax.plot(ok.tz_localize(None), np.full(len(ok), y), "|", color=BL, ms=3); y += 1
ticks.append(("Castellón\n12 rooms", 5.5)); y += 1; y0 = y
for mid, g in E.groupby("Measure_ID"):
    ax.plot([g.Datetime.min()], [y], "|", color=OR, ms=3)
ax.plot(E.groupby("Measure_ID").Datetime.min(), np.full(E.Measure_ID.nunique(), y), "|", color=OR, ms=5); ticks.append(("UPC\n53 sessions", y)); y += 2
for r, x in A.items():
    d = x[["co2", "N"]].notna().all(axis=1).resample("1D").mean(); ok = d[d > .5].index
    ax.plot(ok.tz_localize(None), np.full(len(ok), y), "|", color=RE, ms=3); y += 1
ticks.append(("Aalborg\n6 offices", y - 3.5))
ax.text(pd.Timestamp("2018-03-15"), y + 1, "SDU: 44 anonymised days (2018–2019)", color=VE, fontsize=6.3)
ax.set_yticks([t[1] for t in ticks]); ax.set_yticklabels([t[0] for t in ticks], fontsize=6.3); ax.set_xlim(pd.Timestamp("2018-01-01"), pd.Timestamp("2024-01-31"))
ax.set_xlabel("date (days with ≥50% valid records; UPC: session start)"); lab(ax, "b", -0.06)
# c: CO2 distributions; d: occupancy; e: sampling/coverage table-like bars
ax = fig.add_subplot(gsp[2, 0])
vals = [pd.concat([x.co2 for x in G.values()]).dropna().values, E.co2.dropna().values, pd.concat([x.co2 for x in A.values()]).dropna().values,
        pd.concat([v.C for v in SDU.values()]).dropna().values]
bp = ax.boxplot(vals, whis=(1, 99), showfliers=False, widths=.6, patch_artist=True)
for p, c in zip(bp["boxes"], DS.values()): p.set_facecolor(c + "44"); p.set_edgecolor(c)
for m in bp["medians"]: m.set_color(K)
ax.set_xticklabels(DS.keys(), fontsize=6.3, rotation=20); ax.set_ylabel("CO$_2$ (ppm)"); lab(ax, "c", -0.45)
ax = fig.add_subplot(gsp[2, 1])
occ = [np.concatenate([np.repeat(meta().pupils.values, 1)]), E.Occupancy.dropna().values, pd.concat([x.N for x in A.values()]).dropna().values,
       pd.concat([v.N for v in SDU.values()]).dropna().values]
bp = ax.boxplot([o[o > 0] for o in occ], whis=(1, 99), showfliers=False, widths=.6, patch_artist=True)
for p, c in zip(bp["boxes"], DS.values()): p.set_facecolor(c + "44"); p.set_edgecolor(c)
for m in bp["medians"]: m.set_color(K)
ax.set_yscale("log"); ax.set_xticklabels(DS.keys(), fontsize=6.3, rotation=20); ax.set_ylabel("occupants (when > 0)"); lab(ax, "d", -0.45)
ax = fig.add_subplot(gsp[2, 2])
n = [sum(x.co2.notna().sum() for x in G.values()), E.co2.notna().sum(), sum(x.co2.notna().sum() for x in A.values()), sum(len(v) for v in SDU.values())]
ax.barh(range(4), n, color=[c + "88" for c in DS.values()], edgecolor=list(DS.values())); ax.set_xscale("log")
ax.set_yticks(range(4)); ax.set_yticklabels(DS.keys(), fontsize=6.3); ax.invert_yaxis(); ax.set_xlabel("valid CO$_2$ records used")
for i, v in enumerate(n): ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=6)
ax.set_xlim(1e3, 5e6); lab(ax, "e", -0.45)
save(fig, "paper_fig1_design")

# ===================================================================== Figure: per-room forest (forecasting)
F = pd.read_csv(R + "room_forest.csv"); F = F[F.h == 60]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.7), sharey=True, gridspec_kw=dict(wspace=.14))
order = [f"VA_0{i}" for i in range(1, 7)] + [f"VF_0{i}" for i in range(1, 7)]
for ax, (m, title) in zip(axs, [("ridge", "linear (ridge)"), ("hgb", "gradient-boosted trees"), ("gru", "recurrent network")]):
    q = F[F.model == m].set_index("room").reindex(order)
    yy = np.arange(len(order)); col = [BL if r.startswith("VA") else RE for r in order]
    for i, r in enumerate(order):
        ax.errorbar(q.loc[r, "diff"], i, xerr=[[q.loc[r, "diff"] - q.loc[r, "lo"]], [q.loc[r, "hi"] - q.loc[r, "diff"]]], fmt="o", ms=3.5, color=col[i], capsize=1.5, lw=.9)
    ax.axvline(0, color=GR, lw=.6, ls=":"); ax.axvspan(-.02, .02, color=GR, alpha=.12, lw=0); ax.axhline(5.5, color=GR, lw=.5)
    ax.set_title(title, fontsize=7.5); ax.set_xlabel("real − phase skill, 60 min"); ax.set_xlim(-0.9 if m == "hgb" else -0.25, 0.2)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order, fontsize=6.5); axs[0].invert_yaxis()
axs[0].text(-0.24, 2.5, "tested in VA\n(trained on VF)", color=BL, fontsize=6.2, va="center"); axs[0].text(-0.24, 8.5, "tested in VF\n(trained on VA)", color=RE, fontsize=6.2, va="center")
lab(axs[0], "a", -0.3); lab(axs[1], "b", -0.08); lab(axs[2], "c", -0.08)
save(fig, "paper_fig_forest")

# ===================================================================== Figure: feedback bias (simulation + meta-analysis)
S = pd.read_csv(R + "sim_closed_loop.csv"); M = pd.read_csv(R + "meta_feedback.csv")
meta_line = open(R + "meta_feedback.txt").read().strip(); mv = dict(kv.split("=") for kv in meta_line.split(";"))
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.26), gridspec_kw=dict(wspace=.45, width_ratios=[1, 1.35]))
ax = axs[0]; pol = [("closed", "demand control\n(CO$_2$ set-point)"), ("occupancy", "occupancy\nschedule"), ("open", "independent\nschedule")]
for i, (p, nm) in enumerate(pol):
    q = S[S.policy == p]
    ax.plot(np.full(len(q), i - .15) + np.random.default_rng(i).normal(0, .03, len(q)), q.lamD, "o", ms=2.5, color=K, alpha=.6)
    ax.plot(np.full(len(q), i + .15) + np.random.default_rng(i + 9).normal(0, .03, len(q)), q.lamD_noN, "o", ms=2.5, color=RE, alpha=.6, mfc="none")
ax.axhline(3.0, color=VE, lw=.9, ls="--"); ax.text(2.45, 3.08, "true $\\lambda_D$", color=VE, fontsize=6.3, ha="right")
ax.axhline(0, color=GR, lw=.6, ls=":"); ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in pol], fontsize=6.4)
ax.plot([], [], "o", color=K, ms=3, label="with head count"); ax.plot([], [], "o", color=RE, mfc="none", ms=3, label="without head count")
ax.set_ylabel("estimated damper effect $\\lambda_D$ (h$^{-1}$)"); ax.legend(fontsize=6.3, loc="lower left"); ax.set_title("simulation, 30 replicates per policy", fontsize=7.5); lab(ax, "a", -0.2)
ax = axs[1]; M = M.reset_index(drop=True); yy = np.arange(len(M))
lo = M.logratio - 1.96 * M.se_logratio; hi = M.logratio + 1.96 * M.se_logratio
for i, r in M.iterrows():
    c = RE if r.room.startswith("office") else VE
    ax.errorbar(np.exp(r.logratio), i, xerr=[[np.exp(r.logratio) - np.exp(max(lo[i], -6))], [np.exp(min(hi[i], 2)) - np.exp(r.logratio)]], fmt="s", ms=3 + 6 * (r.weight_re if pd.notna(r.weight_re) else 0), color=c, capsize=1.5, lw=.9)
pr, plo, phi = float(mv["pooled_ratio"]), float(mv["lo"]), float(mv["hi"]); yd = len(M) + .8
ax.fill([plo, pr, phi, pr], [yd, yd - .35, yd, yd + .35], color=K)
ax.axvline(1, color=GR, lw=.6, ls=":"); ax.set_xscale("log"); ax.set_xlim(.05, 3)
ax.set_yticks(list(yy) + [yd]); ax.set_yticklabels(list(M.room) + [f"pooled (random effects)\nI$^2$={mv['I2']}%"], fontsize=6.5); ax.invert_yaxis()
ax.set_xlabel("$\\lambda_D$ without head count / $\\lambda_D$ with head count"); ax.set_title("nine demand-controlled rooms", fontsize=7.5)
ax.text(1.15, yd, f"{pr:.2f} [{plo:.2f}, {phi:.2f}]", fontsize=6.3, va="center"); lab(ax, "b", -0.3)
save(fig, "paper_fig_feedback")

# ===================================================================== Figure: scale versus airflow
SD = pd.read_csv(R + "sdu_magnitude.csv"); SV = pd.read_csv(R + "sdu_magnitude_sensitivity.csv"); DG = pd.read_csv(R + "sdu_diagnostic.csv")
CS = pd.read_csv(R + "ext_sensor_coscaling.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.3), gridspec_kw=dict(wspace=.45))
ax = axs[0]
for room, col in zip((1, 2, 3), (K, BL, OR)):
    vals = [SD[SD.room == room].g_implied_mLs.iloc[0]] + list(SV[SV.room == room].g_implied_mLs) + list(DG[(DG.room == room) & (DG.g_implied_mLs > 0)].g_implied_mLs)
    ax.plot(np.full(len(vals), room) + np.random.default_rng(room).normal(0, .05, len(vals)), vals, "o", ms=2.8, color=col, alpha=.7)
    ax.plot(room, SD[SD.room == room].g_implied_mLs.iloc[0], "D", ms=5, color=col)
ax.axhspan(3.1, 6.0, color=VE, alpha=.2, lw=0); ax.text(0.55, 4.3, "physiological range", fontsize=6.3, va="center")
ax.set_yscale("log"); ax.set_ylim(.1, 10); ax.set_xlim(.4, 3.5); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["lecture\n461 m$^3$", "study\n419 m$^3$", "study\n419 m$^3$"], fontsize=6.5)
ax.set_ylabel("implied CO$_2$ emission per person (mL s$^{-1}$)"); ax.set_title("SDU: known volume and head count", fontsize=7.5); lab(ax, "a", -0.25)
ax = axs[1]; ax.plot(CS.la, CS.ll, "o", ms=3, color=OR, alpha=.7)
lim = [-2, 2]; ax.plot(lim, lim, color=GR, lw=.7, ls="--"); ax.axhline(0, color=GR, lw=.4); ax.axvline(0, color=GR, lw=.4)
b = np.polyfit(CS.la, CS.ll, 1); xx = np.linspace(-2, 2, 10); ax.plot(xx, np.polyval(b, xx), color=K, lw=1)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("log ratio of fitted emission term $a$")
ax.set_ylabel("log ratio of fitted air-change rate $\\lambda$"); ax.set_title(f"UPC: two sensors, same room ({len(CS)} pairs)", fontsize=7.5)
ax.text(-1.9, 1.6, f"slope {b[0]:.2f}; Spearman 0.82\ndashed: equal rescaling", fontsize=6.3); lab(ax, "b", -0.2)
save(fig, "paper_fig_scale")
print("paper figures written")
