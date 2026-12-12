"""v6 study-design figure (six datasets, three research questions), derived from 33_paper_figures.py.
Original docstring: New main figures for the full manuscript: study design and data overview; per-room forest; feedback bias with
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
DS = {"Castellón": BL, "UPC": OR, "Aalborg": RE, "SDU": VE, "ROBOD": PU, "Aalto": K}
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
ns2 = {"__file__": "37_airflow_validation.py"}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "r", "exec"), ns2)
ROB = {r: ns2["robod"](r) for r in (3, 4, 5)}; AAL = ns2["aalto"]()
fig = plt.figure(figsize=(6.5, 5.0)); gsp = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=.5, wspace=.8)
# b: coverage timelines
ax = fig.add_subplot(gsp[0, :]); y = 0; ticks = []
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
ticks.append(("Aalborg\n6 offices", y - 3.5)); y += 2
for r, x in ROB.items():
    d = x[["C", "N"]].notna().all(axis=1).resample("1D").mean(); ok = d[d > .5].index
    ax.plot(ok, np.full(len(ok), y), "|", color=PU, ms=3); y += 1
ticks.append(("ROBOD\n3 rooms", y - 2.5)); y += 2
d = AAL[["C", "N"]].notna().all(axis=1).resample("1D").mean(); ok = d[d > .5].index
ax.plot(ok, np.full(len(ok), y), "|", color=K, ms=5); ticks.append(("Aalto\n1 room", y)); y += 1
ax.text(pd.Timestamp("2018-03-15"), y + 1, "SDU: 44 anonymised days (2018–2019)", color=VE, fontsize=6.3)
ax.set_yticks([t[1] for t in ticks]); ax.set_yticklabels([t[0] for t in ticks], fontsize=6.3); ax.set_xlim(pd.Timestamp("2018-01-01"), pd.Timestamp("2025-12-31"))
ax.set_xlabel("date (days with ≥50% valid records; UPC: session start)"); lab(ax, "a", -0.06)
# c: CO2 distributions; d: occupancy; e: sampling/coverage table-like bars
ax = fig.add_subplot(gsp[1, 0])
vals = [pd.concat([x.co2 for x in G.values()]).dropna().values, E.co2.dropna().values, pd.concat([x.co2 for x in A.values()]).dropna().values,
        pd.concat([v.C for v in SDU.values()]).dropna().values, pd.concat([x.C for x in ROB.values()]).dropna().values, AAL.C.dropna().values]
bp = ax.boxplot(vals, whis=(1, 99), showfliers=False, widths=.6, patch_artist=True)
for p, c in zip(bp["boxes"], DS.values()): p.set_facecolor(c + "44"); p.set_edgecolor(c)
for m in bp["medians"]: m.set_color(K)
ax.set_xticklabels(DS.keys(), fontsize=6, rotation=35, ha="right"); ax.set_ylabel("CO$_2$ (ppm)"); lab(ax, "b", -0.45)
ax = fig.add_subplot(gsp[1, 1])
occ = [np.concatenate([np.repeat(meta().pupils.values, 1)]), E.Occupancy.dropna().values, pd.concat([x.N for x in A.values()]).dropna().values,
       pd.concat([v.N for v in SDU.values()]).dropna().values, pd.concat([x.N for x in ROB.values()]).dropna().values, AAL.N.dropna().values]
bp = ax.boxplot([o[o > 0] for o in occ], whis=(1, 99), showfliers=False, widths=.6, patch_artist=True)
for p, c in zip(bp["boxes"], DS.values()): p.set_facecolor(c + "44"); p.set_edgecolor(c)
for m in bp["medians"]: m.set_color(K)
ax.set_yscale("log"); ax.set_xticklabels(DS.keys(), fontsize=6, rotation=35, ha="right"); ax.set_ylabel("occupants (when > 0)"); lab(ax, "c", -0.45)
ax = fig.add_subplot(gsp[1, 2])
n = [sum(x.co2.notna().sum() for x in G.values()), E.co2.notna().sum(), sum(x.co2.notna().sum() for x in A.values()), sum(len(v) for v in SDU.values()), sum(int(x.C.notna().sum()) for x in ROB.values()), int(AAL.C.notna().sum())]
ax.barh(range(6), n, color=[c + "88" for c in DS.values()], edgecolor=list(DS.values())); ax.set_xscale("log")
ax.set_yticks(range(6)); ax.set_yticklabels(DS.keys(), fontsize=6.3); ax.invert_yaxis(); ax.set_xlabel("valid CO$_2$ records used")
for i, v in enumerate(n): ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=6)
ax.set_xlim(1e3, 2e7); lab(ax, "d", -0.45)
save(fig, "v6_fig1_design")
print(n)
