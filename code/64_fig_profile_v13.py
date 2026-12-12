"""Redraws Supplementary Fig. S4 (profile of the trajectory error over the emission scale) from results/ident_v13_profile.csv,
without refitting (the fits are in 62_physval_v13.py). Output: figures/v13_fig_profile.pdf/png"""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
Pf = pd.read_csv("../results/ident_v13_profile.csv")
cols = {"Aalto": "#000000", "ROBOD 3": "#0072B2", "ROBOD 4": "#56B4E9", "ROBOD 5": "#009E73", "SDU 1": "#D55E00", "SDU 2": "#E69F00", "SDU 3": "#CC79A7"}
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for nme in cols:
    g = Pf[Pf.room == nme]; ax.plot(g.c_a, 100 * (g.rmse / g.rmse.min() - 1), color=cols[nme], lw=1.2, label=nme)
ax.axhline(1, color="#7f7f7f", lw=.6, ls="--"); ax.axvline(1, color="#7f7f7f", lw=.5, ls=":"); ax.set_ylim(0, 70); ax.set_xlim(0, 2)
ax.set_xlabel("emission scale $c_a$ held fixed"); ax.set_ylabel("increase in trajectory RMSE (%)"); ax.legend(fontsize=8.5, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig("../figures/v13_fig_profile.pdf"); fig.savefig("../figures/v13_fig_profile.png", dpi=220)
