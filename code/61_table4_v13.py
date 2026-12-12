"""POST HOC (v13): the cross-school rows of the main forecasting table and the transfer figure rebuilt from the
30-realisation repetition (results/seeds_v13_summary.csv, script 59). The external transfers (UPC, Aalborg) keep the
planned three realisations and are copied unchanged from tables/T_forecast_v6.tex. The planned cross-school rows
(five realisations; two for the GRU on IAAFT; one GRU training seed) are kept as Supplementary Table S22.
Outputs: manuscript/final/tables/T_forecast_v13.tex, supp_tables/S22.tex, figures/v13_fig_transfer.(pdf|png)"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
OR, GR, PU = "#E69F00", "#7f7f7f", "#CC79A7"
TD = "../manuscript/final/tables/"; SD = "../manuscript/final/supp_tables/"
f3 = lambda v: ("$-$" if v < -0.0005 else "") + f"{abs(v):.3f}"
ci = lambda a, b: f"[{f3(a)}, {f3(b)}]"
T = pd.read_csv("../results/seeds_v13_summary.csv"); T = T[T.minutes.isin([15, 60])]
old = open(TD + "T_forecast_v6.tex", encoding="utf-8").read().split("\n")
i_ext = next(i for i, l in enumerate(old) if l.startswith("12 rooms$\\to$UPC"))
nm = dict(ridge="Ridge", hgb="Trees", gru="GRU"); rows = old[:2]
for test, lab_ in [("VA", "VF$\\to$VA"), ("VF", "VA$\\to$VF")]:
    first = True
    for m in ["ridge", "hgb", "gru"]:
        for h in (15, 60):
            g = T[(T.test == test) & (T.model == m) & (T.minutes == h)].set_index("surrogate"); p, i = g.loc["phase"], g.loc["iaaft"]
            rows.append(f"{lab_ if first else ''} & {nm[m]} & {h} & {f3(p.skill_real)} & {f3(p.skill_surrogate)} & {f3(p.contrast)} {ci(p.lo, p.hi)} & {f3(i.skill_surrogate)} & {f3(i.contrast)} {ci(i.lo, i.hi)}\\\\"); first = False
    rows.append("\\hline")
open(TD + "T_forecast_v13.tex", "w", encoding="utf-8").write("\n".join(rows + old[i_ext:]))
open(SD + "S22.tex", "w", encoding="utf-8").write("\n".join(old[:i_ext - 1] + ["\\hline\\end{tabular}"]) + "\n")

fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.2), sharey=False, gridspec_kw=dict(wspace=.42))
for ax, model, name, L in zip(axs, ["ridge", "hgb", "gru"], ["Linear (ridge)", "Gradient-boosted trees", "GRU network"], "abc"):
    ax.text(-0.14, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom"); xs = 0
    for school in ("VA", "VF"):
        for mi in (15, 60):
            for w, col, dx, mk in [("phase", OR, -.12, "o"), ("iaaft", PU, .12, "s")]:
                r = T[(T.model == model) & (T.test == school) & (T.minutes == mi) & (T.surrogate == w)].iloc[0]
                ax.errorbar(xs + dx, r.contrast, yerr=[[r.contrast - r.lo], [r.hi - r.contrast]], fmt=mk, ms=3.5, color=col, lw=.9, capsize=1.5,
                            label=("real minus phase-randomised" if w == "phase" else "real minus IAAFT") if xs == 0 else None)
            xs += 1
    ax.axhspan(-.02, .02, color=GR, alpha=.15, lw=0); ax.axhline(0, color=GR, lw=.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["VF→VA\n15 min", "VF→VA\n60 min", "VA→VF\n15 min", "VA→VF\n60 min"], fontsize=6)
    ax.set_title(name, fontsize=7.5)
    if model == "ridge": ax.set_ylabel("skill: real minus surrogate training"); ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2)
fig.savefig("../figures/v13_fig_transfer.pdf"); fig.savefig("../figures/v13_fig_transfer.png", dpi=220)
print(open(TD + "T_forecast_v13.tex", encoding="utf-8").read()); print(open(SD + "S22.tex", encoding="utf-8").read())
