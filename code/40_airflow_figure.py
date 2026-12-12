"""Figure: validation against measured airflow (Aalto, ROBOD)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
K, BL, OR, VE, RE, GR = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
ns = {"__file__": __file__}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "m", "exec"), ns)
d = ns["prepare"](ns["aalto"](), "Aalto", "p02"); V = ns["VOL"]["Aalto"]; g = ns["G"]["Aalto"]
keep = np.zeros(len(d), bool); N = d.N.values; Q = d.Q.values; t = d.index
for i in range(len(d)):
    if Q[i] <= 50 or N[i] < 1: continue
    tau = min(90.0, 3 * 60 * V / Q[i]); j = np.searchsorted(t, t[i] - pd.Timedelta(minutes=tau))
    if j < i and (N[j:i + 1] == N[i]).all() and (np.abs(Q[j:i + 1] / Q[i] - 1) <= .1).all() and (t[i] - t[j]).total_seconds() / 60 >= tau - 1: keep[i] = True
q = d[keep]; pred = 3.6e6 * g * q.N / q.Q
OF = pd.read_csv("../results/observed_fraction.csv"); AV = pd.read_csv("../results/airflow_validation.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.33), gridspec_kw=dict(wspace=.42))
ax = axs[0]; sc = ax.scatter(pred, q.x, c=q.N, s=6, cmap="viridis", alpha=.7)
phi = OF[(OF.room == "Aalto") & (OF.baseline == "p02")].iloc[0]
mx = max(pred.max(), q.x.max()) * 1.05; xx = np.linspace(0, mx, 10)
ax.plot(xx, xx, color=GR, ls="--", lw=.8, label="well-mixed prediction"); ax.plot(xx, phi.phi * xx, color=K, lw=1, label=f"fit: slope {phi.phi:.2f} [{phi.lo:.2f}, {phi.hi:.2f}]")
ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_xlabel("predicted steady excess $3.6\\times10^6 gN/Q$ (ppm)"); ax.set_ylabel("observed excess (ppm)")
cb = fig.colorbar(sc, ax=ax, fraction=.045, pad=.02); cb.set_label("occupants", fontsize=6.5); cb.ax.tick_params(labelsize=6)
ax.legend(fontsize=6.2, loc="upper left"); ax.set_title(f"Aalto, quasi-steady slots (n={len(q)})", fontsize=7.5)
ax.text(-0.2, 1.05, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
ax = axs[1]; r = AV[AV.room == "Aalto"].iloc[0]
import ast
def ci(v): return ast.literal_eval(v) if isinstance(v, str) else v
items = [("emission term\n$a/a_{phys}$", r.c_a, ci(r.c_a_ci), K), ("$k$, with\nhead count", r.k, ci(r.k_ci), BL), ("$k$, without\nhead count", r.k_noN, ci(r.k_noN_ci), RE)]
for i, (lab, v, c, col) in enumerate(items):
    ax.bar(i, v, color=col + "55", edgecolor=col, width=.6); ax.errorbar(i, v, yerr=[[v - c[0]], [c[1] - v]], color=col, capsize=2, lw=1)
    ax.text(i, c[1] + .03, f"{v:.2f}", ha="center", fontsize=6.5)
ax.axhline(1, color=VE, ls="--", lw=.9); ax.text(2.45, 1.02, "physical value", color=VE, fontsize=6.3, ha="right", va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels([i[0] for i in items], fontsize=6.4); ax.set_ylim(0, 1.2); ax.set_ylabel("estimate / physical value")
ax.set_title("Aalto, original planned E1 analysis", fontsize=7.5)
ax.text(-0.2, 1.05, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig("../figures/paper_fig_airflow.pdf"); fig.savefig("../figures/paper_fig_airflow.png", dpi=220)
print("airflow figure written")
