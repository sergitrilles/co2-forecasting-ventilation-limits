"""Tables and figures for manuscript v7. Inputs: results of 46 (aligned sweep), 47, 52, 53, 54.
Outputs: manuscript/final/tables/T_sim_v7.tex, T_scale_v7.tex; supp_tables/S11, S12, S15-S19; figures/v7_fig_estimators,
v7_fig_feedback; results/v7_numbers.txt (numbers quoted in the text)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib.util import spec_from_file_location, module_from_spec
import oe7
R = "../results/"; T = "../manuscript/final/tables/"; S = "../manuscript/final/supp_tables/"
f3 = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.3f}"
f2 = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.2f}"
ci3 = lambda lo, hi: f"[{f3(lo)}, {f3(hi)}]"
ci2 = lambda lo, hi: f"[{f2(lo)}, {f2(hi)}]"
num = open(R + "v7_numbers.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); num.write(s + "\n")
def w(path, rows): open(path, "w", encoding="utf-8").write("\n".join(rows))

# ------------------------------------------------------------------ simulation tables
W = pd.read_csv(R + "sim_sweep.csv"); W["omit"] = W.E1_lamD_noN - W.E1_lamD; W["sdr"] = W.sdN / W.sdxD * 100
PN = {"closed": "Demand control (\\cotwo{} set-point)", "occupancy": "Occupancy schedule", "open_c": "Independent, duty of DCV", "open_o": "Independent, duty of occupancy"}
PS = {"closed": "Demand control", "occupancy": "Occupancy schedule", "open_c": "Independent (duty as DCV)", "open_o": "Independent (duty as schedule)"}
rows = ["\\begin{tabular}{lrrrrrrl}\\hline", " & & & & \\multicolumn{3}{c}{$\\hat\\lambda_D$ (h$^{-1}$)} & \\\\", "Damper policy & Duty & $\\rho$ & $\\sigma$ ratio & E1, with $N$ & OE, with $N$ & E1, no $N$ & Difference (E1)\\\\\\hline"]
for p in PN:
    d = W[(W.policy == p) & (W.step == 5) & (W.noise == 5.0)]
    rows.append(f"{PS[p]} & {d.duty.median():.2f} & {d.pcorr.median():.2f} & {d.sdr.median():.1f} & {d.E1_lamD.median():.2f} & {d.OE_lamD.median():.2f} & "
                f"{f2(d.E1_lamD_noN.median())} & {f2(d.omit.median())} {ci2(d.omit.quantile(.05), d.omit.quantile(.95))}\\\\")
    P("sim 5min/5ppm", p, d[["duty", "pcorr", "sdr", "E1_a", "E1_lamD", "OE_a", "OE_lamD", "omit", "E1_lamD_noN"]].median().round(3).to_dict(), "omit q05/q95", round(d.omit.quantile(.05), 2), round(d.omit.quantile(.95), 2))
rows.append("\\hline\\end{tabular}"); w(T + "T_sim_v7.tex", rows)
G = W.groupby(["policy", "noise", "step"]).median(numeric_only=True).reset_index()
rows = ["\\begin{tabular}{lrrrrrrrrr}\\hline", "Policy & Noise & Step & $\\rho$ & $100\\,\\sigma_{N\\perp}/\\sigma_{xD\\perp}$ & E1 $c_a$ & E1 $\\hat\\lambda_D$ & OE $c_a$ & OE $\\hat\\lambda_D$ & Omission (E1)\\\\\\hline"]
for r in G.itertuples():
    rows.append(f"{PN[r.policy]} & {r.noise:.0f} & {r.step} & {r.pcorr:.2f} & {r.sdr:.1f} & {r.E1_a:.2f} & {f2(r.E1_lamD)} & {r.OE_a:.3f} & {f3(r.OE_lamD)} & {f2(r.omit)}\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S12.tex", rows)
P("sweep: max |FWL pred - obs|", float((W.fwl_pred - W.omit).abs().max()), "; corr(rho, omit) all", round(np.corrcoef(W.pcorr, W.omit)[0, 1], 3),
  "; by step", {int(s): round(np.corrcoef(g.pcorr, g.omit)[0, 1], 3) for s, g in W.groupby("step")})
P("sweep: E1 lamD with N under DCV by step (5 ppm)", {int(s): round(g.E1_lamD.median(), 2) for s, g in W[(W.policy == "closed") & (W.noise == 5)].groupby("step")})
P("sweep: OE ranges of cell medians: c_a", round(G.OE_a.min(), 3), round(G.OE_a.max(), 3), "lamD", round(G.OE_lamD.min(), 3), round(G.OE_lamD.max(), 3), "; by step lamD max",
  {int(s): (round(g.OE_lamD.min(), 3), round(g.OE_lamD.max(), 3)) for s, g in G.groupby("step")}, "; noise-free 1-min rmse at truth max", float(W[(W.noise == 0) & (W.step == 1)].rmse_at_truth.max()))
V6 = pd.read_csv(R + "sim_sweep_v6align.csv"); v = V6[(V6.noise == 0) & (V6.step == 1)].groupby("policy")[["OE_a", "OE_lamD", "rmse_at_truth"]].median().round(3)
P("v6 alignment (one-minute shift), noise-free 1-min:", v.to_dict())

# ------------------------------------------------------------------ scale table (1000 joint-day bootstrap)
O = pd.read_csv(R + "oe_v7_boot.csv"); O = O[O.get("error").isna()] if "error" in O else O
def est(name, col, fmt=f2):
    d = O[O.name == name]; p = d[d.rep == 0][col].iloc[0]; b = d[d.rep > 0][col]
    return f"{fmt(p)} {ci2(b.quantile(.025), b.quantile(.975))}"
rows = ["\\begin{tabular}{llllll}\\hline", "Room & Regressor & $c_a$, E1 & $c_a$, OE & coefficient, E1 & coefficient, OE\\\\\\hline"]
RM = [("Aalto", "Aalto (21.9\\,m$^3$)", "Q/V"), ("ROBOD 3", "ROBOD 3 (413\\,m$^3$)", "Q/V"), ("ROBOD 4", "ROBOD 4 (582\\,m$^3$)", "Q/V"),
      ("ROBOD 5", "ROBOD 5 (1,363\\,m$^3$)", "Q/V"), ("SDU 1", "SDU 1 (461\\,m$^3$)", "D"), ("SDU 2", "SDU 2 (419\\,m$^3$)", "D"), ("SDU 3", "SDU 3 (419\\,m$^3$)", "D")]
for nm, lab_, z in RM:
    rows.append(f"{lab_} & {'$k$ ($Q/V$)' if z == 'Q/V' else 'damper'} & {est(nm, 'E1_c_a')} & {est(nm, 'OE_c_a')} & {est(nm, 'E1_' + z)} & {est(nm, 'OE_' + z)}\\\\")
rows.append("\\hline")
for r in "ABCDEF": rows.append(f"Aalborg office {r} & damper & -- & -- & {est('AAL_' + r, 'E1_D')} & {est('AAL_' + r, 'OE_D')}\\\\")
rows.append("\\hline\\end{tabular}"); w(T + "T_scale_v7.tex", rows)
for nm in O.name.unique():
    d = O[O.name == nm]; p = d[d.rep == 0].iloc[0]; b = d[d.rep > 0]; z = "Q/V" if f"OE_Q/V" in d and pd.notna(p.get("OE_Q/V")) else "D"
    q = lambda c: (round(p[c], 3), round(b[c].quantile(.025), 3), round(b[c].quantile(.975), 3))
    P(nm, "boots", len(b), "E1_c_a", q("E1_c_a"), "OE_c_a", q("OE_c_a"), f"E1_{z}", q(f"E1_{z}"), f"OE_{z}", q(f"OE_{z}"), "OE_lam0", q("OE_lam0"), "E1_lam0", q("E1_lam0"),
      "omit E1", (round(p[f"E1_{z}_noN"] - p[f"E1_{z}"], 3), round((b[f"E1_{z}_noN"] - b[f"E1_{z}"]).quantile(.025), 3), round((b[f"E1_{z}_noN"] - b[f"E1_{z}"]).quantile(.975), 3)),
      "E1 noN", q(f"E1_{z}_noN"), "at_bound", round(b.OE_at_bound.astype(bool).mean(), 3), "not converged", round((b.OE_status <= 0).mean(), 3), "rmse OE/E1", round(p.OE_rmse, 1), round(p.E1_traj_rmse, 1))

# ------------------------------------------------------------------ S11 baseline sensitivity (v7 estimator)
BS = pd.read_csv(R + "baseline_sensitivity.csv"); BS["diff"] = BS.E1_z_noN - BS.E1_z
piv = BS.pivot(index="name", columns="delta", values="diff"); pivc = BS.pivot(index="name", columns="delta", values="OE_c_a"); pivz = BS.pivot(index="name", columns="delta", values="OE_z")
rows = ["\\begin{tabular}{l" + "r" * 7 + "}\\hline", "Room & " + " & ".join(f"{d:+d}" for d in piv.columns) + "\\\\\\hline",
        "\\multicolumn{8}{l}{\\emph{Omission difference (E1, coefficient without minus with $N$)}}\\\\"]
for nm, r in piv.iterrows(): rows.append(nm.replace("AAL_", "Aalborg ") + " & " + " & ".join(f3(v) for v in r.values) + "\\\\")
rows.append("\\multicolumn{8}{l}{\\emph{Emission scale $c_a$ (output error)}}\\\\")
for nm, r in pivc.dropna().iterrows(): rows.append(nm + " & " + " & ".join(f2(v) for v in r.values) + "\\\\")
rows.append("\\multicolumn{8}{l}{\\emph{Ventilation coefficient (output error; $k$ for Aalto and ROBOD, damper coefficient in h$^{-1}$ otherwise)}}\\\\")
for nm, r in pivz.iterrows(): rows.append(nm.replace("AAL_", "Aalborg ") + " & " + " & ".join(f2(v) for v in r.values) + "\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S11.tex", rows)
P("baseline Aalto OE c_a", pivc.loc["Aalto"].round(2).to_dict(), "k", pivz.loc["Aalto"].round(2).to_dict())
P("baseline omission sign negative within +-50:", {n: bool((r[[-50, -20, 0, 20, 50]] < 0).all()) for n, r in piv.iterrows()}, "at +100 positive:", [n for n, r in piv.iterrows() if r[100] > 0])

# ------------------------------------------------------------------ S15 leave-one-unit-out
C = pd.read_csv(R + "v7_loo_summary.csv"); MN = {"ridge": "Ridge", "hgb": "Trees", "gru": "GRU"}
rows = ["\\begin{tabular}{llrrrlllrrr}\\hline", "Design & Model & $h$ & Units & $n$ & Skill, real [95\\% CI] & Real $-$ phase & Real $-$ IAAFT & Units $>0$ & RMSE / pers. & MAE / pers.\\\\\\hline"]
for e, nm in [("upc_loio", "UPC, leave one institution out"), ("aal_looo", "Aalborg, leave one office out")]:
    first = True
    for m in ["ridge", "hgb", "gru"]:
        for r in C[(C.exp == e) & (C.model == m)].sort_values("minutes").itertuples():
            rows.append(f"{nm if first else ''} & {MN[m]} & {r.minutes} & {r.units} & {r.n:,} & {f3(r.skill_real)} {ci3(r.skill_lo, r.skill_hi)} & {f3(r.real_minus_phase)} {ci3(r.rp_lo, r.rp_hi)} & "
                        f"{f3(r.real_minus_iaaft)} {ci3(r.ri_lo, r.ri_hi)} & {r.units_positive}/{r.units} & {r.rmse:.1f} / {r.rmse_pers:.1f} & {r.mae:.1f} / {r.mae_pers:.1f}\\\\"); first = False
    rows.append("\\hline")
rows[-1] = "\\hline\\end{tabular}"; w(S + "S15.tex", rows)

# ------------------------------------------------------------------ S16 Aalto estimators, S17 files + per-file OE
A = pd.read_csv(R + "aalto_estimators_v7_summary.csv")
EN = {"E1": "E1 differences + OLS", "E2": "E2 integrated + OLS", "E3": "E3 one-step NLS", "E4": "E4 output error", "E5": "E5 output error + sensor lag"}
rows = ["\\begin{tabular}{lllllrrrr}\\hline", "Estimator & $c_a$ & $k$ & $\\lambda_0$ (h$^{-1}$) & Total removal / measured & RMSE (ppm) & $r(c_a,k)$ & $r(c_a,\\lambda_0)$ & $r(k,\\lambda_0)$\\\\\\hline"]
for r in A.itertuples():
    rows.append(f"{EN[r.est]} & {f2(r.c_a)} {ci2(r.c_a_lo, r.c_a_hi)} & {f2(r.k)} {ci2(r.k_lo, r.k_hi)} & {f2(r.lam0)} {ci2(r.lam0_lo, r.lam0_hi)} & "
                f"{f2(r.removal_ratio)} {ci2(r.removal_ratio_lo, r.removal_ratio_hi)} & {r.rmse:.1f} & {f2(r.r_a_k)} & {f2(r.r_a_lam0)} & {f2(r.r_k_lam0)}\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S16.tex", rows)
P("Aalto estimators\n" + A.round(3).to_string(index=False))
Fi = pd.read_csv(R + "aalto_files.csv"); X = pd.read_csv(R + "oe_v7_extras.csv"); XA = X[X.name == "Aalto"].set_index("variant")
FN = {"training_data_1.csv": "Training 1", "training_data_2.csv": "Training 2", "ventilation_test.csv": "Ventilation test"}
rows = ["\\begin{tabular}{lllrrrrlrrrr}\\hline", "File & Period & Head count & Hours & Mean $N$ & Mean $Q$ (L\\,s$^{-1}$) & $r(N,Q)$ & Duct \\cotwo & $c_a$ E1 & $c_a$ OE & $k$ OE & $\\lambda_0$ OE\\\\\\hline"]
HC = {"training_data_1.csv": "cameras", "training_data_2.csv": "manual", "ventilation_test.csv": "manual"}
for r in Fi.itertuples():
    x = XA.loc["file:" + r.file]
    rows.append(f"{FN[r.file]} & {r.first[:7]} to {r.last[:7]} & {HC[r.file]} & {r.hours:.0f} & {r.N_mean:.2f} & {r.Q_mean_Ls:.1f} & {f2(r.corr_N_Q)} & {'yes' if r.supply_co2 else 'no'} & "
                f"{f2(x.E1_c_a)} & {f2(x.OE_c_a)} & {f2(x['OE_Q/V'])} & {f2(x.OE_lam0)}\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S17.tex", rows)
P("Aalto variants\n" + XA[["E1_c_a", "OE_c_a", "E1_Q/V", "OE_Q/V", "E1_lam0", "OE_lam0", "OE_rmse", "E1_traj_rmse", "n"]].round(3).to_string())
L = pd.read_csv(R + "oe_v7_aalto_lodo.csv"); wt = L.n / L.n.sum(); pr = lambda c: float(np.sqrt((wt * L[c] ** 2).sum()))
P(f"Aalto leave-one-day-out: {len(L)} days; pooled RMSE held-out {pr('rmse_heldout'):.1f}, in-sample {pr('rmse_insample'):.1f}, E1 held-out {pr('rmse_e1_heldout'):.1f}, flat (initial value) {pr('rmse_flat'):.1f} ppm; "
  f"held-out c_a range {L.c_a.min():.2f}-{L.c_a.max():.2f}, k {L.k.min():.2f}-{L.k.max():.2f}, lam0 {L.lam0.min():.2f}-{L.lam0.max():.2f}; OE better than E1 on {int((L.rmse_heldout < L.rmse_e1_heldout).sum())}/{len(L)} days "
  f"({int((L[L.n >= 120].rmse_heldout < L[L.n >= 120].rmse_e1_heldout).sum())}/{int((L.n >= 120).sum())} of days with >= 2 h)")

# ------------------------------------------------------------------ S18 OE diagnostics per room
BD = pd.read_csv(R + "v7_oe_bounds.csv").set_index("name")
rows = ["\\begin{tabular}{lrrrrrrrrrrrrr}\\hline", "Room & \\multicolumn{3}{c}{OE ventilation coefficient, input shift} & \\multicolumn{3}{c}{OE $c_a$, input shift} & \\multicolumn{2}{c}{$a$ free} & $a=0$ & Any bound & Floor & RMSE OE & RMSE E1\\\\",
        " & $-1$ & 0 & $+1$ & $-1$ & 0 & $+1$ & coef. & $c_a$ & (\\% boot.) & (\\% boot.) & (\\% samples) & (ppm) & (ppm)\\\\\\hline"]
for nm in ["Aalto", "ROBOD 3", "ROBOD 4", "ROBOD 5", "SDU 1", "SDU 2", "SDU 3"] + ["AAL_" + r for r in "ABCDEF"]:
    d = O[O.name == nm]; p = d[d.rep == 0].iloc[0]; b = d[d.rep > 0]; z = "Q/V" if nm in ("Aalto",) or nm.startswith("ROBOD") else "D"
    x = X[X.name == nm].set_index("variant"); ca = lambda v: (f"{v:.3f}".replace("-", "$-$") if abs(v) < 0.05 else f2(v)) if pd.notna(v) else "--"
    rows.append(f"{nm.replace('AAL_', 'Aalborg ')} & {f2(x.loc['shift-1', 'OE_' + z])} & {f2(p['OE_' + z])} & {f2(x.loc['shift+1', 'OE_' + z])} & {ca(x.loc['shift-1', 'OE_c_a'])} & {ca(p.OE_c_a)} & {ca(x.loc['shift+1', 'OE_c_a'])} & "
                f"{f2(x.loc['a_unconstrained', 'OE_' + z])} & {ca(x.loc['a_unconstrained', 'OE_c_a'])} & {100 * BD.loc[nm, 'a_at_zero']:.1f} & {100 * b.OE_at_bound.astype(bool).mean():.1f} & {100 * BD.loc[nm, 'floor_active']:.1f} & {p.OE_rmse:.1f} & {p.E1_traj_rmse:.1f}\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S18.tex", rows)
Fd = pd.read_csv(R + "v7_surrogate_fidelity.csv")
rows = ["\\begin{tabular}{llrrrrrrrr}\\hline", "Dataset & Surrogate & Series & Median length & Spectrum error & Max $|\\Delta$ACF$|$ & KS distance & Gram difference & Skill, real coef. & Skill, surrogate coef.\\\\\\hline"]
for r in Fd.itertuples():
    rows.append(f"{r.dataset} & {r.world} & {r.series} & {r.median_len:,} & {r.spectrum_rel_err:.3f} & {r.acf_max_abs_diff:.3f} & {r.ks_marginal:.3f} & {r.gram_rel_frobenius:.3f} & {r.insample_skill_real_coef:.3f} & {r.insample_skill_surrogate_coef:.3f}\\\\")
rows.append("\\hline\\end{tabular}"); w(S + "S19.tex", rows)

# ================================================================== figures
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
K, BL, OR, VE, RE, GR, PU = "#000000", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f", "#CC79A7"
def lab(ax, s, x=-0.14, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=10.8, va="bottom")
def save(fig, name): fig.savefig(f"../figures/{name}.pdf"); fig.savefig(f"../figures/{name}.png", dpi=220); plt.close(fig)

Ss = pd.read_csv(R + "estimators_sim.csv")
fig = plt.figure(figsize=(6.5, 7.9)); gs = fig.add_gridspec(4, 3, height_ratios=[1, 0.75, 0.22, 0.22], hspace=.95, wspace=.6)
ests = ["E1 diff+OLS", "E2 integrated", "E3 exact one-step", "E4 output error", "E5 output error + sensor lag"]
ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
for j, (nz, tau, name, col) in enumerate([(0.0, 0.0, "no noise, no lag", K), (10.0, 0.0, "10 ppm noise", BL), (10.0, 5.0, "10 ppm noise, 5-min lag", RE)]):
    m = Ss[(Ss.noise == nz) & (Ss.tau_min == tau)].groupby("est").c_a.median().reindex(ests)
    ax.plot(np.arange(5) + (j - 1) * .18, m.values, "o", ms=4, color=col, label=name)
ax.axhline(1, color=GR, ls="--", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(["E1", "E2", "E3", "E4", "E5"])
ax.set_ylabel("emission scale $c_a$ (truth 1)"); ax.set_title("Simulation", fontsize=9); ax.set_ylim(0.4, 1.5); ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
for j, f in enumerate(FN):
    x = XA.loc["file:" + f]
    for i, (tag, col) in enumerate([("E1", RE), ("OE", BL)]):
        ax.plot(j + (i - .5) * .22, x[tag + "_c_a"], "o", ms=4, color=col); ax.plot(j + (i - .5) * .22, x[tag + "_Q/V"], "^", ms=4, mfc="white", color=col)
Ai = A.set_index("est")
for i, (e, col) in enumerate([("E1", RE), ("E4", BL), ("E5", VE)]):
    r = Ai.loc[e]; xx = 3 + (i - 1) * .24
    ax.errorbar(xx - .05, r.c_a, yerr=[[r.c_a - r.c_a_lo], [r.c_a_hi - r.c_a]], fmt="o", ms=4, color=col, lw=.8, capsize=1.2, label=f"{e} $c_a$")
    ax.errorbar(xx + .05, r.k, yerr=[[r.k - r.k_lo], [r.k_hi - r.k]], fmt="^", ms=4, mfc="white", color=col, lw=.8, capsize=1.2, label=f"{e} $k$")
ax.axhline(1, color=GR, ls="--", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels(["train\n1", "train\n2", "vent.\ntest", "all"], fontsize=7.6)
ax.set_ylabel("ratio to reference value"); ax.set_ylim(0.3, 1.45); ax.set_title("Measured airflow", fontsize=9)
ax.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(.5, -0.22), handletextpad=.2, columnspacing=.6)
ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
rooms = ["Aalto", "SDU 1", "SDU 2", "SDU 3", "ROBOD 3", "ROBOD 4", "ROBOD 5"]
for i, r in enumerate(rooms):
    d = O[O.name == r]; p = d[d.rep == 0].iloc[0]; b = d[d.rep > 0]
    for tag, col, dx in [("E1", RE, -.15), ("OE", BL, .15)]:
        v = p[f"{tag}_c_a"]; lo, hi = b[f"{tag}_c_a"].quantile([.025, .975])
        ax.errorbar(i + dx, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="o", ms=3.5, color=col, lw=.9, capsize=1.5, label=("E1 diff+OLS" if tag == "E1" else "output error") if i == 0 else None)
ax.axhline(1, color=GR, ls="--", lw=.8); ax.axhline(0, color=GR, lw=.5); ax.set_xticks(range(len(rooms))); ax.set_xticklabels(rooms, rotation=50, ha="right", fontsize=7.6)
ax.set_ylabel("emission scale $c_a$"); ax.set_title("Known volume", fontsize=9); ax.legend(fontsize=7.2, loc="center right")
# d: held-out day trace
spec = spec_from_file_location("oe45", "45_output_error.py"); O45 = module_from_spec(spec); spec.loader.exec_module(O45)
x, N, Z, seg, dt, meta = O45.build("Aalto"); day = meta["day"]; dd = meta["frame"]
best = max(np.unique(seg), key=lambda s: (len(np.unique(N[seg == s])) >= 3) * (seg == s).sum()); m = np.flatnonzero(seg == best); held = day[m[0]]; tr = day != held
e1 = oe7.fit_e1(x[tr], N[tr], Z[tr], seg[tr], dt, True); Xt, Nt, Zt, Dt = oe7.pad(x[tr], N[tr], Z[tr], seg[tr]); poe = oe7.fit(Xt, Nt, Zt, Dt, dt, True, np.r_[max(e1[0], 1.0), e1[1:]])
Xm, NN, ZZ, DC = oe7.pad(x[m], N[m], Z[m], np.zeros(len(m), int)); x0 = Xm[:, 0]
sim_oe = oe7.trajectory(poe, Xm, NN, ZZ, DC, dt, x0=x0)[0][0]; sim_e1 = oe7.trajectory(e1, Xm, NN, ZZ, DC, dt, x0=x0)[0][0]
t = dd.index[m]; hrs = (t - t[0]).total_seconds() / 3600; rm = lambda s: float(np.sqrt(np.mean((s - x[m]) ** 2)))
P(f"Fig d: held-out day {held}, segment {len(m)} min; RMSE OE {rm(sim_oe):.1f}, E1 {rm(sim_e1):.1f} ppm; params excluding day: c_a {poe[0] / (3.6e6 * meta['g'] / meta['V']):.2f}, k {poe[2]:.2f}, lam0 {poe[1]:.2f}")
ax = fig.add_subplot(gs[1, :]); lab(ax, "d", x=-0.05)
ax.plot(hrs, x[m], color=K, lw=.9, label="observed excess"); ax.plot(hrs, sim_oe, color=BL, lw=1.1, label=f"output error, simulated from the first value (RMSE {rm(sim_oe):.0f} ppm)")
ax.plot(hrs, sim_e1, color=RE, lw=1.1, ls="--", label=f"E1 parameters, simulated (RMSE {rm(sim_e1):.0f} ppm)")
ax.set_ylabel("excess CO$_2$ (ppm)"); ax.legend(fontsize=7.6, ncol=1, loc="upper right"); ax.set_ylim(-20, 980); ax.set_xlim(hrs[0], hrs[-1])
ax.text(0.04, 1.04, f"Aalto, {t[0]:%d %b %Y}: held-out day ({len(m)} min); parameters fitted on the other days", transform=ax.transAxes, fontsize=9); ax.tick_params(labelbottom=False)
ax2 = fig.add_subplot(gs[2, :], sharex=ax); ax2.step(hrs, N[m], where="post", color=VE, lw=1); ax2.set_ylabel("occupants", fontsize=7.2); ax2.tick_params(labelbottom=False)
ax3 = fig.add_subplot(gs[3, :], sharex=ax); ax3.plot(hrs, dd.Q.values[m] / 3.6, color=PU, lw=1); ax3.set_ylabel("airflow\n(L s$^{-1}$)", fontsize=7.2); ax3.set_xlabel("hours from segment start")
save(fig, "v7_fig_estimators")

MF = pd.read_csv(R + "meta_feedback.csv"); ME = pd.read_csv(R + "meta_feedback_extra.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.9), gridspec_kw=dict(width_ratios=[1, 1.0], wspace=.55))
ax = axs[0]; lab(ax, "a")
pol = [("closed", "demand control", RE), ("occupancy", "occupancy schedule", OR), ("open_c", "independent (duty of DCV)", BL), ("open_o", "independent (duty of occ.)", VE)]
for p, nm, col in pol:
    for st, mk in [(1, "o"), (5, "s"), (15, "^")]:
        d = W[(W.policy == p) & (W.step == st)]; ax.plot(d.pcorr, d.omit, mk, ms=3.0, color=col, alpha=.6, mfc=("none" if p.startswith("open") else col), mew=(.6 if p.startswith("open") else 0), label=nm if st == 5 else None)
for st, mk, ls in [(1, "o", "-"), (5, "s", "--"), (15, "^", ":")]:
    d = W[W.step == st]; b = np.polyfit(d.pcorr, d.omit, 1); xx = np.array([0, 1.0]); ax.plot(xx, np.polyval(b, xx), ls, color=K, lw=.7)
    ax.plot([], [], mk, ls=ls, color=K, ms=3, lw=.7, label=f"{st}-min sampling (r = {np.corrcoef(d.pcorr, d.omit)[0, 1]:.2f})")
ax.axhline(0, color=GR, lw=.6); ax.set_xlabel("uncentred partial correlation $\\rho$ of $N$ with $xD$ (eq. 3)"); ax.set_ylabel("$\\hat\\lambda_D$ without $N$ minus with $N$ (h$^{-1}$)")
ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, markerscale=1.6, columnspacing=.8); ax.set_xlim(-.02, 1)
ax = axs[1]; lab(ax, "b", x=-0.32); y = 0; ticks = []; labels = []
for r in MF.itertuples():
    col = BL if r.room.startswith("office") else VE; lo, hi = np.exp(r.logratio - 1.96 * r.se_logratio), np.exp(r.logratio + 1.96 * r.se_logratio)
    ax.plot([max(lo, 0.02), min(hi, 5)], [y, y], color=col, lw=.9); ax.plot(np.exp(r.logratio), y, "s", color=col, ms=3.5)
    if lo < 0.02: ax.plot(0.0215, y, "<", color=col, ms=3.5)
    if hi > 5: ax.plot(4.65, y, ">", color=col, ms=3.5)
    ticks.append(y); labels.append(r.room.replace("office", "Office")); y -= 1
y -= .5
JS = open(R + "v7_stats.txt", encoding="utf-8").read(); import re as _re
JB = [(float(a), float(b), float(c)) for a, b, c in _re.findall(r"ratio of summed coefficients: ([0-9.]+), CI \(([0-9.]+), ([0-9.]+)\)", JS)]
for (r0, lo0, hi0), nm2, col in zip(JB, ["Offices (joint)", "SDU (joint)"], [BL, VE]):
    ax.errorbar(r0, y, xerr=[[r0 - lo0], [hi0 - r0]], fmt="*", ms=8, color=col, mec=K, mew=.5, lw=1.6, capsize=2.5); ticks.append(y); labels.append(f"{nm2}: {r0:.2f}"); y -= 1
y -= .5
for grp, nm, col in [("Aalborg offices", "Offices (meta)", BL), ("SDU rooms", "SDU (meta)", VE), ("all nine", "All nine (expl.)", K)]:
    g = ME[ME.group == grp].iloc[0]
    ax.plot([g.pi_lo, g.pi_hi], [y, y], color=col, lw=3, alpha=.25, solid_capstyle="butt"); ax.plot([g.dl_lo, g.dl_hi], [y, y], color=col, lw=1.4); ax.plot(g.ratio, y, "D", color=col, ms=5)
    ax.errorbar(g.ratio, y - .33, xerr=[[g.ratio - g.hksj_lo], [g.hksj_hi - g.ratio]], fmt="none", ecolor=col, lw=.7, capsize=1.5)
    ticks.append(y); labels.append(f"{nm}: {g.ratio:.2f}"); y -= 1
ax.axvline(1, color=GR, ls="--", lw=.8); ax.set_xscale("log"); ax.set_xlim(.02, 5); ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7.6)
ax.set_xlabel("ratio without / with head count")
save(fig, "v7_fig_feedback"); P("meta extra\n" + ME.round(3).to_string(index=False)); num.close()
