"""LaTeX tables for manuscript v6 (post-review). Inputs: results/*.csv. Outputs: manuscript/final/tables/T_*_v6.tex,
T_ppm.tex and supp_tables/S10-S13.tex."""
import os, numpy as np, pandas as pd
R = "../results/"; T = "../manuscript/final/tables/"; S = "../manuscript/final/supp_tables/"
f3 = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.3f}"
f2 = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.2f}"
ci3 = lambda lo, hi: f"[{f3(lo)}, {f3(hi)}]"
ci2 = lambda lo, hi: f"[{f2(lo)}, {f2(hi)}]"
rng = np.random.default_rng(7); B = 1000

# --------------------------------------------------------------------------- T_ppm
P = pd.read_csv(R + "ml_extras_ppm.csv")
lines = ["\\begin{tabular}{llrrrrrrr}\\hline", "Horizon & Test school & \\multicolumn{3}{c}{MAE (ppm)} & \\multicolumn{2}{c}{RMSE (ppm)} & \\multicolumn{2}{c}{Skill}\\\\",
         " & & Persistence & AR(1) & Ridge & Persistence & Ridge & AR(1) & Ridge\\\\\\hline"]
for mi in [15, 60, 120]:
    for sc in ["VA", "VF"]:
        g = P[(P.minutes == mi) & (P.school == sc) & (P.world == "real")].set_index("model")
        lines.append(f"{mi} min & {sc} & {g.loc['persistence','MAE']:.1f} & {g.loc['AR(1)','MAE']:.1f} & {g.loc['ridge','MAE']:.1f} & "
                     f"{g.loc['persistence','RMSE']:.1f} & {g.loc['ridge','RMSE']:.1f} & {f3(g.loc['AR(1)','skill'])} & {f3(g.loc['ridge','skill'])}\\\\")
lines.append("\\hline\\end{tabular}")
open(T + "T_ppm.tex", "w").write("\n".join(lines))

# --------------------------------------------------------------------------- T_forecast_v6
X = pd.read_csv(R + "real_minus_surrogate_by_school.csv")
SK = pd.read_csv(R + "ml_extras_ppm.csv")
old = open(T + "T_forecast.tex", encoding="utf-8").read()
MN = {"ridge": "Ridge", "hgb": "Trees", "gru": "GRU"}


def skill_of(model, school, mi, world):
    return SK[(SK.model == model) & (SK.school == school) & (SK.minutes == mi) & (SK.world == world)].skill.iloc[0]


rows = ["\\begin{tabular}{llrrrlrl}\\hline",
        "Transfer & Model & $h$ & Real & Phase & Real $-$ phase [95\\% CI] & IAAFT & Real $-$ IAAFT [95\\% CI]\\\\\\hline"]
for school, name in [("VA", "VF$\\to$VA"), ("VF", "VA$\\to$VF")]:
    first = True
    for model in ["ridge", "hgb", "gru"]:
        for mi in [15, 60]:
            a = X[(X.model == model) & (X.school == school) & (X.minutes == mi)].set_index("world")
            rows.append(f"{name if first else ''} & {MN[model]} & {mi} & {f3(skill_of(model, school, mi, 'real'))} & {f3(skill_of(model, school, mi, 'phase'))} & "
                        f"{f3(a.loc['phase','diff'])} {ci3(a.loc['phase','lo'], a.loc['phase','hi'])} & {f3(skill_of(model, school, mi, 'iaaft'))} & "
                        f"{f3(a.loc['iaaft','diff'])} {ci3(a.loc['iaaft','lo'], a.loc['iaaft','hi'])}\\\\"); first = False
    rows.append("\\hline")

# external transfers: real/phase from the stored predictions, IAAFT from the elcano run (if present)
ext_iaaft = {}
if os.path.exists(R + "transfer_extra.csv.gz"):
    E = pd.read_csv(R + "transfer_extra.csv.gz")
    for exp, key in [("ext_iaaft_upc", "UPC"), ("ext_iaaft_aal", "AAL")]:
        ext_iaaft[key] = E[E.exp == exp]


def units_real_phase(key):
    """per (unit, week, world, model, seed, h): se, se0 sums for real and phase from stored predictions"""
    if key == "UPC":
        from ext import load_ext
        Ed, _ = load_ext(); site = Ed.groupby("segment").site.first()
        Pp = pd.read_csv(R + "ext_forecast_preds.csv.gz")
        Pp["unit"] = Pp.segment.map(site)
        Pp["week"] = pd.to_datetime(Pp.t).dt.strftime("%G-%V")
        Pp["se"] = (Pp.y - Pp.p) ** 2; Pp["se0"] = (Pp.y - Pp["last"]) ** 2
        return Pp.groupby(["unit", "week", "world", "model", "seed", "h"], as_index=False)[["se", "se0"]].sum()
    A = pd.read_csv(R + "aal_forecast_roomweek.csv").rename(columns={"room": "unit"})
    return A[["unit", "week", "world", "model", "seed", "h", "se", "se0"]]


def contrast(U, Ws, model, h):
    """real minus surrogate skill with a unit-week cluster bootstrap that also resamples the surrogate seed"""
    # real GRU has several seeds externally: average the per-seed sums (persistence error is identical across seeds)
    r = U[(U.world == "real") & (U.model == model) & (U.h == h)].groupby(["unit", "week", "seed"])[["se", "se0"]].sum().groupby(["unit", "week"]).mean()
    s = Ws[(Ws.model == model) & (Ws.h == h)]
    seeds = sorted(s.seed.unique())
    sd = {k: s[s.seed == k].groupby(["unit", "week"]).se.sum().reindex(r.index) for k in seeds}
    keep = np.all([v.notna().values for v in sd.values()], axis=0)
    r = r[keep]; sd = {k: v[keep].values for k, v in sd.items()}
    se, se0 = r.se.values, r.se0.values
    real = 1 - se.sum() / se0.sum(); sur = np.mean([1 - v.sum() / se0.sum() for v in sd.values()])
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(se), len(se)); k = seeds[rng.integers(len(seeds))]
        bs.append((sd[k][i].sum() - se[i].sum()) / se0[i].sum())
    return real, sur, real - sur, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for key, name in [("UPC", "12 rooms$\\to$UPC"), ("AAL", "12 rooms$\\to$Aalborg")]:
    U = units_real_phase(key); first = True
    for model in ["ridge", "hgb", "gru"]:
        for h in [3, 12]:
            re, ph, d, lo, hi = contrast(U, U[U.world == "phase"], model, h)
            cell = "-- & --"
            if key in ext_iaaft and len(ext_iaaft[key]):
                W = ext_iaaft[key].rename(columns={"seed": "seed"}).copy(); W["world"] = "iaaft"
                if len(W[(W.model == model) & (W.h == h)]):
                    W = W.rename(columns={})
                    _, ia, d2, lo2, hi2 = contrast(pd.concat([U[U.world == "real"], W[["unit", "week", "world", "model", "seed", "h", "se", "se0"]]]), W, model, h)
                    cell = f"{f3(ia)} & {f3(d2)} {ci3(lo2, hi2)}"
            rows.append(f"{name if first else ''} & {MN[model]} & {h * 5} & {f3(re)} & {f3(ph)} & {f3(d)} {ci3(lo, hi)} & {cell}\\\\"); first = False
    rows.append("\\hline")
rows[-1] = "\\hline\\end{tabular}"
open(T + "T_forecast_v6.tex", "w", encoding="utf-8").write("\n".join(rows))

# --------------------------------------------------------------------------- T_sim_v6 and S12 (full sweep)
W = pd.read_csv(R + "sim_sweep.csv"); W["omit"] = W.E1_lamD_noN - W.E1_lamD
PN = {"closed": "Demand control (\\cotwo{} set-point)", "occupancy": "Occupancy schedule", "open_c": "Independent, duty of DCV", "open_o": "Independent, duty of occupancy"}
rows = ["\\begin{tabular}{lrrrrlr}\\hline", "Damper policy & Duty & $\\rho$ & $\\hat\\lambda_D$ E1 with $N$ & $\\hat\\lambda_D$ OE with $N$ & Omission difference (E1) & $\\hat\\lambda_D$ E1 without $N$\\\\\\hline"]
for p in PN:
    d = W[(W.policy == p) & (W.step == 5) & (W.noise == 5.0)]
    rows.append(f"{PN[p]} & {d.duty.median():.2f} & {d.pcorr.median():.2f} & {d.E1_lamD.median():.2f} & {d.OE_lamD.median():.2f} & "
                f"{f2(d.omit.median())} {ci2(d.omit.quantile(.05), d.omit.quantile(.95))} & {f2(d.E1_lamD_noN.median())}\\\\")
rows.append("\\hline\\end{tabular}")
open(T + "T_sim_v6.tex", "w", encoding="utf-8").write("\n".join(rows))
G = W.groupby(["policy", "noise", "step"]).median(numeric_only=True).reset_index()
rows = ["\\begin{tabular}{lrrrrrrrr}\\hline", "Policy & Noise & Step & $\\rho$ & E1 $c_a$ & E1 $\\hat\\lambda_D$ & OE $c_a$ & OE $\\hat\\lambda_D$ & Omission (E1)\\\\\\hline"]
for r in G.itertuples():
    rows.append(f"{PN[r.policy]} & {r.noise:.0f} & {r.step} & {r.pcorr:.2f} & {r.E1_a:.2f} & {f2(r.E1_lamD)} & {r.OE_a:.2f} & {f2(r.OE_lamD)} & {f2(r.omit)}\\\\")
rows.append("\\hline\\end{tabular}")
open(S + "S12.tex", "w", encoding="utf-8").write("\n".join(rows))

# --------------------------------------------------------------------------- T_scale_v6
O = pd.read_csv(R + "output_error.csv")
def est(name, col):
    d = O[O.name == name]; p = d[d.rep == 0][col].iloc[0]; b = d[d.rep > 0][col]
    return f"{f2(p)} {ci2(b.quantile(.025), b.quantile(.975))}"
rows = ["\\begin{tabular}{llllll}\\hline", "Room & Regressor & $c_a$, E1 & $c_a$, OE & coefficient, E1 & coefficient, OE\\\\\\hline"]
for nm, lab_, z in [("Aalto", "Aalto (21.9\\,m$^3$)", "Q/V"), ("ROBOD 3", "ROBOD 3 (413\\,m$^3$)", "Q/V"), ("ROBOD 4", "ROBOD 4 (582\\,m$^3$)", "Q/V"),
                    ("ROBOD 5", "ROBOD 5 (1,363\\,m$^3$)", "Q/V"), ("SDU 1", "SDU 1 (461\\,m$^3$)", "D"), ("SDU 2", "SDU 2 (419\\,m$^3$)", "D"), ("SDU 3", "SDU 3 (419\\,m$^3$)", "D")]:
    rows.append(f"{lab_} & {'$k$ ($Q/V$)' if z == 'Q/V' else 'damper'} & {est(nm, 'E1_c_a')} & {est(nm, 'OE_c_a')} & {est(nm, 'E1_' + z)} & {est(nm, 'OE_' + z)}\\\\")
rows.append("\\hline")
for r in "ABCDEF":
    nm = "AAL_" + r
    rows.append(f"Aalborg office {r} & damper & -- & -- & {est(nm, 'E1_D')} & {est(nm, 'OE_D')}\\\\")
rows.append("\\hline\\end{tabular}")
open(T + "T_scale_v6.tex", "w", encoding="utf-8").write("\n".join(rows))

# --------------------------------------------------------------------------- S10 equivalence; S11 baseline; S13 subsets
txt = open(R + "ml_extras.txt").read().split("equivalence ridge real vs phase")[1].splitlines()[2:]
rows = ["\\begin{tabular}{rlrrrl}\\hline", "$h$ (min) & Test school & Real $-$ phase & 90\\% CI low & 90\\% CI high & Equivalent within $\\pm0.02$\\\\\\hline"]
for ln in txt:
    p = ln.split()
    if p[:2] == ['60', 'VA'] and p[2] == '0.0015': p[2] = '0.00148'  # ml_extras.txt stores four decimals; unrounded value 0.001482 (seeds_v13_summary.csv, first5)
    if len(p) == 6: rows.append(f"{p[0]} & {p[1]} & {f3(float(p[2]))} & {f3(float(p[3]))} & {f3(float(p[4]))} & {'yes' if p[5] == 'True' else 'no'}\\\\")
rows.append("\\hline\\end{tabular}")
open(S + "S10.tex", "w", encoding="utf-8").write("\n".join(rows))
BS = pd.read_csv(R + "baseline_sensitivity.csv"); BS["diff"] = BS.E1_z_noN - BS.E1_z
piv = BS.pivot(index="name", columns="delta", values="diff"); pivc = BS.pivot(index="name", columns="delta", values="OE_c_a")
rows = ["\\begin{tabular}{l" + "r" * 7 + "}\\hline", "Room & " + " & ".join(f"{d:+d}" for d in piv.columns) + "\\\\\\hline",
        "\\multicolumn{8}{l}{\\emph{Omission difference (E1, coefficient without minus with $N$)}}\\\\"]
for nm, r in piv.iterrows(): rows.append(nm.replace("AAL_", "Aalborg ") + " & " + " & ".join(f3(v) for v in r.values) + "\\\\")
rows.append("\\multicolumn{8}{l}{\\emph{Emission scale $c_a$ (output error)}}\\\\")
for nm, r in pivc.dropna().iterrows(): rows.append(nm + " & " + " & ".join(f2(v) for v in r.values) + "\\\\")
rows.append("\\hline\\end{tabular}")
open(S + "S11.tex", "w", encoding="utf-8").write("\n".join(rows))
SU = pd.read_csv(R + "ml_extras_subsets.csv")
rows = ["\\begin{tabular}{llrrrrrrr}\\hline", "Subset & $h$ & Test & $n$ & Persistence MAE & AR(1) & Ridge & Trees & GRU\\\\\\hline"]
for sub in ["occupied", "high_CO2_800"]:
    for mi in [5, 15, 30, 60, 120]:
        for sc in ["VA", "VF"]:
            g = SU[(SU.subset == sub) & (SU.minutes == mi) & (SU.test_school == sc) & (SU.world == "real")].set_index("model")
            if not len(g): continue
            subname = "occupied" if sub == "occupied" else "$\\ge$800 ppm"
            rows.append(f"{subname} & {mi} & {sc} & {g.n.iloc[0]:.0f} & {g.loc['persistence','MAE_pers']:.1f} & "
                        + " & ".join(f3(g.loc[m, 'skill']) for m in ["AR(1)", "ridge", "hgb", "gru"]) + "\\\\")
rows.append("\\hline\\end{tabular}")
open(S + "S13.tex", "w", encoding="utf-8").write("\n".join(rows))
print("tables written; external IAAFT available:", list(ext_iaaft))
