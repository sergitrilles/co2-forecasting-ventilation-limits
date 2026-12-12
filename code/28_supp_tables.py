"""Write the Supplementary tables as LaTeX directly from results/ (no hand transcription)."""
import pandas as pd
R, OUT = "../results/", "../manuscript/final/supp_tables/"
import os; os.makedirs(OUT, exist_ok=True)
f3 = lambda v: "--" if pd.isna(v) else f"{v:.3f}".replace("-", "$-$")
H = {1: 5, 3: 15, 6: 30, 12: 60, 24: 120}


def tab(name, header, rows, colspec):
    s = "\\begin{tabular}{" + colspec + "}\\hline\n" + " & ".join(header) + "\\\\\\hline\n"
    s += "\n".join(" & ".join(map(str, r)) + "\\\\" for r in rows) + "\n\\hline\\end{tabular}\n"
    open(OUT + name + ".tex", "w", encoding="utf-8").write(s)


# S2 per-school skill by training world
S = pd.read_csv(R + "confirm_skill_by_school.csv"); S = S[S.cond.str.startswith("world|")]
S[["tag", "world", "model", "kind"]] = S.cond.str.split("|", expand=True)
rows = []
for sch, nm in [("VA", "VF$\\to$VA"), ("VF", "VA$\\to$VF")]:
    for m in ["ridge", "hgb", "gru"]:
        for w in ["real", "phase", "iaaft", "reversed", "temperature"]:
            q = S[(S.sch == sch) & (S.model == m) & (S.world == w)].iloc[0]
            rows.append([nm, {"ridge": "ridge", "hgb": "trees", "gru": "GRU"}[m], w] + [f3(q[str(h)]) for h in H])
tab("S2", ["Transfer", "Model", "Training data"] + [f"{h} min" for h in H.values()], rows, "lllrrrrr")

# S3 gap handling
A = pd.read_csv(R + "robust_gap_handling.csv")
rows = []
for te in ["VA", "VF"]:
    for w, lab in [("real_dropped", "real, gaps dropped"), ("real_filled", "real, gaps filled"), ("phase_reimposed", "noise, gaps re-imposed"), ("phase_filled", "noise, gaps filled")]:
        q = A[(A.test == te) & (A.world == w)].set_index("h").skill
        rows.append([te, lab] + [f3(q[h]) for h in [5, 15, 30, 60, 120]])
tab("S3", ["Test school", "Training data"] + [f"{h} min" for h in [5, 15, 30, 60, 120]], rows, "llrrrrr")

# S4 sensor anomalies
B = pd.read_csv(R + "robust_sensor_anomalies.csv")
rows = [[r.data, r.h, r.test, {"ridge": "ridge", "hgb": "trees"}[r.model], f3(r.real), f3(r.phase), f3(r["diff"])] for _, r in B.iterrows()]
tab("S4", ["Data", "Horizon (min)", "Test", "Model", "Real", "Noise", "Real $-$ noise"], rows, "lrllrrr")

# S5 clustering
C = pd.read_csv(R + "robust_intervals_main.csv")
rows = [[{"ridge": "ridge", "hgb": "trees", "gru": "GRU"}[r.model], r.test, r.h, f3(r["diff"]), f"{f3(r.roomday_lo)} to {f3(r.roomday_hi)}", f"{f3(r.date_lo)} to {f3(r.date_hi)}"] for _, r in C.iterrows()]
tab("S5a", ["Model", "Test", "Horizon", "Real $-$ noise", "by room-day", "by school-date"], rows, "llrrll")
X = pd.read_csv(R + "robust_intervals_ext.csv")
rows = [[{"ridge": "ridge", "hgb": "trees", "gru": "GRU"}[r.model], r.h, f3(r["diff"]), f"{f3(r.session_lo)} to {f3(r.session_hi)}", f"{f3(r.site_lo)} to {f3(r.site_hi)}", f"{f3(r.diff_noETSEIB)} ({f3(r.noE_lo)} to {f3(r.noE_hi)})"] for _, r in X.iterrows()]
tab("S5b", ["Model", "Horizon", "Real $-$ noise", "by session", "by institution", "without ETSEIB"], rows, "lrrlll")

# S6 capacity sweep
P = pd.read_csv(R + "capacity_sweep_summary.csv")
names = {"hgb_small": "trees, 8 leaves", "hgb_default": "trees, 31 leaves", "hgb_large": "trees, 63 leaves", "hgb_earlystop": "trees, early stopping",
         "gru_32x1_15ep": "GRU 32$\\times$1, 15 ep.", "gru_64x2_40ep": "GRU 64$\\times$2, 40 ep.", "ridge": "ridge"}
cols = [("VA->VF", 15), ("VA->VF", 60), ("VF->VA", 15), ("VF->VA", 60), ("all->ext", 15), ("all->ext", 60)]
rows = []
for m in names:
    rows.append([names[m]] + [f3(P[(P.model == m) & (P.transfer == t) & (P.h == h)].real_minus_phase.iloc[0]) for t, h in cols])
tab("S6a", ["Configuration", "VA$\\to$VF 15", "VA$\\to$VF 60", "VF$\\to$VA 15", "VF$\\to$VA 60", "ext. 15", "ext. 60"], rows, "lrrrrrr")
rows = []
for m in names:
    if m == "ridge": continue
    rows.append([names[m]] + [f3(P[(P.model == m) & (P.transfer == t) & (P.h == h)].real_minus_ridge.iloc[0]) for t, h in cols])
tab("S6b", ["Configuration", "VA$\\to$VF 15", "VA$\\to$VF 60", "VF$\\to$VA 15", "VF$\\to$VA 60", "ext. 15", "ext. 60"], rows, "lrrrrrr")
print("tables written:", sorted(os.listdir(OUT)))
