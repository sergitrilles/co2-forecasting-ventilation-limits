"""Main-text LaTeX tables generated from results/ (no hand transcription)."""
import os, pandas as pd
R, OUT = "../results/", "../manuscript/final/tables/"; os.makedirs(OUT, exist_ok=True)
BS = "\\"
f = lambda v: "--" if pd.isna(v) else f"{v:.3f}".replace("-", "$-$")
ci = lambda lo, hi: f"[{f(lo)}, {f(hi)}]"
S = pd.read_csv(R + "confirm_skill_by_school.csv"); MB = pd.read_csv(R + "confirm_real_minus_phase_by_school.csv")
E = pd.read_csv(R + "ext_forecast_summary.csv"); A = pd.read_csv(R + "aal_forecast_summary.csv")
NM = {"ridge": "Ridge", "hgb": "Trees", "gru": "GRU"}
END = BS + BS + "\n"
HL = BS + "hline"
rows = []
for sch, lab in [("VA", "VF$" + BS + "to$VA"), ("VF", "VA$" + BS + "to$VF")]:
    for m in ["ridge", "hgb", "gru"]:
        for h in (3, 12):
            r = S[(S.cond == f"world|real|{m}|lags") & (S.sch == sch)].iloc[0][str(h)]
            p = S[(S.cond == f"world|phase|{m}|lags") & (S.sch == sch)].iloc[0][str(h)]
            d = MB[(MB.model == m) & (MB.test_school == sch) & (MB.h == h)].iloc[0]
            rows.append((lab, NM[m], h * 5, f(r), f(p), f(d.real_minus_phase), ci(d.lo, d.hi)))
for src, lab in [(E, "12 rooms$" + BS + "to$UPC"), (A, "12 rooms$" + BS + "to$Aalborg")]:
    for m in ["ridge", "hgb", "gru"]:
        for h in (15, 60):
            d = src[(src.model == m) & (src.h == h)].iloc[0]
            rows.append((lab, NM[m], h, f(d.skill_real), f(d.skill_phase), f(d.real_minus_phase), ci(d.lo, d.hi)))
s = BS + "begin{tabular}{llrrrrl}" + HL + "\nTransfer & Model & $h$ (min) & Real & Noise & Real $-$ noise & 95" + BS + "% CI" + END[:-1] + HL + "\n"
prev = None
for r in rows:
    if r[0] != prev and prev is not None: s += HL + "\n"
    s += (r[0] if r[0] != prev else "") + " & " + " & ".join(map(str, r[1:])) + END; prev = r[0]
s += HL + BS + "end{tabular}\n"; open(OUT + "T_forecast.tex", "w", encoding="utf-8").write(s)
NB = pd.read_csv(R + "naive_baselines.csv")
s = BS + "begin{tabular}{lrrrrr}" + HL + "\nTest school, baseline & 5 min & 15 min & 30 min & 60 min & 120 min" + END[:-1] + HL + "\n"
for t in ["VA", "VF"]:
    q = NB[NB.test == t].set_index("h")
    s += f"{t}, seasonal naive & " + " & ".join(f(q.loc[h, 'skill_seasonal_naive']) for h in (5, 15, 30, 60, 120)) + END
    s += f"{t}, time-of-day climatology & " + " & ".join(f(q.loc[h, 'skill_climatology']) for h in (5, 15, 30, 60, 120)) + END
s += HL + BS + "end{tabular}\n"; open(OUT + "T_naive.tex", "w", encoding="utf-8").write(s)
B = pd.read_csv(R + "skill_by_regime.csv")
s = BS + "begin{tabular}{lrrrr}" + HL + "\nModel & $h$ (min) & Skill, unoccupied & Skill, occupied & Share of persistence error in occupied slots" + END[:-1] + HL + "\n"
for m in ["ridge", "hgb", "gru"]:
    for h in (5, 15, 60, 120):
        q = B[(B.model == m) & (B.h == h)].set_index("occ")
        s += f"{NM[m] if h == 5 else ''} & {h} & {f(q.loc[0.0, 'skill'])} & {f(q.loc[1.0, 'skill'])} & {f(q.loc[1.0, 'share_of_persistence_error'])}" + END
s += HL + BS + "end{tabular}\n"; open(OUT + "T_regime.tex", "w", encoding="utf-8").write(s)
print(sorted(os.listdir(OUT)))
