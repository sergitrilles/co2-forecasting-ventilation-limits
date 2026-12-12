"""Supplementary tables for v13 (post hoc additions): S20 from results/seeds_v13_summary.csv (script 59) and S21 from
results/ratio_v13_rooms.csv (script 58). Outputs: manuscript/final/supp_tables/S20.tex, S21.tex"""
import pandas as pd, numpy as np
S = "../manuscript/final/supp_tables/"
f3 = lambda v: ("$-$" if v < -0.0005 else "") + f"{abs(v):.3f}"
ci = lambda a, b: f"[{f3(a)}, {f3(b)}]"
T = pd.read_csv("../results/seeds_v13_summary.csv")
nm = dict(ridge="Ridge", hgb="Trees", gru="GRU"); rows = []
for test, lab in [("VA", "VF$\\to$VA"), ("VF", "VA$\\to$VF")]:
    first = True
    for m in ["ridge", "hgb", "gru"]:
        for h in ((15, 60) if m == "gru" else (5, 15, 30, 60, 120)):
            g = T[(T.test == test) & (T.model == m) & (T.minutes == h)].set_index("surrogate"); p, i = g.loc["phase"], g.loc["iaaft"]
            rows.append(f"{lab if first else ''} & {nm[m]} & {h} & {f3(p.skill_real)} & {f3(p.contrast)} {ci(p.lo, p.hi)} & {p.sd_between_seeds:.3f} & {f3(p.first5)} & "
                        f"{f3(i.contrast)} {ci(i.lo, i.hi)} & {i.sd_between_seeds:.3f} & {f3(i.first5)}\\\\"); first = False
    rows.append("\\hline")
open(S + "S20.tex", "w", encoding="utf-8").write("\\begin{tabular}{llrrlrrlrr}\\hline\n & & & & \\multicolumn{3}{c}{Real $-$ phase} & \\multicolumn{3}{c}{Real $-$ IAAFT}\\\\\n"
    "Transfer & Model & $h$ & Real & 30 realisations [95\\% CI] & SD & First 5 & 30 realisations [95\\% CI] & SD & First 5\\\\\\hline\n" + "\n".join(rows) + "\n\\end{tabular}\n")
R = pd.read_csv("../results/ratio_v13_rooms.csv"); rows = []
for _, r in R.iterrows():
    name = r.room.replace("AAL_", "Aalborg ")
    rows.append(f"{name} & {f3(r.lamD)} {ci(r.lamD_lo, r.lamD_hi)} & {f3(r.lamD_noN)} & {f3(r['diff'])} {ci(r.diff_lo, r.diff_hi)} & {100 * r.share_diff_negative:.1f} & {100 * r.share_with_nonpos:.1f} & {100 * r.share_without_nonpos:.1f}\\\\")
def dl(y, v):
    w = 1 / v; yf = (w * y).sum() / w.sum(); Q = (w * (y - yf) ** 2).sum(); k = len(y); t2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + t2); m = (ws * y).sum() / ws.sum(); se = (1 / ws.sum()) ** .5; return m, m - 1.96 * se, m + 1.96 * se, 100 * max(0.0, (Q - (k - 1)) / Q)
rows.append("\\hline")
for lab, s in [("Aalborg, six offices", R.building == "Aalborg"), ("SDU, three rooms", R.building == "SDU"), ("All nine rooms", R.building != "")]:
    m, lo, hi, i2 = dl(R[s]["diff"].values, R[s].se_diff.values ** 2)
    rows.append(f"{lab} (random effects, $I^2={i2:.0f}\\%$) & & & {f3(m)} {ci(lo, hi)} & & &\\\\")
open(S + "S21.tex", "w", encoding="utf-8").write("\\begin{tabular}{llrlrrr}\\hline\nRoom & $\\tilde\\lambda_D$ with $N$ [95\\% CI] & $\\hat\\lambda_D$ without $N$ & Difference [95\\% CI] & Diff.\\ $<0$ (\\%) & With $N$ $\\le0$ (\\%) & Without $N$ $\\le0$ (\\%)\\\\\\hline\n"
    + "\n".join(rows) + "\n\\hline\\end{tabular}\n")
print(open(S + "S20.tex", encoding="utf-8").read()); print(open(S + "S21.tex", encoding="utf-8").read())
