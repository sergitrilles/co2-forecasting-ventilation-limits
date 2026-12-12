"""Supplementary tables S23 (identifiability diagnostics) and S24 (Aalto: absolute emission and tolerances) from the
outputs of 62_physval_v13.py. Outputs: manuscript/final/supp_tables/S23.tex, S24.tex"""
import pandas as pd
S = "../manuscript/final/supp_tables/"
f2 = lambda v: ("$-$" if v < -0.005 else "") + f"{abs(v):.2f}"
I = pd.read_csv("../results/ident_v13.csv"); rows = []
for _, r in I.iterrows():
    rng = f"{r.c_lo_1pct:.2f}--{r.c_hi_1pct:.2f}" if r.c_hi_1pct > r.c_lo_1pct else f"{r.c_lo_1pct:.2f}"
    rows.append(f"{r.room} & {int(r.n):,} & {r.c_a:.3f} & {r.rmse:.1f} & {r.rmse_c1:.1f} & {100 * (r.rmse_c1 / r.rmse - 1):.0f} & {rng} & {0.1 * r.sens_a_ppm:.0f} & {r.cond_scaled:.1f} & {f2(r.r_a_lam0)} & {f2(r.r_a_coef)} & {f2(r.r_lam0_coef)}\\\\")
open(S + "S23.tex", "w", encoding="utf-8").write("\\begin{tabular}{lrrrrrlrrrrr}\\hline\n & & & \\multicolumn{3}{c}{Trajectory RMSE (ppm)} & & & & \\multicolumn{3}{c}{Correlations}\\\\\n"
    "Room & $n$ & $\\hat c_a$ & Fitted & $c_a=1$ & Increase (\\%) & $c_a$ within 1\\% & Sens. & Cond. & $a,\\lambda_0$ & $a,\\gamma$ & $\\lambda_0,\\gamma$\\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n")
B = pd.read_csv("../results/physval_v13_aalto.csv"); rows = []
for _, r in B.iterrows():
    rows.append(f"{r.est} & {r.g_ml:.1f} ({r.g_lo:.1f}--{r.g_hi:.1f}) & {r.g_tol_lo:.1f}--{r.g_tol_hi:.1f} & {r.c_a_g60:.2f}--{r.c_a_g31:.2f} & {r.removal:.2f} ({r.rem_lo:.2f}--{r.rem_hi:.2f}) & {r.rem_tol_lo:.2f}--{r.rem_tol_hi:.2f} & "
                f"{100 * r.q_bias_point:.0f} ({100 * r.q_bias_upper:.0f}) & {100 * r.v_bias_point:.0f} ({100 * r.v_bias_upper:.0f})\\\\")
open(S + "S24.tex", "w", encoding="utf-8").write("\\begin{tabular}{llllllll}\\hline\n & \\multicolumn{3}{c}{Emission per person} & \\multicolumn{2}{c}{Removal ratio} & \\multicolumn{2}{c}{Change needed for ratio 1 (\\%)}\\\\\n"
    "Estimator & mL\\,s$^{-1}$ (95\\% CI) & With tolerances & $c_a$ over 3.1--6.0 & Fitted (95\\% CI) & With tolerances & Airflow lower by & Volume larger by\\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n")
print(open(S + "S23.tex", encoding="utf-8").read()); print(open(S + "S24.tex", encoding="utf-8").read())
