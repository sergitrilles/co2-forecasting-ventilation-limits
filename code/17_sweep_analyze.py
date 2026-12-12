"""Summary of the capacity sweep: skill by configuration, real-minus-phase, and margin over ridge."""
import numpy as np, pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
S = pd.read_csv("../results/capacity_sweep.csv")
M = S.groupby(["transfer", "h", "model", "world"]).skill.agg(["mean", "std", "count"]).reset_index()
P = M.pivot_table(index=["transfer", "h", "model"], columns="world", values="mean")
P["real_minus_phase"] = P.real - P.phase
sd = M.pivot_table(index=["transfer", "h", "model"], columns="world", values="std"); P["sd_real"] = sd.real; P["sd_phase"] = sd.phase
ridge = P.real.xs("ridge", level="model"); P["real_minus_ridge"] = P.real - ridge.reindex(P.index.droplevel("model")).values
ridge_ph = P.phase.xs("ridge", level="model"); P["phase_minus_ridgephase"] = P.phase - ridge_ph.reindex(P.index.droplevel("model")).values
P.to_csv("../results/capacity_sweep_summary.csv"); print(P.round(3).to_string())
best = P.reset_index(); best = best[best.model != "ridge"]
print("\nlargest margin of any nonlinear configuration over ridge (both trained on real), per transfer and horizon:")
print(best.loc[best.groupby(["transfer", "h"]).real_minus_ridge.idxmax(), ["transfer", "h", "model", "real", "real_minus_ridge", "real_minus_phase"]].round(3).to_string(index=False))
print("\nsign of real_minus_phase by configuration (rows) and transfer/horizon (cols):")
print(best.pivot_table(index="model", columns=["transfer", "h"], values="real_minus_phase").round(3).to_string())
