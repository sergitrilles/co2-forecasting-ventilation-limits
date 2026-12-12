"""Post-review additions: (1) meta-analysis with Hartung-Knapp-Sidik-Jonkman interval, prediction interval and per-building
pooled estimates; (2) Aalto: total removal implied by the dynamic fit (k*Q/V + lambda0) relative to the measured Q/V."""
import numpy as np, pandas as pd
from scipy.stats import t as tdist, norm
M = pd.read_csv("../results/meta_feedback.csv")


def dl(y, v):
    w = 1 / v; yf = (w * y).sum() / w.sum(); Q = (w * (y - yf) ** 2).sum(); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (v + tau2)
    mu = (ws * y).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
    q = (ws * (y - mu) ** 2).sum() / (k - 1); se_h = np.sqrt(q / ws.sum())
    hk = (mu - tdist.ppf(.975, k - 1) * se_h, mu + tdist.ppf(.975, k - 1) * se_h)
    pi = (mu - tdist.ppf(.975, k - 2) * np.sqrt(tau2 + se ** 2), mu + tdist.ppf(.975, k - 2) * np.sqrt(tau2 + se ** 2)) if k > 2 else (np.nan, np.nan)
    return dict(k=k, ratio=np.exp(mu), dl_lo=np.exp(mu - 1.96 * se), dl_hi=np.exp(mu + 1.96 * se), hksj_lo=np.exp(hk[0]), hksj_hi=np.exp(hk[1]),
                pi_lo=np.exp(pi[0]), pi_hi=np.exp(pi[1]), tau2=tau2)
rows = []
for name, sub in [("all nine", M), ("Aalborg offices", M[M.room.str.startswith("office")]), ("SDU rooms", M[M.room.str.startswith("SDU")])]:
    s = sub.dropna(subset=["logratio"]); rows.append(dict(group=name, **dl(s.logratio.values, s.se_logratio.values ** 2)))
R = pd.DataFrame(rows); R.to_csv("../results/meta_feedback_extra.csv", index=False); print(R.round(3).to_string(index=False))
# Aalto total removal
ns = {"__file__": __file__}; exec(compile(open("37_airflow_validation.py", encoding="utf-8").read().split("\nrows, rows_s = [], []")[0], "m", "exec"), ns)
d = ns["prepare"](ns["aalto"](), "Aalto", "p02"); V = ns["VOL"]["Aalto"]
A = pd.read_csv("../results/airflow_validation.csv"); r = A[A.room == "Aalto"].iloc[0]
lam_meas = (d.Q / V).mean(); removal = r.k * lam_meas + r.lam0
print(f"Aalto: mean measured Q/V = {lam_meas:.3f} h-1; k = {r.k:.3f}; lambda0 = {r.lam0:.3f}; fitted total removal = {removal:.3f} h-1 "
      f"-> ratio to measured {removal / lam_meas:.3f}; c_a = {r.c_a:.3f}; implied airflow incl. lambda0 relative to measured = {removal / lam_meas / r.c_a:.3f}")
