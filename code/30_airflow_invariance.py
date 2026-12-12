"""POST HOC test of a consequence of co-scaling (Proposition 5 in the manuscript):
if the sensor sees a time-rescaled response (effective volume V/c), the fitted a and lambda are both multiplied by c and the
implied outdoor airflow Q = 3.6e6 * g * lambda / a (m3/h) is invariant. Checks:
 (1) UPC: across sensors in the same session, dispersion of log(lambda/a) vs dispersion of log(a);
 (2) SDU: implied airflow with damper fully open, its stability across estimation variants, vs the instability of a."""
import numpy as np, pandas as pd
P = pd.read_csv("../results/ext_sensor_coscaling.csv")
P["lq"] = P.ll - P.la                                     # log ratio of lambda/a between two sensors
mad = lambda v: np.median(np.abs(v))
B = np.random.default_rng(0)
ses = P.session.unique(); boot = []
for _ in range(2000):
    s = B.choice(ses, len(ses)); q = pd.concat([P[P.session == k] for k in s]); boot.append(mad(q.la) / mad(q.lq))
print(f"UPC sensor pairs n={len(P)} ({P.session.nunique()} sessions): median |log a-ratio| = {mad(P.la):.3f} (factor {np.exp(mad(P.la)):.2f}); "
      f"median |log (lambda/a)-ratio| = {mad(P.lq):.3f} (factor {np.exp(mad(P.lq)):.2f}); ratio of dispersions {mad(P.la)/mad(P.lq):.2f} [95% {np.percentile(boot,2.5):.2f}, {np.percentile(boot,97.5):.2f}]")
G = 0.0042 * 295 / 273
S = pd.read_csv("../results/sdu_magnitude.csv"); V = pd.read_csv("../results/sdu_magnitude_sensitivity.csv"); D = pd.read_csv("../results/sdu_diagnostic.csv")
rows = []
for _, r in pd.concat([S.assign(tag="main"), V]).iterrows():
    rows.append(dict(room=r.room, variant=r.tag, a=r.a, lam_open=r.lam0 + r.lamD, Q_open=3.6e6 * G * (r.lam0 + r.lamD) / r.a, Q_damper=3.6e6 * G * r.lamD / r.a))
for _, r in D.iterrows():
    rows.append(dict(room=r.room, variant=f"int{r.window_min}_lag{r.lag_min}", a=r.a, lam_open=r.lam0 + r.lamD, Q_open=3.6e6 * G * (r.lam0 + r.lamD) / r.a if r.a > 0 else np.nan, Q_damper=3.6e6 * G * r.lamD / r.a if r.a > 0 else np.nan))
Q = pd.DataFrame(rows); Q.to_csv("../results/sdu_airflow_invariance.csv", index=False)
agg = Q[Q.a > 0].groupby("room").agg(variants=("a", "size"), a_cv=("a", lambda v: v.std() / v.mean()), lam_cv=("lam_open", lambda v: v.std() / abs(v.mean())),
                                     Qd_med=("Q_damper", "median"), Qd_cv=("Q_damper", lambda v: v.std() / v.mean()))
main = Q[Q.variant == "main"].set_index("room")
agg["Q_damper_main_m3h"] = main.Q_damper; agg["Q_damper_main_Ls"] = main.Q_damper / 3.6; agg["Q_open_main_m3h"] = main.Q_open
print(agg.round(3).to_string())
print("variants with lag 0 only:"); print(Q[(Q.variant.str.contains("lag0")) | (~Q.variant.str.startswith("int"))].groupby("room").Q_damper.describe()[["count", "min", "50%", "max"]].round(0).to_string())
A = pd.read_csv("../results/aal_identifiability.csv")
A["Q_damper_m3h"] = 3.6e6 * 0.0048 * 295 / 273 * A.lamD / A.a
print("Aalborg implied damper airflow (m3/h, g=5.2 mL/s at 295 K):", A.Q_damper_m3h.round(0).tolist())
