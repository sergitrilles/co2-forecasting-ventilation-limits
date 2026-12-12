"""POST HOC (v13, third internal review): identifiability diagnostics for output error (E4) in the seven rooms of known
volume, and propagation of reference, volume and airflow uncertainty in the Aalto room.

A. Identifiability (per room, v7 output-error estimator, free initial states, a >= 0):
   * local sensitivity: Jacobian of the residuals at the optimum with respect to (a, lam0, coefficients); condition
     number of the Jacobian with columns scaled to unit norm, and the parameter correlations implied by (J'J)^-1
     (descriptive: residuals are autocorrelated, so these are not used for intervals);
   * profile: the emission scale c_a = a / a_phys is fixed on a grid from 0 to 2 and the other parameters refitted;
     reported are the trajectory RMSE along the grid, the RMSE with c_a forced to 1 and the range of c_a whose RMSE is
     within 1 % of the minimum.
B. Aalto: the fitted emission in absolute units g = a V / 3.6e6 does not depend on the reference; with a relative error
   v in the volume (V_true = v V) and s in the airflow (Q_true = s Q), g_true = v g and the removal ratio becomes
   (v / s) times the fitted one. Reported: emission in mL/s per estimator with bootstrap intervals, the errors in V or Q
   that would bring the removal ratio to one, and intervals under ILLUSTRATIVE tolerances (V +-5 %, Q +-10 %, uniform;
   these are assumptions, not instrument specifications) combined with the day-block bootstrap.
Outputs: results/ident_v13.csv, ident_v13_profile.csv, physval_v13.txt, figures/v13_fig_profile.(pdf|png)"""
import os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.optimize import least_squares
from importlib.util import spec_from_file_location, module_from_spec
import oe7
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = spec_from_file_location("oe", os.path.join(HERE, "45_output_error.py")); OE = module_from_spec(spec); spec.loader.exec_module(OE)
NAMES = ["Aalto", "ROBOD 3", "ROBOD 4", "ROBOD 5", "SDU 1", "SDU 2", "SDU 3"]; GRID = np.round(np.arange(0, 2.0001, 0.05), 2)


def room(name):
    x, N, Z, seg, dt, meta = OE.build(name); aphys = 3.6e6 * meta["g"] / meta["V"]
    X, NN, ZZ, DC = oe7.pad(x, N, Z, seg); obs = np.isfinite(X); nb = ZZ.shape[0]
    e1 = oe7.fit_e1(x, N, Z, seg, dt, True)
    res = lambda p: (oe7.trajectory(p, X, NN, ZZ, DC, dt, True)[0] - X)[obs]
    lb = np.r_[0.0, -5.0, [-50.0] * nb]; ub = np.r_[np.inf, 50.0, [50.0] * nb]
    p0 = np.clip(np.r_[max(e1[0], 1.0), e1[1:]], lb + 1e-9, ub - 1e-9)
    f = least_squares(res, p0, bounds=(lb, ub), max_nfev=300); p = f.x; rmse = float(np.sqrt(np.mean(f.fun ** 2)))
    # Jacobian by central differences (relative step), all parameters, at the optimum
    J = np.empty((obs.sum(), len(p)))
    for j in range(len(p)):
        h = 1e-4 * max(abs(p[j]), 1e-2); q1, q2 = p.copy(), p.copy(); q1[j] += h; q2[j] -= h
        if q2[0] < 0: q2[0] = 0.0
        J[:, j] = (res(q1) - res(q2)) / (q1[j] - q2[j])
    nrm = np.linalg.norm(J, axis=0); sv = np.linalg.svd(J / np.where(nrm > 0, nrm, 1), compute_uv=False)
    C = np.linalg.pinv(J.T @ J); d = np.sqrt(np.clip(np.diag(C), 1e-300, None)); Rm = C / np.outer(d, d)
    prof = []
    for c in GRID:
        a = c * aphys; r2 = lambda q: res(np.r_[a, q])
        best = None
        for q0 in (p[1:], np.r_[e1[1], e1[2:]]):
            g = least_squares(r2, np.clip(q0, lb[1:] + 1e-9, ub[1:] - 1e-9), bounds=(lb[1:], ub[1:]), max_nfev=300)
            if best is None or g.cost < best.cost: best = g
        prof.append(dict(room=name, c_a=c, rmse=float(np.sqrt(np.mean(best.fun ** 2))), lam0=best.x[0], coef=best.x[1]))
    P = pd.DataFrame(prof); ok = P[P.rmse <= 1.01 * min(rmse, P.rmse.min())].c_a
    out = dict(room=name, n=int(obs.sum()), c_a=p[0] / aphys, lam0=p[1], coef=p[2], rmse=rmse, a_at_bound=bool(p[0] < 1e-6),
               cond_scaled=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf, sens_a_ppm=float(nrm[0] * aphys / np.sqrt(obs.sum())),
               r_a_lam0=Rm[0, 1], r_a_coef=Rm[0, 2], r_lam0_coef=Rm[1, 2], rmse_c1=float(P[P.c_a == 1.0].rmse.iloc[0]),
               c_lo_1pct=float(ok.min()), c_hi_1pct=float(ok.max()), grid_max=float(GRID.max()))
    return out, prof


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", 7))) as pool: res_ = pool.map(room, NAMES)
    I = pd.DataFrame([r[0] for r in res_]); Pf = pd.DataFrame([q for r in res_ for q in r[1]])
    I.to_csv("../results/ident_v13.csv", index=False); Pf.to_csv("../results/ident_v13_profile.csv", index=False)
    out = open("../results/physval_v13.txt", "w", encoding="utf-8")
    def P(*a):
        s = " ".join(str(v) for v in a); print(s, flush=True); out.write(s + "\n")
    pd.set_option("display.width", 300, "display.max_columns", 40)
    P("A. Identifiability diagnostics, output error (E4)\n" + I.round(3).to_string(index=False))
    P("\nprofile of the trajectory RMSE (ppm) over the fixed emission scale c_a:\n" + Pf.pivot(index="c_a", columns="room", values="rmse")[NAMES].round(2).to_string())

    # ---------------------------------------------------------------- B. Aalto: absolute emission and tolerances
    G, V = 4.5, 2.69 * 2.71 * 3.0
    A = pd.read_csv("../results/aalto_estimators_v7.csv"); E = pd.read_csv("../results/e5_exact_v13.csv"); E = E[E.est == "E5 exact"].assign(est="E5 (exact)")
    D = pd.concat([A[A.est.isin(["E1", "E4"])][["rep", "est", "c_a", "removal_ratio"]], E[["rep", "est", "c_a", "removal_ratio"]]])
    q = lambda v: tuple(np.round(np.percentile(v, [2.5, 97.5]), 2)); rng = np.random.default_rng(62); rows = []
    P("\nB. Aalto, reference 4.5 mL/s, volume %.2f m3" % V)
    for e, d in D.groupby("est"):
        p0 = d[d.rep == 0].iloc[0]; b = d[d.rep > 0]; n = len(b)
        v = rng.uniform(0.95, 1.05, n); s = rng.uniform(0.90, 1.10, n)
        g_ml = b.c_a.values * G; r = b.removal_ratio.values
        row = dict(est=e, g_ml=p0.c_a * G, g_lo=q(g_ml)[0], g_hi=q(g_ml)[1], removal=p0.removal_ratio, rem_lo=q(r)[0], rem_hi=q(r)[1],
                   g_tol_lo=q(g_ml * v)[0], g_tol_hi=q(g_ml * v)[1], rem_tol_lo=q(r * v / s)[0], rem_tol_hi=q(r * v / s)[1],
                   share_g_in_range=float(((g_ml * v >= 3.1) & (g_ml * v <= 6.0)).mean()), share_rem_ge1=float((r * v / s >= 1).mean()),
                   q_bias_point=1 - p0.removal_ratio, q_bias_upper=1 - np.percentile(r, 97.5), v_bias_point=1 / p0.removal_ratio - 1, v_bias_upper=1 / np.percentile(r, 97.5) - 1,
                   c_a_g31=p0.c_a * G / 3.1, c_a_g60=p0.c_a * G / 6.0)
        rows.append(row)
    Bt = pd.DataFrame(rows); Bt.to_csv("../results/physval_v13_aalto.csv", index=False); P(Bt.round(3).T.to_string())
    P("\ng_ml: fitted emission per person in mL/s (bootstrap 95 % CI); *_tol: with illustrative tolerances V +-5 %, Q +-10 % (uniform, assumed);"
      "\nq_bias: share by which the measured airflow would have to exceed the effective airflow for the removal ratio to be one (point, and using the upper CI limit);"
      "\nv_bias: relative understatement of the volume with the same effect; c_a_g31, c_a_g60: emission scale against the ends of the reference range 3.1-6.0 mL/s.")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    cols = {"Aalto": "#000000", "ROBOD 3": "#0072B2", "ROBOD 4": "#56B4E9", "ROBOD 5": "#009E73", "SDU 1": "#D55E00", "SDU 2": "#E69F00", "SDU 3": "#CC79A7"}
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for nme in NAMES:
        g = Pf[Pf.room == nme]; ax.plot(g.c_a, 100 * (g.rmse / g.rmse.min() - 1), color=cols[nme], lw=1.2, label=nme)
    ax.axhline(1, color="#7f7f7f", lw=.6, ls="--"); ax.axvline(1, color="#7f7f7f", lw=.5, ls=":"); ax.set_ylim(0, 70); ax.set_xlim(0, 2)
    ax.set_xlabel("emission scale $c_a$ held fixed"); ax.set_ylabel("increase in trajectory RMSE (%)"); ax.legend(fontsize=6.5, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig("../figures/v13_fig_profile.pdf"); fig.savefig("../figures/v13_fig_profile.png", dpi=220)
