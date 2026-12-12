"""POST HOC: empty-room decay rates (Proposition 4b: with s = 0, lambda = -dlog x/dt) versus the steady-state excess per
person. Uses 1-min filled data. A decay segment: N == 0 for >= 40 min after a period with N >= 5, damper constant
(within 5 %), excess at start >= 80 ppm; lambda from a log-linear fit over the first 40 min (excess must stay > 10 ppm)."""
import numpy as np, pandas as pd
ns = {"__file__": __file__}; exec(compile(open("23_sdu_magnitude.py", encoding="utf-8").read().split("\nR = run()")[0], "m", "exec"), ns)
load, VOL, G = ns["load"], ns["VOL"], ns["G_REF"]
rows = []
for room in (1, 2, 3):
    X = load(room, "co2").join(load(room, "occupant_count")[["occupant_count"]]).join(load(room, "vav")[["vav"]])
    X = X.rename(columns={"co2": "C", "occupant_count": "N", "vav": "D"}).reset_index().sort_values(["DayId", "minute"])
    for d, g in X.groupby("DayId"):
        g = g.reset_index(drop=True); ce = g.C.quantile(.02); x = (g.C - ce).values; N = g.N.values; D = g.D.values
        i = 1
        while i < len(g) - 40:
            if N[i] == 0 and N[i - 1] > 0 and N[max(0, i - 30):i].max() >= 5 and (N[i:i + 40] == 0).all() and np.ptp(D[i:i + 40]) <= 5 and x[i] >= 80 and (x[i:i + 40] > 10).all():
                t = np.arange(40) / 60.0; lam = -np.polyfit(t, np.log(x[i:i + 40]), 1)[0]
                pre = slice(max(0, i - 30), i); Npre = N[pre].mean(); xpre = x[pre].mean()
                rows.append(dict(room=room, day=d, minute=int(g.minute[i]), lam=lam, damper=D[i], N_pre=Npre, x_pre=xpre,
                                 g_implied_mLs=lam * xpre * VOL[room] / Npre / 3.6e6 * 1000))
                i += 40
            else:
                i += 1
E = pd.DataFrame(rows); E.to_csv("../results/sdu_empty_decay.csv", index=False)
print(E.groupby("room").agg(events=("lam", "size"), lam_med=("lam", "median"), lam_q25=("lam", lambda v: v.quantile(.25)), lam_q75=("lam", lambda v: v.quantile(.75)),
                            damper_med=("damper", "median"), N_pre=("N_pre", "median"), x_pre=("x_pre", "median"), g_implied_med=("g_implied_mLs", "median")).round(3).to_string())
