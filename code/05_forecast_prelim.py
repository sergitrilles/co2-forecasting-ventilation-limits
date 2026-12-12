"""Preliminary experiments H2/H3 (EXPLORATORY; uses only the discovery partition).

Discovery partition = first 60 % of each room's record (chronological). The last 40 % of every
room is NOT touched here (reserved for confirmation).

E-A  Split protocol: random-row vs blocked-chronological vs leave-one-room-out vs leave-one-school-out.
E-B  Feature ablation: clock-only vs lags vs lags+clock, against persistence.
E-C  Surrogate-world training: models trained on phase-randomised / IAAFT / time-reversed versions of
     the training rooms, tested on REAL held-out data.
"""
import json, sys
import numpy as np, pandas as pd
from prep import grid
from fc import samples, stack, fit_predict, metrics, phase_randomized, iaaft, time_reversed, HORIZONS

DISC = 0.60
G = grid()
rooms = sorted(G)
series = {}
for r in rooms:
    x = G[r]
    n = int(len(x) * DISC)
    series[r] = (x.co2.values[:n].astype(float), x.index[:n])

out = []
def rec(**k):
    out.append(k); print(json.dumps(k)); sys.stdout.flush()

for h in HORIZONS:
    S = {r: samples(series[r][0], series[r][1], h, r) for r in rooms}
    ALL = stack(S.values())
    n = len(ALL["y"])
    # ---------- E-A/E-B
    def sub(S_, m): return {k: v[m] for k, v in S_.items()}
    # random row split
    rng = np.random.default_rng(0)
    te = rng.random(n) < 0.2
    # blocked: last 25 % of each room's discovery samples
    blk = np.zeros(n, bool)
    for r in rooms:
        idx = np.flatnonzero(ALL["room"] == r)
        blk[idx[int(len(idx) * .75):]] = True
    # purge: remove from training samples whose windows overlap the test block (gap of L+h steps)
    for name, mask in [("random", te), ("blocked", blk)]:
        tr = ~mask
        if name == "blocked":
            for r in rooms:
                idx = np.flatnonzero(ALL["room"] == r)
                cut = idx[int(len(idx) * .75)]
                tr[max(cut - 12 - h, idx[0]):cut] = False
        for model, kind in [("hgb", "lags"), ("hgb", "clock"), ("hgb", "lags+clock"), ("ridge", "lags")]:
            p = fit_predict(model, sub(ALL, tr), sub(ALL, mask), kind)
            rec(exp="split", split=name, h=h, model=model, kind=kind, **metrics(ALL["y"][mask], p, ALL["last"][mask]))
    for name, groups in [("LORO", [[r] for r in rooms]), ("LOSO", [[r for r in rooms if r.startswith(s)] for s in ("VF", "VA")])]:
        for model, kind in [("hgb", "lags"), ("hgb", "lags+clock"), ("ridge", "lags")]:
            P = np.full(n, np.nan)
            for g in groups:
                m = np.isin(ALL["room"], g)
                P[m] = fit_predict(model, sub(ALL, ~m), sub(ALL, m), kind)
            rec(exp="split", split=name, h=h, model=model, kind=kind, **metrics(ALL["y"], P, ALL["last"]))
            # per-room skill
            for r in rooms:
                m = ALL["room"] == r
                rec(exp="split_room", split=name, h=h, model=model, kind=kind, room=r, **metrics(ALL["y"][m], P[m], ALL["last"][m]))
    # ---------- E-C surrogate-world training, leave-one-school-out test on real data
    for sname, fn in [("real", None), ("phase", phase_randomized), ("iaaft", iaaft), ("reversed", time_reversed)]:
        for seed in range(3 if fn not in (None, time_reversed) else 1):
            rng = np.random.default_rng(100 + seed)
            Ssur = {}
            for r in rooms:
                c, idx = series[r]
                cs = c if fn is None else fn(c, rng)
                Ssur[r] = samples(cs, idx, h, r)
            for model in ["hgb", "ridge"]:
                P = np.full(n, np.nan)
                for sch in ("VF", "VA"):
                    tr = stack([Ssur[r] for r in rooms if not r.startswith(sch)])
                    m = np.char.startswith(ALL["room"].astype(str), sch)
                    P[m] = fit_predict(model, tr, sub(ALL, m), "lags", seed=seed)
                rec(exp="surrogate", world=sname, seed=seed, h=h, model=model, **metrics(ALL["y"], P, ALL["last"]))
pd.DataFrame(out).to_csv("../results/prelim_forecast.csv", index=False)
