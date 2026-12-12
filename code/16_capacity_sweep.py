"""Post-review robustness (NOT pre-specified): capacity / tuning sweep for the nonlinear models.
Question: does the real-minus-noise difference, and the comparison with ridge, depend on model capacity?
All configurations are reported; none is selected on test data.
Transfers: VF->VA and VA->VF (discovery -> confirmation, as in the main study) and all 12 rooms -> external.
Horizons 15 and 60 min. Worlds: real, phase-randomised (3 seeds). GRU: 3 seeds in both worlds."""
import sys, json
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from prep import grid
from fc import samples, stack, feats, phase_randomized
from ext import load_ext

torch.set_num_threads(4)
DISC, PURGE = 0.60, 36
HGB = {
    "hgb_default": dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0),
    "hgb_small": dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=1.0),
    "hgb_large": dict(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, l2_regularization=1.0),
    "hgb_earlystop": dict(max_iter=2000, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=True,
                          validation_fraction=0.15, n_iter_no_change=20),
}
GRU = {"gru_32x1_15ep": (32, 1, 15), "gru_64x2_40ep": (64, 2, 40)}


def gru_fp(Str, Ste, seed, hidden, layers, epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    def prep(S):
        rel = (S["X"] - S["last"][:, None]) / 100.0; lvl = (S["last"][:, None] - 400.0) / 400.0
        return torch.tensor(np.stack([rel, np.repeat(lvl, rel.shape[1], 1)], -1), dtype=torch.float32)
    Xtr, Xte = prep(Str), prep(Ste); ytr = torch.tensor((Str["y"] - Str["last"]) / 100.0, dtype=torch.float32)
    gru = torch.nn.GRU(2, hidden, num_layers=layers, batch_first=True); head = torch.nn.Linear(hidden, 1)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=1e-3); n = len(ytr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]; out, _ = gru(Xtr[b]); loss = ((head(out[:, -1]).squeeze(1) - ytr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        P = []
        for i in range(0, len(Xte), 4096):
            out, _ = gru(Xte[i:i + 4096]); P.append(head(out[:, -1]).squeeze(1).numpy())
    return np.concatenate(P) * 100.0 + Ste["last"]


G = grid(); rooms = sorted(G); E, _ = load_ext()
disc, conf, full = {}, {}, {}
for r in rooms:
    x = G[r]; n = int(len(x) * DISC); c = x.co2.values.astype(float)
    disc[r] = (c[:n], x.index[:n]); conf[r] = (c[n + PURGE:], x.index[n + PURGE:]); full[r] = (c, x.index)


def ext_test(h):
    parts = []
    for seg, g in E.groupby("segment"):
        s = g.set_index("Datetime").co2; s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
        for off in range(5):
            z = s.iloc[off::5]; S = samples(z.values.astype(float), z.index, h, seg)
            if S is not None and len(S["y"]): parts.append(S)
    return {k: (np.concatenate([p[k] for p in parts]) if k != "t" else np.concatenate([p[k].values for p in parts])) for k in parts[0]}


import os
RESUME = os.environ.get("RESUME") == "1"   # added after the first run was interrupted: skip combinations already in the table
rows = pd.read_csv("../results/capacity_sweep.csv").to_dict("records") if RESUME else []
DONE = {(r["h"], r["transfer"], r["world"], int(r["seed"]), r["model"]) for r in rows}
preds = []
for h in [3, 12]:
    tests = {"VF->VA": stack([samples(*conf[r], h, r) for r in rooms if r.startswith("VA")]),
             "VA->VF": stack([samples(*conf[r], h, r) for r in rooms if r.startswith("VF")]), "all->ext": ext_test(h)}
    trains = {"VF->VA": {r: disc[r] for r in rooms if r.startswith("VF")}, "VA->VF": {r: disc[r] for r in rooms if r.startswith("VA")}, "all->ext": full}
    for tr_name, tr in trains.items():
        TEST = tests[tr_name]
        for world in ["real", "phase"]:
            for seed in range(3):
                rng = np.random.default_rng(3000 + seed)
                Sw = stack([samples(c if world == "real" else phase_randomized(c, rng), idx, h, r) for r, (c, idx) in tr.items()])
                Xtr, Xte = feats(Sw, "lags"), feats(TEST, "lags"); ytr = Sw["y"] - Sw["last"]
                jobs = []
                if not (world == "real" and seed > 0):
                    jobs.append(("ridge", lambda: Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte) + TEST["last"]))
                    for name, kw in HGB.items():
                        jobs.append((name, lambda kw=kw: HistGradientBoostingRegressor(random_state=seed, **kw).fit(Xtr, ytr).predict(Xte) + TEST["last"]))
                for name, (hid, lay, ep) in GRU.items():
                    jobs.append((name, lambda hid=hid, lay=lay, ep=ep: gru_fp(Sw, TEST, seed, hid, lay, ep)))
                for name, fn in jobs:
                    if (h * 5, tr_name, world, seed, name) in DONE:
                        continue
                    p = fn(); e = TEST["y"] - p; e0 = TEST["y"] - TEST["last"]
                    r = dict(h=h * 5, transfer=tr_name, world=world, seed=seed, model=name, skill=float(1 - (e ** 2).mean() / (e0 ** 2).mean()))
                    rows.append(r); print(json.dumps(r)); sys.stdout.flush()
                    preds.append(pd.DataFrame(dict(unit=TEST["room"], t=TEST["t"], y=TEST["y"], last=TEST["last"], p=p, h=h * 5, transfer=tr_name, world=world, seed=seed, model=name)))
    pd.DataFrame(rows).to_csv("../results/capacity_sweep.csv", index=False)
pd.concat(preds).to_csv("../results/capacity_sweep_preds%s.csv.gz" % ("_resume" if RESUME else ""), index=False)
