"""Y1: train on the 12 Castellon classrooms (real vs phase-randomised), test on the six Aalborg offices.
Protocol: reports/07c_aalborg_protocol.md. Run once. Derived from 12_ext_forecast.py; models identical."""
import sys, json
import numpy as np, pandas as pd, torch
from prep import grid
from fc import samples, stack, fit_predict, phase_randomized
from aal import load_aal

torch.set_num_threads(4)
H = [1, 3, 6, 12]
A = load_aal()


def gru_fit_predict(Str, Ste, seed):          # identical to 07_confirm_forecast.py
    torch.manual_seed(seed); np.random.seed(seed)
    def prep(S):
        rel = (S["X"] - S["last"][:, None]) / 100.0
        lvl = (S["last"][:, None] - 400.0) / 400.0
        return torch.tensor(np.stack([rel, np.repeat(lvl, rel.shape[1], 1)], -1), dtype=torch.float32)
    Xtr, Xte = prep(Str), prep(Ste)
    ytr = torch.tensor((Str["y"] - Str["last"]) / 100.0, dtype=torch.float32)
    gru = torch.nn.GRU(2, 32, batch_first=True); head = torch.nn.Linear(32, 1)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=1e-3)
    n = len(ytr)
    for ep in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            out, _ = gru(Xtr[b]); loss = ((head(out[:, -1]).squeeze(1) - ytr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():                    # chunked inference (test set is large); same model
        P = []
        for i in range(0, len(Xte), 8192):
            out, _ = gru(Xte[i:i + 8192]); P.append(head(out[:, -1]).squeeze(1).numpy())
        p = np.concatenate(P) * 100.0
    return p + Ste["last"]


G = grid(); rooms = sorted(G)
train = {r: (G[r].co2.values.astype(float), G[r].index) for r in rooms}
preds = []
for h in H:
    parts = []
    for room, x in A.items():
        S = samples(x.co2.values.astype(float), x.index, h, room)
        if S is not None and len(S["y"]):
            parts.append(S)
    TEST = {k: (np.concatenate([p[k] for p in parts]) if k != "t" else np.concatenate([p[k].values for p in parts])) for k in parts[0]}
    print("h", h, "test windows", len(TEST["y"]), "rooms", len(set(TEST["room"]))); sys.stdout.flush()
    for world, seeds in [("real", [0, 1, 2]), ("phase", [0, 1, 2])]:
        for seed in seeds:
            rng = np.random.default_rng(2000 + seed)
            Sw = stack([samples(c if world == "real" else phase_randomized(c, rng), idx, h, r) for r, (c, idx) in train.items()])
            for model in ["ridge", "hgb", "gru"]:
                if world == "real" and model != "gru" and seed > 0:
                    continue                      # deterministic given the data
                p = gru_fit_predict(Sw, TEST, seed) if model == "gru" else fit_predict(model, Sw, TEST, "lags", seed=seed)
                d = pd.DataFrame(dict(room=TEST["room"], week=pd.DatetimeIndex(TEST["t"]).strftime("%G-%V"),
                                      se=(TEST["y"] - p) ** 2, se0=(TEST["y"] - TEST["last"]) ** 2))
                d = d.groupby(["room", "week"], as_index=False).agg(se=("se", "sum"), se0=("se0", "sum"), n=("se", "size"))
                d["h"] = h; d["world"] = world; d["model"] = model; d["seed"] = seed; preds.append(d)   # room-week sums
                e = TEST["y"] - p; e0 = TEST["y"] - TEST["last"]
                print(json.dumps(dict(h=h, world=world, model=model, seed=seed, skill=round(float(1 - (e**2).mean() / (e0**2).mean()), 4)))); sys.stdout.flush()
pd.concat(preds).to_csv("../results/aal_forecast_roomweek.csv", index=False)
