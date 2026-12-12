"""X1: train on the 12 Castellon classrooms (real vs phase-randomised), test on external institutions.
Protocol: reports/07b_external_validation_protocol.md. Run once."""
import sys, json
import numpy as np, pandas as pd, torch
from prep import grid
from fc import samples, stack, fit_predict, phase_randomized
from ext import load_ext

torch.set_num_threads(4)
H = [1, 3, 6, 12]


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
    with torch.no_grad():
        out, _ = gru(Xte); p = head(out[:, -1]).squeeze(1).numpy() * 100.0
    return p + Ste["last"]


G = grid(); rooms = sorted(G)
train = {r: (G[r].co2.values.astype(float), G[r].index) for r in rooms}
E, _ = load_ext()
preds = []
for h in H:
    parts = []
    for seg, g in E.groupby("segment"):
        s = g.set_index("Datetime").co2
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
        for off in range(5):
            z = s.iloc[off::5]
            S = samples(z.values.astype(float), z.index, h, seg)
            if S is not None and len(S["y"]):
                S["off"] = np.full(len(S["y"]), off); parts.append(S)
    TEST = {k: (np.concatenate([p[k] for p in parts]) if k != "t" else np.concatenate([p[k].values for p in parts])) for k in parts[0]}
    print("h", h, "test windows", len(TEST["y"]), "segments", len(set(TEST["room"]))); sys.stdout.flush()
    for world, seeds in [("real", [0, 1, 2]), ("phase", [0, 1, 2])]:
        for seed in seeds:
            rng = np.random.default_rng(2000 + seed)
            Sw = stack([samples(c if world == "real" else phase_randomized(c, rng), idx, h, r) for r, (c, idx) in train.items()])
            for model in ["ridge", "hgb", "gru"]:
                if world == "real" and model != "gru" and seed > 0:
                    continue                      # deterministic given the data
                p = gru_fit_predict(Sw, TEST, seed) if model == "gru" else fit_predict(model, Sw, TEST, "lags", seed=seed)
                d = pd.DataFrame(dict(segment=TEST["room"], t=TEST["t"], y=TEST["y"], last=TEST["last"], p=p))
                d["h"] = h; d["world"] = world; d["model"] = model; d["seed"] = seed; preds.append(d)
                e = TEST["y"] - p; e0 = TEST["y"] - TEST["last"]
                print(json.dumps(dict(h=h, world=world, model=model, seed=seed, skill=round(float(1 - (e**2).mean() / (e0**2).mean()), 4)))); sys.stdout.flush()
pd.concat(preds).to_csv("../results/ext_forecast_preds.csv.gz", index=False)
