"""CONFIRMATORY forecasting experiments C1-C4 (protocol: reports/07_experimental_protocol.md).
Run once. Saves per-sample predictions so that all statistics can be recomputed."""
import sys, json
import numpy as np, pandas as pd, torch
from prep import grid
from fc import samples, stack, fit_predict, feats, phase_randomized, iaaft, time_reversed, HORIZONS

DISC, PURGE = 0.60, 36
torch.set_num_threads(4)
G = grid(); rooms = sorted(G)
disc, conf = {}, {}
for r in rooms:
    x = G[r]; n = int(len(x) * DISC)
    disc[r] = dict(co2=x.co2.values[:n].astype(float), temp=x.temp.values[:n].astype(float), idx=x.index[:n])
    conf[r] = dict(co2=x.co2.values[n + PURGE:].astype(float), idx=x.index[n + PURGE:])


def temp_world(d, rng=None):
    t = pd.Series(d["temp"]).values
    c = d["co2"]
    z = (t - np.nanmean(t)) / np.nanstd(t)
    return z * np.nanstd(c) + np.nanmean(c)


WORLDS = {"real": (None, 1), "phase": (phase_randomized, 5), "iaaft": (iaaft, 5), "reversed": (time_reversed, 1), "temperature": ("temp", 1)}


def gru_fit_predict(Str, Ste, seed):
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


def run(model, Str, Ste, kind="lags", seed=0):
    if model == "gru":
        return gru_fit_predict(Str, Ste, seed)
    return fit_predict(model, Str, Ste, kind, seed=seed)


preds = []
def save(tag, S, p, h, **k):
    d = pd.DataFrame(dict(room=S["room"], t=S["t"], y=S["y"], last=S["last"], p=p)); d["h"] = h; d["tag"] = tag
    for a, b in k.items(): d[a] = b
    preds.append(d); e = S["y"] - p; e0 = S["y"] - S["last"]
    print(json.dumps(dict(tag=tag, h=h, **k, skill=round(float(1 - (e**2).mean() / (e0**2).mean()), 4)))); sys.stdout.flush()


sub = lambda S, m: {k: v[m] for k, v in S.items()}
for h in HORIZONS:
    Sd = {r: samples(disc[r]["co2"], disc[r]["idx"], h, r) for r in rooms}
    Sc = {r: samples(conf[r]["co2"], conf[r]["idx"], h, r) for r in rooms}
    TEST = stack(Sc.values())
    sch = lambda S, s: np.char.startswith(S["room"].astype(str), s)
    # ---- C1/C2: worlds x models, leave-one-school-out, test on real confirmation data
    for wname, (fn, nseed) in WORLDS.items():
        for seed in range(nseed):
            rng = np.random.default_rng(1000 + seed)
            Sw = {}
            for r in rooms:
                c = disc[r]["co2"]
                cs = c if fn is None else (temp_world(disc[r]) if fn == "temp" else fn(c, rng))
                Sw[r] = samples(cs, disc[r]["idx"], h, r)
            for model in ["ridge", "hgb", "gru"]:
                if model == "gru" and wname in ("iaaft",) and seed > 1:
                    continue
                P = np.full(len(TEST["y"]), np.nan)
                for s in ("VF", "VA"):
                    tr = stack([Sw[r] for r in rooms if not r.startswith(s)])
                    m = sch(TEST, s)
                    P[m] = run(model, tr, sub(TEST, m), seed=seed)
                save("world", TEST, P, h, world=wname, model=model, seed=seed, kind="lags")
    # ---- C3/C4: clock features, same-rooms vs LOSO; random row split inside discovery
    ALLd = stack(Sd.values())
    for kind in ["lags", "lags+clock"]:
        p = run("hgb", ALLd, TEST, kind); save("same_rooms", TEST, p, h, model="hgb", kind=kind, world="real", seed=0)
        if kind == "lags+clock":
            P = np.full(len(TEST["y"]), np.nan)
            for s in ("VF", "VA"):
                m = sch(TEST, s); P[m] = run("hgb", sub(ALLd, ~sch(ALLd, s)), sub(TEST, m), kind)
            save("loso_clock", TEST, P, h, model="hgb", kind=kind, world="real", seed=0)
        rng = np.random.default_rng(0); te = rng.random(len(ALLd["y"])) < 0.2
        p = run("hgb", sub(ALLd, ~te), sub(ALLd, te), kind); save("random_split", sub(ALLd, te), p, h, model="hgb", kind=kind, world="real", seed=0)
pd.concat(preds).to_parquet("../results/confirm_forecast_preds.parquet") if False else pd.concat(preds).to_csv("../results/confirm_forecast_preds.csv.gz", index=False)
