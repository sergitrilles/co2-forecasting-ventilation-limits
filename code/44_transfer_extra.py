"""Post-review ML experiments (run on the elcano GPU workspace). Protocol: reports/07f_estimator_protocol.md, part B.
 1. IAAFT training world for the external transfers (12 Castellon rooms -> UPC, -> Aalborg).
 2. Leave-one-institution-out within UPC (train on the other institutions, real vs phase vs IAAFT).
 3. Leave-one-office-out within Aalborg (train on 5 offices, test on the 6th).
Models and settings identical to the main study (ridge; HGB default; GRU 32x1, 15 epochs; 3 seeds).
Output: per test unit and ISO week, sums of squared and absolute errors of the model and of persistence."""
import sys, json, numpy as np, pandas as pd, torch
from prep import grid
from fc import samples, stack, fit_predict, phase_randomized, iaaft
from ext import load_ext
from aal import load_aal

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(8)
print("device", DEV, flush=True)


def gru_fp(Str, Ste, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    def prep(S):
        rel = (S["X"] - S["last"][:, None]) / 100.0; lvl = (S["last"][:, None] - 400.0) / 400.0
        return torch.tensor(np.stack([rel, np.repeat(lvl, rel.shape[1], 1)], -1), dtype=torch.float32)
    Xtr = prep(Str).to(DEV); ytr = torch.tensor((Str["y"] - Str["last"]) / 100.0, dtype=torch.float32, device=DEV)
    gru = torch.nn.GRU(2, 32, batch_first=True).to(DEV); head = torch.nn.Linear(32, 1).to(DEV)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=1e-3); n = len(ytr)
    for ep in range(15):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 512):
            b = perm[i:i + 512]; out, _ = gru(Xtr[b]); loss = ((head(out[:, -1]).squeeze(1) - ytr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    Xte = prep(Ste); P = []
    with torch.no_grad():
        for i in range(0, len(Xte), 16384):
            out, _ = gru(Xte[i:i + 16384].to(DEV)); P.append(head(out[:, -1]).squeeze(1).cpu().numpy())
    return np.concatenate(P) * 100.0 + Ste["last"]


def run(model, Str, Ste, seed):
    return gru_fp(Str, Ste, seed) if model == "gru" else fit_predict(model, Str, Ste, "lags", seed=seed)


WORLD = {"real": None, "phase": phase_randomized, "iaaft": iaaft}
rows = []


def record(exp, test_unit_of, TEST, p, **k):
    d = pd.DataFrame(dict(unit=test_unit_of(TEST), week=pd.DatetimeIndex(TEST["t"]).strftime("%G-%V"),
                          se=(TEST["y"] - p) ** 2, se0=(TEST["y"] - TEST["last"]) ** 2,
                          ae=np.abs(TEST["y"] - p), ae0=np.abs(TEST["y"] - TEST["last"])))
    d = d.groupby(["unit", "week"], as_index=False).agg(se=("se", "sum"), se0=("se0", "sum"), ae=("ae", "sum"), ae0=("ae0", "sum"), n=("se", "size"))
    for a, b in k.items(): d[a] = b
    d["exp"] = exp; rows.append(d)
    e, e0 = TEST["y"] - p, TEST["y"] - TEST["last"]
    print(json.dumps(dict(exp=exp, **k, skill=round(float(1 - (e ** 2).mean() / (e0 ** 2).mean()), 4))), flush=True)


def world_series(c, world, rng):
    f = WORLD[world]
    return c if f is None else f(c, rng)


# ---------------- data
G = grid(); cast = {r: (G[r].co2.values.astype(float), G[r].index) for r in sorted(G)}
E, _ = load_ext(); A = load_aal()
upc = {}
for seg, g in E.groupby("segment"):
    s = g.set_index("Datetime").co2; s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min"))
    upc[seg] = (s, g.site.iloc[0])
aal = {r: (x.co2.values.astype(float), x.index) for r, x in A.items()}


def upc_samples(keys, h, world=None, rng=None):
    parts = []
    for k in keys:
        s, _ = upc[k]
        for off in range(5):
            z = s.iloc[off::5]; c = z.values.astype(float)
            if world not in (None, "real"):
                if np.isfinite(c).sum() < 30: continue
                c = world_series(c, world, rng)
            S = samples(c, z.index, h, k)
            if S is not None and len(S["y"]): parts.append(S)
    return stack(parts) if parts else None


site_of = lambda T: np.array([upc[k][1] for k in T["room"]])
H = [1, 3, 6, 12]
# ---------------- 1. IAAFT world for external transfers
for h in H:
    TU = upc_samples(list(upc), h); TA = stack([samples(c, idx, h, r) for r, (c, idx) in aal.items()])
    for seed in range(3):
        rng = np.random.default_rng(5000 + seed)
        Str = stack([samples(world_series(c, "iaaft", rng), idx, h, r) for r, (c, idx) in cast.items()])
        for model in ["ridge", "hgb", "gru"]:
            record("ext_iaaft_upc", site_of, TU, run(model, Str, TU, seed), h=h, model=model, world="iaaft", seed=seed)
            record("ext_iaaft_aal", lambda T: T["room"], TA, run(model, Str, TA, seed), h=h, model=model, world="iaaft", seed=seed)
    pd.concat(rows).to_csv("../results/transfer_extra.csv.gz", index=False)
# ---------------- 2. leave-one-institution-out within UPC
sites = sorted(set(v[1] for v in upc.values()))
for h in [1, 3, 6]:
    for held in sites:
        test_keys = [k for k, v in upc.items() if v[1] == held]; train_keys = [k for k, v in upc.items() if v[1] != held]
        TE = upc_samples(test_keys, h)
        if TE is None or len(TE["y"]) < 50: continue
        for world in ["real", "phase", "iaaft"]:
            for seed in (range(1) if world == "real" else range(3)):
                rng = np.random.default_rng(6000 + seed)
                TR = upc_samples(train_keys, h, world, rng)
                for model in ["ridge", "hgb", "gru"]:
                    s_eff = seed if world != "real" else 0
                    if world == "real" and model == "gru":
                        for gs in range(3): record("upc_loio", site_of, TE, run(model, TR, TE, gs), h=h, model=model, world=world, seed=gs, held=held)
                    else:
                        record("upc_loio", site_of, TE, run(model, TR, TE, s_eff), h=h, model=model, world=world, seed=s_eff, held=held)
    pd.concat(rows).to_csv("../results/transfer_extra.csv.gz", index=False)
# ---------------- 3. leave-one-office-out within Aalborg
for h in H:
    for held in sorted(aal):
        TE = samples(*aal[held], h, held)
        for world in ["real", "phase", "iaaft"]:
            for seed in (range(1) if world == "real" else range(3)):
                rng = np.random.default_rng(7000 + seed)
                TR = stack([samples(world_series(c, world, rng) if world != "real" else c, idx, h, r) for r, (c, idx) in aal.items() if r != held])
                for model in ["ridge", "hgb", "gru"]:
                    if world == "real" and model == "gru":
                        for gs in range(3): record("aal_looo", lambda T: T["room"], TE, run(model, TR, TE, gs), h=h, model=model, world=world, seed=gs, held=held)
                    else:
                        record("aal_looo", lambda T: T["room"], TE, run(model, TR, TE, seed if world != "real" else 0), h=h, model=model, world=world, seed=seed if world != "real" else 0, held=held)
    pd.concat(rows).to_csv("../results/transfer_extra.csv.gz", index=False)
print("ALL DONE", flush=True)
