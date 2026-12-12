"""POST HOC (v13, third internal review): more independent surrogate realisations for the cross-school comparison.
Same data split, models and settings as 07_confirm_forecast.py (leave-one-school-out, test on the real confirmation
partition; surrogate seed s uses numpy Generator(1000 + s), so seeds 0-4 repeat the original surrogates).
Seeds: 30 for ridge and gradient-boosted trees at all five horizons, phase and IAAFT surrogates; 10 for the GRU at 15 and
60 minutes, for phase and IAAFT surrogates and for real data (the GRU seed also sets the training initialisation).
Output: results/seeds_v13_units.csv with squared errors summed per room-day (room, local date of the forecast origin)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from multiprocessing import Pool
from importlib.util import spec_from_file_location, module_from_spec

NS, NG, GRU_H = int(os.environ.get("SEEDS", 30)), int(os.environ.get("GRU_SEEDS", 10)), (3, 12)
_st = {}


def setup():
    if _st: return _st
    import torch
    from prep import grid
    from fc import samples, stack, fit_predict, phase_randomized, iaaft, HORIZONS
    torch.set_num_threads(1)
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_confirm_forecast.py"), encoding="utf-8").read()
    ns = {}; exec(compile(src.split("def gru_fit_predict")[0].split("DISC, PURGE")[0] + "def gru_fit_predict" + src.split("def gru_fit_predict")[1].split("def run(")[0], "g", "exec"), ns)
    G = grid(); rooms = sorted(G); disc, conf = {}, {}
    for r in rooms:
        x = G[r]; n = int(len(x) * 0.60)
        disc[r] = dict(co2=x.co2.values[:n].astype(float), idx=x.index[:n]); conf[r] = dict(co2=x.co2.values[n + 36:].astype(float), idx=x.index[n + 36:])
    _st.update(rooms=rooms, disc=disc, conf=conf, samples=samples, stack=stack, fit_predict=fit_predict, gru=ns["gru_fit_predict"],
               fn=dict(real=None, phase=phase_randomized, iaaft=iaaft))
    return _st


def task(a):
    h, world, seed = a; S = setup(); rooms, stack, samples = S["rooms"], S["stack"], S["samples"]
    TEST = stack([samples(S["conf"][r]["co2"], S["conf"][r]["idx"], h, r) for r in rooms])
    rng = np.random.default_rng(1000 + seed); fn = S["fn"][world]
    Sw = {r: samples(S["disc"][r]["co2"] if fn is None else fn(S["disc"][r]["co2"], rng), S["disc"][r]["idx"], h, r) for r in rooms}
    models = (["ridge", "hgb"] if (world != "real" or seed == 0) else []) + (["gru"] if (h in GRU_H and seed < NG) else [])
    sch = lambda s: np.char.startswith(TEST["room"].astype(str), s); out = []
    day = pd.Series(pd.to_datetime(TEST["t"])).dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%m%d").values
    for model in models:
        P = np.full(len(TEST["y"]), np.nan)
        for s in ("VF", "VA"):
            tr = stack([Sw[r] for r in rooms if not r.startswith(s)]); m = sch(s); te = {k: v[m] for k, v in TEST.items()}
            P[m] = S["gru"](tr, te, seed) if model == "gru" else S["fit_predict"](model, tr, te, "lags", seed=seed)
        d = pd.DataFrame(dict(room=TEST["room"], day=day, se=(TEST["y"] - P) ** 2, se0=(TEST["y"] - TEST["last"]) ** 2, n=1))
        d = d.groupby(["room", "day"], as_index=False).sum(); d["h"] = h; d["world"] = world; d["model"] = model; d["seed"] = seed; out.append(d)
    return pd.concat(out) if out else None


if __name__ == "__main__":
    tasks = [(h, w, s) for h in (1, 3, 6, 12, 24) for w in ("phase", "iaaft") for s in range(NS)]
    tasks += [(h, "real", s) for h in (1, 3, 6, 12, 24) for s in range(NG if h in GRU_H else 1)]
    tasks.sort(key=lambda a: -(a[0] in GRU_H and a[2] < NG))            # GRU tasks first (slowest)
    res = []
    with Pool(int(os.environ.get("NPROC", 9))) as pool:
        for i, d in enumerate(pool.imap_unordered(task, tasks)):
            if d is not None: res.append(d)
            if i % 20 == 0: print(i, "/", len(tasks), flush=True)
    pd.concat(res).to_csv("../results/seeds_v13_units.csv", index=False); print("done", len(tasks))
