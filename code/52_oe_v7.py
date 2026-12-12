"""v7 output-error re-analysis of the 13 rooms (second internal review, reports/23_chatgpt_review_v6.md).
Differences from 45_output_error.py: estimator oe7 (free initial state per segment, explicit bounds and diagnostics);
day-level bootstrap with BOOT resamples (default 1000) in which calendar days are drawn ONCE PER BUILDING and applied to
all its rooms (Aalborg: 6 offices; SDU: 3 rooms), so building-level summaries respect between-room dependence.
Point-estimate extras (rep 0): input alignment shifted by +1 / -1 step; emission coefficient unconstrained;
trajectory RMSE of E1 and OE parameters; Aalto: measured supply CO2 as baseline with and without the dCe/dt term,
per-file fits, and leave-one-day-out trajectory validation.
Outputs: results/oe_v7_boot.csv, results/oe_v7_extras.csv, results/oe_v7_aalto_lodo.csv"""
import os, sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from importlib.util import spec_from_file_location, module_from_spec
import oe7
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = spec_from_file_location("oe45", os.path.join(HERE, "45_output_error.py")); O45 = module_from_spec(spec); spec.loader.exec_module(O45)
B = int(os.environ.get("BOOT", 1000))
NAMES = ["AAL_" + r for r in "ABCDEF"] + ["SDU 1", "SDU 2", "SDU 3", "ROBOD 3", "ROBOD 4", "ROBOD 5", "Aalto"]
building = lambda n: n[:3] if n[:3] in ("AAL", "SDU") else n
_cache = {}; UNIVERSE = {}


def get(name):
    if name not in _cache: _cache[name] = O45.build(name)
    return _cache[name]


def init(u):
    UNIVERSE.update(u)


def scale(meta):
    return 3.6e6 * meta["g"] / meta["V"] if "V" in meta else np.nan


def fits(x, N, Z, seg, dt, a_lb=0.0, shift=0, dce=None, full=False):
    e1N, e10 = oe7.fit_e1(x, N, Z, seg, dt, True), oe7.fit_e1(x, N, Z, seg, dt, False)
    X, NN, ZZ, DC = oe7.pad(x, N, Z, seg, dce); NN, ZZ = oe7.shift_inputs(NN, ZZ, X, shift)
    oeN, iN = oe7.fit(X, NN, ZZ, DC, dt, True, np.r_[max(e1N[0], 1.0), e1N[1:]], a_lb=a_lb, full=True)
    oe0, i0 = oe7.fit(X, NN, ZZ, DC, dt, False, e10, full=True)
    r = lambda p: float(np.sqrt(np.nanmean((oe7.trajectory(p, X, NN, ZZ, DC, dt)[0] - X) ** 2)))
    return e1N, e10, oeN, oe0, iN, i0, (r(e1N) if full else np.nan)


def pack(name, meta, e1N, e10, oeN, oe0, iN, i0, rm_e1, **extra):
    zl = meta["zlabels"]; out = dict(name=name, **extra)
    for tag, pN, p0_ in [("E1", e1N, e10), ("OE", oeN, oe0)]:
        out[f"{tag}_a"] = pN[0]; out[f"{tag}_lam0"] = pN[1]; out[f"{tag}_lam0_noN"] = p0_[0]; out[f"{tag}_c_a"] = pN[0] / scale(meta)
        for j, z in enumerate(zl):
            out[f"{tag}_{z}"] = pN[2 + j]; out[f"{tag}_{z}_noN"] = p0_[1 + j]
    out.update(OE_status=iN["status"], OE_nfev=iN["nfev"], OE_at_bound=iN["at_bound"], OE_rmse=iN["rmse"], OE_rmse_noN=i0["rmse"], OE_at_bound_noN=i0["at_bound"], E1_traj_rmse=rm_e1, n=iN["n"])
    return out


def boot(args):
    name, rep = args
    x, N, Z, seg, dt, meta = get(name); day = meta["day"]
    if rep > 0:
        uni = UNIVERSE[building(name)]; rng = np.random.default_rng([rep, len(uni)])
        pick = rng.choice(uni, len(uni)); rows = {d: np.flatnonzero(day == d) for d in np.unique(day)}
        parts, segs = [], []
        for i, d in enumerate(pick):
            if d in rows:
                m = rows[d]; parts.append(m); segs.append(i * 100000 + seg[m])
        idx = np.concatenate(parts); x, N, Z, seg = x[idx], N[idx], Z[idx], np.concatenate(segs)
    try:
        return pack(name, meta, *fits(x, N, Z, seg, dt, full=(rep == 0)), rep=rep, days=len(np.unique(day)), segments=len(np.unique(seg)))
    except Exception as e:
        return dict(name=name, rep=rep, error=str(e)[:100])


def extras(name):
    x, N, Z, seg, dt, meta = get(name); rows = []
    for tag, kw in [("shift+1", dict(shift=1)), ("shift-1", dict(shift=-1)), ("a_unconstrained", dict(a_lb=-np.inf))]:
        rows.append(pack(name, meta, *fits(x, N, Z, seg, dt, full=True, **kw), variant=tag))
    if name == "Aalto":
        d = meta["frame"]
        for f in sorted(d.file.unique()):
            m = (d.file == f).values
            rows.append(pack(name, meta, *fits(x[m], N[m], Z[m], seg[m], dt, full=True), variant="file:" + f, Qmean=float(d.Q[m].mean()), Nmean=float(d.N[m].mean()), hours=float(m.sum() / 60)))
        m = np.isfinite(d.Cout.values); xs = (d.C - d.Cout).values
        rows.append(pack(name, meta, *fits(x[m], N[m], Z[m], seg[m], dt, full=True), variant="p02 baseline, rows with supply CO2"))
        rows.append(pack(name, meta, *fits(xs[m], N[m], Z[m], seg[m], dt, full=True), variant="supply baseline, excess form without dCe/dt"))
        rows.append(pack(name, meta, *fits(xs[m], N[m], Z[m], seg[m], dt, dce=d.Cout.values[m], full=True), variant="supply baseline, with dCe/dt (absolute form)"))
    return rows


def lodo(day_held):
    x, N, Z, seg, dt, meta = get("Aalto"); day = meta["day"]; te = day == day_held; tr = ~te
    e1N, e10, oeN, oe0, iN, i0, _ = fits(x[tr], N[tr], Z[tr], seg[tr], dt)
    full = fits(x, N, Z, seg, dt)[2]
    X, NN, ZZ, DC = oe7.pad(x[te], N[te], Z[te], seg[te]); x0 = X[:, 0]
    r = lambda p: float(np.sqrt(np.nanmean((oe7.trajectory(p, X, NN, ZZ, DC, dt, x0=x0)[0] - X) ** 2)))
    return dict(day=day_held, n=int(te.sum()), sd_x=float(np.nanstd(x[te])), mean_N=float(N[te].mean()), rmse_heldout=r(oeN), rmse_insample=r(full), rmse_e1_heldout=r(e1N),
                rmse_flat=float(np.sqrt(np.nanmean((X - x0[:, None]) ** 2))), c_a=oeN[0] / scale(meta), k=oeN[2], lam0=oeN[1])


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else NAMES
    uni = {}
    for n in names: uni.setdefault(building(n), set()).update(get(n)[5]["day"])
    uni = {k: np.array(sorted(v)) for k, v in uni.items()}; init(uni)
    P = int(os.environ.get("NPROC", 11))
    with Pool(P, initializer=init, initargs=(uni,)) as pool:
        E = [r for rr in pool.map(extras, names, chunksize=1) for r in rr]; pd.DataFrame(E).to_csv("../results/oe_v7_extras.csv", index=False); print("extras done", flush=True)
        if "Aalto" in names:
            L = pool.map(lodo, list(uni["Aalto"]), chunksize=1); pd.DataFrame(L).to_csv("../results/oe_v7_aalto_lodo.csv", index=False); print("lodo done", flush=True)
        jobs = [(n, r) for r in range(B + 1) for n in names]; res = []
        for i, o in enumerate(pool.imap_unordered(boot, jobs, chunksize=4)):
            res.append(o)
            if i % 500 == 0: pd.DataFrame(res).to_csv("../results/oe_v7_boot.csv", index=False); print("boot", i, len(jobs), flush=True)
    pd.DataFrame(res).to_csv("../results/oe_v7_boot.csv", index=False); print("ALL DONE", flush=True)
