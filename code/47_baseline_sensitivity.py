"""Baseline sensitivity (post-review; protocol reports/07f_estimator_protocol.md, part D).
The excess concentration x = C - C_e depends on the assumed outdoor/background level C_e. For every room with a
ventilation analysis, C_e is shifted by delta in {-100, -50, -20, 0, +20, +50, +100} ppm (x -> x - delta) and the
E1 and output-error (OE) fits with N are repeated, together with E1 without N. Point estimates only."""
import os, numpy as np, pandas as pd, warnings
import oe7
from multiprocessing import Pool
from importlib.util import spec_from_file_location, module_from_spec
warnings.filterwarnings("ignore")
spec = spec_from_file_location("oe", os.path.join(os.path.dirname(os.path.abspath(__file__)), "45_output_error.py")); OE = module_from_spec(spec); spec.loader.exec_module(OE)
DELTAS = [-100, -50, -20, 0, 20, 50, 100]
_cache = {}


def job(args):
    name, delta = args
    if name not in _cache: _cache[name] = OE.build(name)
    x, N, Z, seg, dt, meta = _cache[name]
    x = x - delta
    e1N, e10 = oe7.fit_e1(x, N, Z, seg, dt, True), oe7.fit_e1(x, N, Z, seg, dt, False)
    Xm, NN, ZZ, DC = oe7.pad(x, N, Z, seg)
    oeN = oe7.fit(Xm, NN, ZZ, DC, dt, True, np.r_[max(e1N[0], 1.0), e1N[1:]])   # v7 estimator (free initial state)
    out = dict(name=name, delta=delta, z=meta["zlabels"][0])
    for tag, p in [("E1", e1N), ("OE", oeN)]:
        out[f"{tag}_a"] = p[0]; out[f"{tag}_lam0"] = p[1]; out[f"{tag}_z"] = p[2]
        if "V" in meta: out[f"{tag}_c_a"] = p[0] / (3.6e6 * meta["g"] / meta["V"])
    out["E1_lam0_noN"] = e10[0]; out["E1_z_noN"] = e10[1]
    return out


if __name__ == "__main__":
    names = ["AAL_" + r for r in "ABCDEF"] + ["SDU 1", "SDU 2", "SDU 3", "ROBOD 3", "ROBOD 4", "ROBOD 5", "Aalto"]
    jobs = [(n, d) for n in names for d in DELTAS]
    with Pool(int(os.environ.get("NPROC", 13))) as pool:
        R = pd.DataFrame(pool.map(job, jobs, chunksize=len(DELTAS)))
    R.to_csv("../results/baseline_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    # does the sign of the omission effect (E1, z coefficient with N minus without N) survive every shift?
    R["E1_diff"] = R.E1_z_noN - R.E1_z
    print("\nomission difference (E1, without N minus with N) by room and shift:")
    print(R.pivot(index="name", columns="delta", values="E1_diff").round(3).to_string())
    print("\nOE coefficient of the ventilation regressor by room and shift:")
    print(R.pivot(index="name", columns="delta", values="OE_z").round(3).to_string())
