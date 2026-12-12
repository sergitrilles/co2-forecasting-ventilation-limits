"""Exact data-handling counts for the Data section (Table 1 of the manuscript)."""
import numpy as np, pandas as pd
from load import load_raw
from prep import grid
from ext import load_ext, EXT, SENS
from aal import load_aal, AAL
out = {}
raw = load_raw(); G = grid(raw)
out["cast_records"] = len(raw); out["cast_dup_slots"] = int(raw.assign(s=raw.t_utc.dt.round("5min")).duplicated(["room", "s"]).sum())
slots = sum(len(x) for x in G.values()); valid = sum(x.co2.notna().sum() for x in G.values())
out["cast_grid_slots"] = slots; out["cast_valid_slots"] = int(valid); out["cast_coverage_min_max"] = (round(min(x.co2.notna().mean() for x in G.values()), 3), round(max(x.co2.notna().mean() for x in G.values()), 3))
n_disc = sum(int(len(x) * .6) for x in G.values()); out["cast_disc_slots"] = n_disc; out["cast_conf_slots"] = slots - n_disc - 36 * 12
out["cast_below350"] = int((raw.co2 < 350).sum()); out["cast_max"] = int(raw.co2.max())
d0 = pd.read_csv(EXT); out["upc_rows_raw"] = len(d0); out["upc_sessions_raw"] = d0.Measure_ID.nunique()
for c in SENS:
    v = pd.to_numeric(d0[c], errors="coerce"); out[f"upc_{c}_rescaled"] = int((v > 5000).sum()); out[f"upc_{c}_valid_raw"] = int(v.notna().sum())
E, dropped = load_ext(); out["upc_rows_clean"] = len(E); out["upc_sessions_clean"] = E.Measure_ID.nunique(); out["upc_segments"] = E.segment.nunique(); out["upc_sites"] = E.site.nunique()
out["upc_dropped_duplicates"] = len(dropped); out["upc_co2_valid_share"] = round(E.co2.notna().mean(), 3); out["upc_occ_valid_share"] = round(E.Occupancy.notna().mean(), 3)
out["upc_session_minutes_median_min_max"] = tuple(E.groupby("Measure_ID").size().describe()[["50%", "min", "max"]].astype(int))
A = load_aal(); out["aal_rows_per_room"] = len(next(iter(A.values())))
out["aal_co2_valid_share"] = [round(x.co2.notna().mean(), 3) for x in A.values()]; out["aal_N_valid_share"] = [round(x.N.notna().mean(), 3) for x in A.values()]
out["aal_both_valid_share"] = [round(x[["co2", "N"]].notna().all(axis=1).mean(), 3) for x in A.values()]
for k, v in out.items(): print(k, "=", v)
pd.Series({k: str(v) for k, v in out.items()}).to_csv("../results/data_counts.csv")
