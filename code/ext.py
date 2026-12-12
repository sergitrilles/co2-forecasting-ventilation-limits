"""Loading and cleaning of the external UPC dataset, rules E1-E7 of reports/07b_external_validation_protocol.md."""
from pathlib import Path
import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parents[1] / "data" / "external" / "upc_14621677" / "ieq-dataset.csv"
SENS = ["CO2C1", "CO2C2", "CO2D"]


def load_ext():
    d = pd.read_csv(EXT)
    d["Datetime"] = pd.to_datetime(d["Datetime"].str.replace("^2222", "2022", regex=True))      # E4
    for c in SENS:                                                                               # E2
        v = d[c].astype(float)
        v = np.where(v > 5000, v / 1000.0, v)
        v = np.where((v < 300) | (v > 5000), np.nan, v)
        d[c] = v
    d["co2"] = d[SENS].mean(axis=1, skipna=True)                                                 # E3
    d["site"] = d["Measure_ID"].str.split("_").str[1]                                            # E6
    d = d.sort_values(["Measure_ID", "Datetime"]).reset_index(drop=True)
    # E5 duplicates: same timestamps and same room CO2 on >= 90 % of rows of the shorter session
    ids = sorted(d.Measure_ID.unique()); keep = []; S = {i: d[d.Measure_ID == i].drop_duplicates("Datetime").set_index("Datetime").co2 for i in ids}
    dropped = []
    for i in ids:
        dup = False
        for k in keep:
            a, b = S[i].align(S[k], join="inner")
            if len(a) >= 0.9 * min(len(S[i]), len(S[k])) and len(a) > 0 and (np.isclose(a, b, equal_nan=True)).mean() >= 0.9:
                dup = True; dropped.append((i, k)); break
        if not dup:
            keep.append(i)
    d = d[d.Measure_ID.isin(keep)].drop_duplicates(["Measure_ID", "Datetime"]).copy()
    gap = d.groupby("Measure_ID").Datetime.diff().dt.total_seconds().fillna(60) > 90
    d["segment"] = d.Measure_ID + "#" + gap.groupby(d.Measure_ID).cumsum().astype(int).astype(str)
    return d, dropped


if __name__ == "__main__":
    d, dropped = load_ext()
    print("dropped duplicates:", dropped)
    print(d.Measure_ID.nunique(), "sessions,", d.segment.nunique(), "segments,", d.site.nunique(), "sites,", len(d), "rows, co2 valid", d.co2.notna().mean().round(3))
    print(d.groupby("site").agg(sessions=("Measure_ID", "nunique"), rows=("co2", "size"), co2_med=("co2", "median")).to_string())
