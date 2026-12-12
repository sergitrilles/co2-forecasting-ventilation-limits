"""Audit of the external UPC classroom dataset (Zenodo 10.5281/zenodo.14621677). Read-only."""
import sys, pandas as pd, numpy as np
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
d = pd.read_csv(sys.argv[1], parse_dates=["Datetime"])
print(d.shape); print(d.dtypes.to_string()); print(d.isna().mean().round(2).to_string())
for c in ["Aula", "Ventilation", "Distribution", "Metabolic", "C1", "C2", "D", "R"]:
    print(c, d[c].value_counts(dropna=False).to_dict())
s = d.groupby("Measure_ID").agg(n=("Datetime", "size"), start=("Datetime", "min"), end=("Datetime", "max"), aula=("Aula", "first"),
    vent=("Ventilation", lambda v: "/".join(sorted(set(map(str, v))))), occ_min=("Occupancy", "min"), occ_max=("Occupancy", "max"),
    c1=("CO2C1", "median"), c2=("CO2C2", "median"), r=("CO2R", "median"), dd=("CO2D", "median"), c1max=("CO2C1", "max"))
s["dt_med_s"] = d.groupby("Measure_ID").Datetime.apply(lambda t: t.diff().dt.total_seconds().median())
s["gaps"] = d.groupby("Measure_ID").Datetime.apply(lambda t: (t.diff().dt.total_seconds() > 90).sum())
print(len(s), "sessions"); print(s.to_string())
print(d[["CO2C1", "CO2C2", "CO2R", "CO2D", "Occupancy"]].describe().round(1).to_string())
print(d[["CO2C1", "CO2C2", "CO2R", "CO2D"]].corr().round(3).to_string())
