"""Phase 2 data audit: coverage, sampling, duplicates, gaps, ranges, baselines."""
import numpy as np
import pandas as pd
from load import load_raw

pd.set_option("display.width", 220, "display.max_columns", 30)
df = load_raw()
print("rows", len(df), "| dtypes\n", df.dtypes)
print("NaN per column\n", df.isna().sum())
print("exact duplicate (room,t_utc):", df.duplicated(["room", "t_utc"]).sum())

rows = []
for room, g in df.groupby("room"):
    dt = g["t_utc"].diff().dt.total_seconds().dropna() / 60
    span = (g["t_utc"].max() - g["t_utc"].min()).total_seconds() / 300 + 1
    night = g[(g["t"].dt.hour >= 2) & (g["t"].dt.hour < 6)]
    rows.append(dict(
        room=room, n=len(g), start=g["t"].min().strftime("%m-%d %H:%M"), end=g["t"].max().strftime("%m-%d %H:%M"),
        days=g["t"].dt.date.nunique(), cover=round(len(g) / span, 3),
        dt_med=dt.median(), dt_lt4=(dt < 4).sum(), gaps_gt10=(dt > 10).sum(), gap_max_h=round(dt.max() / 60, 1),
        co2_min=g.co2.min(), co2_p01=g.co2.quantile(.01), co2_med=g.co2.median(), co2_p99=g.co2.quantile(.99), co2_max=g.co2.max(),
        night_med=night.co2.median(), night_p05=night.co2.quantile(.05),
        T_med=round(g.temp.median(), 1), bat_min=g.bat.min(),
    ))
print(pd.DataFrame(rows).to_string(index=False))

# hours-of-day coverage (local) per school
df["hour"] = df["t"].dt.hour
print(df.groupby(["school", "hour"]).size().unstack(0).T.to_string())
# weekday coverage
print(df.groupby(["school", df["t"].dt.dayofweek]).size().unstack(0).T)
# seconds stamp distribution and co2 dtype/integers
print("co2 integer?", (df.co2 % 1 == 0).mean(), "| co2<=0:", (df.co2 <= 0).sum(), "| co2<350:", (df.co2 < 350).sum())
print("step |dCO2| quantiles (5-min consecutive):")
d = df.copy()
d["dco2"] = d.groupby("room")["co2"].diff()
d["dtm"] = d.groupby("room")["t_utc"].diff().dt.total_seconds() / 60
ok = d[(d.dtm > 4) & (d.dtm < 6)]
print(ok.dco2.abs().quantile([.5, .9, .99, .999, 1]).to_string())
# nightly minimum per room per day -> baseline drift
d["date"] = d["t"].dt.date
nm = d[(d.hour >= 1) & (d.hour < 6)].groupby(["room", "date"]).co2.median().unstack(0)
print("nightly (01-06h) median CO2 per room/day\n", nm.round(0).to_string())
