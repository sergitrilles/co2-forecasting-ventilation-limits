"""Audit of the Aalborg office dataset (Zenodo 10.5281/zenodo.10673763, v3). Read-only."""
import sys, numpy as np, pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 100)
d = pd.read_csv(sys.argv[1], sep=";", na_values=["#N/A"], encoding="utf-8-sig", index_col=0)
d["t"] = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert("Europe/Copenhagen")
print(d.shape, d.t.min(), d.t.max(), "| dt unique:", d.t.diff().dropna().value_counts().head(3).to_dict())
rows = []
for r in "ABCDEF":
    c, p, dm, w, sp = (d[f"Room{r}:{k}"] for k in ["Sensor__CO2", "People__amount", "Damper__position", "Window__opened_closed", "Control__setpoint_CO2"])
    both = c.notna() & p.notna()
    rows.append(dict(room=r, co2_valid=c.notna().mean(), people_valid=p.notna().mean(), both=both.mean(), co2_med=c.median(), co2_p01=c.quantile(.01), co2_p99=c.quantile(.99), co2_max=c.max(),
                     people_max=p.max(), occ_frac=(p > 0).mean(), damper_valid=dm.notna().mean(), damper_med=dm.median(), damper_p90=dm.quantile(.9), win_open=(w > 0).mean(),
                     sp_co2=sp.median()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("AHU supply airflow:", d["Ventilation:Fan__air_flow__supply"].describe().round(1).to_dict())
for r in "AB":
    print(r, "people values:", d[f"Room{r}:People__amount"].value_counts().head(8).to_dict(), "| damper values sample:", d[f"Room{r}:Damper__position"].round(0).value_counts().head(6).to_dict())
# monthly coverage of CO2 and people
m = d.set_index("t")
print(pd.concat({r: m[[f"Room{r}:Sensor__CO2", f"Room{r}:People__amount"]].notna().all(axis=1).resample("M").mean() for r in "ABCDEF"}, axis=1).round(2).to_string())
