"""Loading of the Aalborg office dataset, rules A1-A3 of reports/07c_aalborg_protocol.md."""
from pathlib import Path
import pandas as pd

AAL = Path(__file__).resolve().parents[1] / "data" / "external" / "aalborg_10673763" / "dataset__2023_02_27__2023_12_31.csv"


def load_aal():
    d = pd.read_csv(AAL, sep=";", na_values=["#N/A"], encoding="utf-8-sig", index_col=0)
    t = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert("Europe/Copenhagen")
    out = {}
    for r in "ABCDEF":
        x = pd.DataFrame({"co2": d[f"Room{r}:Sensor__CO2"].values, "N": d[f"Room{r}:People__amount"].values,
                          "D": d[f"Room{r}:Damper__position"].values, "W": d[f"Room{r}:Window__opened_closed"].values}, index=pd.DatetimeIndex(t))
        x = x[~x.index.duplicated()]
        out["AAL_" + r] = x
    return out
