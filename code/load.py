"""Loading of the raw Zenodo CSVs (10.5281/zenodo.5062837) into one tidy frame.

Raw files are never modified. The only parsing decisions are:
  * the Vilafames file wraps every line in quotes with doubled inner quotes -> stripped;
  * `published_at` (UTC, server reception time) is the time axis; local time is Europe/Madrid;
  * sensor_id has a leading blank -> stripped.
No value is removed or altered here.
"""
from pathlib import Path
import io
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILES = {"VF": "CEIP_SantMiquel_Vilafames.csv", "VA": "CEIP_LAlbea_ValldAbav2.csv"}

# Classroom metadata transcribed from Trilles et al., Data in Brief 39 (2021) 107489, Tables 3 and 6
META = pd.DataFrame(
    [
        ("VF", "CO2_01", "2nd", 16, 39.56, 3, "playground"),
        ("VF", "CO2_02", "6th", 18, 43.37, 4, "street"),
        ("VF", "CO2_03", "4th", 15, 43.37, 4, "street"),
        ("VF", "CO2_04", "1st", 17, 49.61, 6, "playground"),
        ("VF", "CO2_05", "5th", 18, 43.37, 4, "street"),
        ("VF", "CO2_06", "3rd", 17, 43.37, 4, "street"),
        ("VA", "CO2_01", "1st", 16, 35.80, 2, "playground"),
        ("VA", "CO2_02", "6th", 20, 65.30, 3, "playground"),
        ("VA", "CO2_03", "4th", 16, 67.00, 4, "playground"),
        ("VA", "CO2_04", "5th", 14, 69.17, 4, "playground"),
        ("VA", "CO2_05", "3rd", 24, 44.56, 2, "playground"),
        ("VA", "CO2_06", "2nd", 25, 40.90, 2, "playground"),
    ],
    columns=["school", "sensor", "grade", "pupils", "area_m2", "windows", "orientation"],
)


def load_raw() -> pd.DataFrame:
    frames = []
    for school, fn in FILES.items():
        text = (RAW / fn).read_text(encoding="utf-8-sig")
        if text.startswith('"published_at'):
            text = "\n".join(l.strip()[1:-1].replace('""', '"') for l in text.splitlines() if l.strip())
        d = pd.read_csv(io.StringIO(text))
        d = d[["published_at", "temp", "hum", "co2", "bat", "sensor_id"]].copy()
        d["school"] = school
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["sensor"] = df["sensor_id"].astype(str).str.strip()
    df["room"] = df["school"] + "_" + df["sensor"].str[-2:]
    df["t_utc"] = pd.to_datetime(df["published_at"], utc=True)
    df["t"] = df["t_utc"].dt.tz_convert("Europe/Madrid")
    df = df.drop(columns=["published_at", "sensor_id"]).sort_values(["room", "t_utc"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = load_raw()
    print(df.head())
    print(df.groupby("room").size())
