"""Regular 5-min grid and timetable-based occupancy flags.

Cleaning decisions (all reversible; raw frame from load.py is untouched):
  D1. Timestamps are rounded to the nearest 5-min slot; if several records fall in one slot
      (duplicates / retransmissions) the last received is kept.
  D2. No interpolation: empty slots stay NaN.
  D3. No value-based filtering of CO2 (no outlier removal).
Timetables transcribed from Trilles et al. (2021), Tables 4, 5, 7, 8 (local time).
"""
import numpy as np
import pandas as pd
from load import load_raw, META

D = ["Mon", "Tue", "Wed", "Thu", "Fri"]
TT = {
    "VF_01": [["9.30-11.00", "11.30-13.00", "15.30-17.00"], ["10.15-11.00", "11.30-13.00", "15.30-17.00"],
              ["9.30-11.00", "11.30-13.00", "15.30-17.00"], ["9.30-11.00", "15.30-17.00"], ["11.30-13.00", "15.30-17.00"]],
    "VF_02": [["9.30-11.45", "12.15-13.00", "15.30-17.00"], ["9.30-11.45", "15.30-17.00"],
              ["11.00-11.45", "12.15-13.00", "15.30-17.00"], ["9.30-11.45", "12.15-13.00", "15.30-17.00"],
              ["9.30-11.45", "12.15-13.00", "15.30-17.00"]],
    "VF_03": [["9.30-11.45", "15.30-17.00"], ["9.30-11.45", "12.15-13.00", "15.30-17.00"],
              ["9.30-11.45", "12.15-13.00", "15.30-17.00"], ["9.30-11.45", "12.15-13.00"],
              ["9.30-11.45", "12.15-13.00", "15.30-17.00"]],
    "VF_04": [["9.30-11.00", "11.30-13.00", "15.30-17.00"], ["9.30-10.15", "15.30-17.00"],
              ["9.30-11.00", "11.30-13.00", "15.30-17.00"], ["9.30-11.00", "11.30-13.00", "15.30-17.00"],
              ["9.30-11.00", "11.30-13.00"]],
    "VF_05": [["10.15-11.45", "12.15-13.00", "15.30-17.00"], ["11.00-11.45", "12.15-13.00", "15.30-17.00"],
              ["11.00-11.45", "12.15-13.00", "15.30-17.00"], ["9.30-11.45", "12.15-13.00", "15.30-17.00"],
              ["9.30-11.45", "12.15-13.00", "15.30-17.00"]],
    "VF_06": [["9.30-11.45", "12.15-13.00", "15.30-17.00"], ["9.30-11.45", "15.30-17.00"],
              ["9.30-11.45", "12.15-13.00"], ["9.30-11.45", "12.15-13.00", "15.30-17.00"],
              ["9.30-11.45", "12.15-13.00", "15.30-17.00"]],
    "VA_01": [["9.45-11.00", "11.30-13.00"], ["9.30-11.00", "11.30-13.00"], ["9.30-11.00", "11.30-13.00"],
              ["9.30-11.00", "11.30-13.00"], ["9.30-11.00", "11.30-12.00"]],
    "VA_02": [["9.00-11.00", "12.15-13.00"], ["10.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"],
              ["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"]],
    "VA_03": [["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-12.15"], ["9.00-10.00", "11.30-13.00"],
              ["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"]],
    "VA_04": [["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-12.15"],
              ["9.00-10.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"]],
    # VA_05 Thu/Fri entries reproduced as printed (possible typos in the source table)
    "VA_05": [["9.00-11.00", "12.15-13.00"], ["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"],
              ["9.00-11.00", "12.15-13.30"], ["9.45-11.00", "11.00-13.30"]],
    "VA_06": [["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"], ["9.00-11.00", "11.30-13.00"],
              ["9.00-10.00", "11.30-12.15"], ["9.45-11.00", "11.30-13.00"]],
}
# Days with documented off-timetable activities (Tables 5 and 8): timetable flag unreliable.
SPECIAL = {
    "VF_01": ["2021-05-14"], "VF_02": ["2021-05-20"], "VF_03": ["2021-05-13"], "VF_04": ["2021-05-07"],
    "VF_05": ["2021-05-03"], "VF_06": ["2021-05-12"],
}
VA_SPECIAL_FROM = "2021-06-14"  # Table 8: irregular end-of-term activities 14-23 June for all VA rooms
CEILING_M = 3.0  # assumed ceiling height (not reported) -> only used where volume is explicitly needed


def _mins(s):
    h, m = s.split(".")
    return int(h) * 60 + int(m)


def grid(df=None):
    """Return dict room -> DataFrame on a regular 5-min local-time grid with columns
    co2, temp, hum, occ (timetable, 0/1), school_day (bool), special (bool)."""
    if df is None:
        df = load_raw()
    out = {}
    for room, g in df.groupby("room"):
        g = g.copy()
        g["slot"] = g["t_utc"].dt.round("5min")
        g = g.sort_values("t_utc").drop_duplicates("slot", keep="last").set_index("slot")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="5min")
        x = g[["co2", "temp", "hum"]].reindex(idx)
        x.index = x.index.tz_convert("Europe/Madrid")
        mod = x.index.hour * 60 + x.index.minute
        dow = x.index.dayofweek
        occ = np.zeros(len(x), dtype=int)
        for d in range(5):
            for iv in TT[room][d]:
                a, b = map(_mins, iv.split("-"))
                occ[(dow == d) & (mod >= a) & (mod < b)] = 1
        x["occ"] = occ
        date = x.index.strftime("%Y-%m-%d")
        sp = np.isin(date, SPECIAL.get(room, []))
        if room.startswith("VA"):
            sp |= date >= VA_SPECIAL_FROM
        x["special"] = sp
        x["school_day"] = dow < 5
        x["room"] = room
        out[room] = x
    return out


def meta():
    m = META.copy()
    m["room"] = m["school"] + "_" + m["sensor"].str[-2:]
    m["vol_m3"] = m["area_m2"] * CEILING_M
    return m.set_index("room")


if __name__ == "__main__":
    G = grid()
    for r, x in G.items():
        print(r, len(x), round(x.co2.notna().mean(), 3), x.occ.mean().round(3))
