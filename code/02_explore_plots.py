import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from load import load_raw
df = load_raw()
# full series per room
fig, ax = plt.subplots(12, 1, figsize=(22, 26), sharey=False)
for a, (room, g) in zip(ax, df.groupby("room")):
    a.plot(g.t.dt.tz_localize(None), g.co2, lw=.5); a.set_ylabel(room); a.set_ylim(300, 1300); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("../figures/explore_full_series.png", dpi=60); plt.close()
# one week zoom, all rooms of a school overlaid
for sch, (a0, a1) in {"VF": ("2021-05-17", "2021-05-22"), "VA": ("2021-06-07", "2021-06-12")}.items():
    fig, ax = plt.subplots(6, 1, figsize=(22, 18), sharex=True)
    for a, (room, g) in zip(ax, df[df.school == sch].groupby("room")):
        g = g[(g.t >= a0) & (g.t < a1)]
        a.plot(g.t.dt.tz_localize(None), g.co2, lw=.8, marker=".", ms=2); a.set_ylabel(room); a.grid(alpha=.3)
        a2 = a.twinx(); a2.plot(g.t.dt.tz_localize(None), g.temp, "r", lw=.5)
    plt.tight_layout(); plt.savefig(f"../figures/explore_week_{sch}.png", dpi=60); plt.close()
