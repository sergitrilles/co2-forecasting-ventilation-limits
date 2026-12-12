import numpy as np, pandas as pd
from prep import grid, meta
pd.set_option("display.width", 250, "display.max_columns", 40)
G = grid(); M = meta()
# 1. timetable alignment check: mean CO2 by minute-of-day on regular school days, occ vs non-occ
rows=[]
for r,x in G.items():
    x = x[x.school_day & ~x.special]
    day = x[(x.index.hour>=9)&(x.index.hour<17)]
    rows.append(dict(room=r, occ_mean=day[day.occ==1].co2.mean(), unocc_day_mean=day[day.occ==0].co2.mean(),
        night_mean=x[(x.index.hour>=2)&(x.index.hour<6)].co2.mean(), occ_p95=day[day.occ==1].co2.quantile(.95),
        frac_gt700=(day[day.occ==1].co2>700).mean(), frac_gt1000=(day[day.occ==1].co2>1000).mean(),
        pupils=M.loc[r,'pupils'], area=M.loc[r,'area_m2']))
print(pd.DataFrame(rows).round(2).to_string(index=False))
# 2. lag check: cross-correlation between occ onset and dCO2
for r,x in G.items():
    x = x[x.school_day & ~x.special]; d = x.co2.diff()
    best = max(range(-12,13), key=lambda k: np.nan_to_num(d.corr(x.occ.shift(k).astype(float))))
    print(r, "best lag (5-min steps) of occ->dCO2 corr:", best, round(d.corr(x.occ.shift(best).astype(float)),3))
# 3. hourly profile of school-day median per school
for s in ["VF","VA"]:
    prof = pd.concat([x[x.school_day & ~x.special].co2.groupby(lambda t: t.hour).median().rename(r) for r,x in G.items() if r.startswith(s)],axis=1)
    print(prof.round(0).T.to_string())
