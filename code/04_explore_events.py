import numpy as np, pandas as pd, warnings
from scipy.optimize import curve_fit
from prep import grid, meta
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250, "display.max_columns", 40)
G = grid(); M = meta()
f = lambda t, cb, a, lam: cb + a*np.exp(-lam*t)
# (a) evening/night decays: from last occupancy end of the day until 07:00 next day
rows=[]
for r,x in G.items():
    for date, d in x[x.school_day].groupby(lambda t: t.date()):
        if d.occ.sum()==0: continue
        t_end = d.index[d.occ==1][-1] + pd.Timedelta("5min")
        seg = x.loc[t_end: t_end.normalize()+pd.Timedelta("31h")].co2.dropna()
        if len(seg) < 100: continue
        t = (seg.index - seg.index[0]).total_seconds().values/3600; y = seg.values
        try:
            p,_ = curve_fit(f, t, y, p0=[y[-20:].mean(), y[0]-y[-20:].mean(), .3], maxfev=5000)
        except Exception: continue
        res = y - f(t,*p)
        rows.append(dict(room=r, date=str(date), c0=y[0], cb=p[0], amp=p[1], lam=p[2], rmse=res.std(), n=len(y),
                         r1=np.corrcoef(res[:-1],res[1:])[0,1]))
E = pd.DataFrame(rows); E.to_csv("../results/explore_night_decays.csv", index=False)
ok = E[(E.amp>40)&(E.lam>0)&(E.lam<50)]
print("night decays with amp>40ppm:", len(ok), "of", len(E))
print(ok.groupby("room")[["c0","cb","amp","lam","rmse","r1"]].median().round(2).join(ok.groupby("room").size().rename("n")).to_string())
print(ok.groupby("room").lam.quantile([.1,.5,.9]).unstack().round(2).to_string())
# (b) quasi steady state during occupancy: excess over outdoor proxy = daily 5th percentile
g_child, g_adult = 0.0035, 0.0052  # L/s, provisional (to be verified against Persily & de Jonge 2017)
rows=[]
for r,x in G.items():
    x = x[x.school_day & ~x.special]
    for date,d in x.groupby(lambda t: t.date()):
        o = d[d.occ==1].co2.dropna()
        if len(o)<12: continue
        base = d.co2.quantile(.05)
        Gtot = M.loc[r,'pupils']*g_child + g_adult
        ex = (o-base).clip(lower=1)
        rows.append(dict(room=r,date=str(date),base=base,ex_med=ex.median(),ex_p90=ex.quantile(.9),
            q_pp=np.median(Gtot*1e6/ex)/ (M.loc[r,'pupils']+1), ach=np.median(Gtot*1e6/ex)*3.6/M.loc[r,'vol_m3']))
Q = pd.DataFrame(rows); Q.to_csv("../results/explore_qss.csv", index=False)
print(Q.groupby("room")[["base","ex_med","ex_p90","q_pp","ach"]].median().round(1).to_string())
# (c) common mode at night across rooms of a school (02-06h hourly medians)
for s in ["VF","VA"]:
    H = pd.concat([x.co2.resample("1h").median().rename(r) for r,x in G.items() if r.startswith(s)],axis=1)
    N = H[(H.index.hour>=0)&(H.index.hour<7)]
    print(s, "night hourly corr matrix\n", N.corr().round(2).to_string())
    Nd = N - N.mean()  # remove sensor offsets
    print(" sd of room-mean (common) =", round(Nd.mean(axis=1).std(),1), "| sd of residual (idiosyncratic) =", round((Nd.sub(Nd.mean(axis=1),axis=0)).stack().std(),1))
    W = H[(H.index.dayofweek>=5)]
    print(" weekend all-hours corr (mean offdiag):", round((W.corr().values[np.triu_indices(6,1)]).mean(),2), " weekend diurnal profile of room-mean:", W.mean(axis=1).groupby(lambda t:t.hour).mean().round(0).values)
