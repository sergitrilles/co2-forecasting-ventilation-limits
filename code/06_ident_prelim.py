"""Preliminary H1/H4 (EXPLORATORY, discovery partition = first 60 % of each room)."""
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
from prep import grid, meta
warnings.filterwarnings("ignore"); pd.set_option("display.width",250,"display.max_columns",40)
G = grid(); M = meta(); DISC=.6
G = {r:x.iloc[:int(len(x)*DISC)] for r,x in G.items()}
g_child,g_adult=0.0035,0.0052
# school-level outdoor proxy: lowest room reading per slot after removing each sensor's offset (median 03-06h weekend)
def school_bg(s):
    C = pd.concat([x.co2.rename(r) for r,x in G.items() if r.startswith(s)],axis=1)
    return C.min(axis=1).rolling(13,center=True,min_periods=3).median()
BG = {s:school_bg(s) for s in ("VF","VA")}
rows=[]; ev=[]
for r,x in G.items():
    x = x[x.school_day & ~x.special]; N=M.loc[r,'pupils']; V=M.loc[r,'vol_m3']; Gt=N*g_child+g_adult
    for date,d in x.groupby(lambda t:t.date()):
        o=d[d.occ==1].co2.dropna()
        if len(o)<12: continue
        night=d[(d.index.hour<6)].co2.median()
        b={"const420":420.0,"day_p05":d.co2.quantile(.05),"night_med":night,"array_min":BG[r[:2]].reindex(o.index).median()}
        rec=dict(room=r,date=str(date),co2_occ=o.mean(),max=o.max(),t700=(o>700).mean())
        for k,v in b.items():
            ex=max(o.mean()-v,1.0); rec["b_"+k]=v; rec["q_"+k]=Gt*1e6/ex/(N+1)
        rows.append(rec)
        # decay events at occupancy end
        occ=d.occ.values; c=d.co2.values; idx=np.flatnonzero((occ[:-1]==1)&(occ[1:]==0))+1
        base=b["day_p05"]
        for i in idx:
            if i+6>len(c) or i<4: continue
            seg=c[i:i+6]; pre=c[i-4:i]
            if np.isnan(seg).any() or np.isnan(pre).any() or occ[i:i+6].any(): continue
            ex=seg-base
            if ex[0]<80 or (ex<=5).any(): continue
            t=np.arange(6)*5/60; lam=-np.polyfit(t,np.log(ex),1)[0]
            if lam<=0: continue
            ex_ss=pre.mean()-base; slope=np.polyfit(np.arange(4)*5/60,pre,1)[0]
            g_imp=(lam*ex_ss+slope)*V*1e-6*1000/3600/(N+1)   # L/s per person, transient-corrected
            ev.append(dict(room=r,date=str(date),hhmm=d.index[i].strftime("%H:%M"),lam=lam,ex_ss=ex_ss,slope=slope,g_imp=g_imp,
                           q_decay=lam*V/3.6/(N+1), q_ss=Gt*1e6/max(ex_ss,1)/(N+1)))
R=pd.DataFrame(rows); E=pd.DataFrame(ev); R.to_csv("../results/prelim_roomdays.csv",index=False); E.to_csv("../results/prelim_decay_events.csv",index=False)
qc=[c for c in R if c.startswith("q_")]
R["ex"]=R.co2_occ-R.b_day_p05
R["spread"]=(R[qc].max(axis=1)-R[qc].min(axis=1))/R[qc].median(axis=1)
R["bsd"]=R[[c for c in R if c.startswith("b_")]].std(axis=1)
print("room-days:",len(R)); print("baseline candidates (ppm) mean/sd:\n",R[[c for c in R if c.startswith('b_')]].describe().loc[['mean','std']].round(1))
print("between-baseline sd per room-day: median",R.bsd.median().round(1))
R["exbin"]=pd.cut(R.ex,[0,75,150,300,600,2000])
print(R.groupby("exbin").agg(n=("spread","size"),spread_med=("spread","median"),q_med=("q_day_p05","median")).round(2))
print("Spearman(spread, excess) =",spearmanr(R.spread,R.ex))
# room ranks under different baselines / metrics
A=R.groupby("room")[qc+["co2_occ","max","t700"]].median()
print(A.round(1).to_string()); print(A.rank().corr(method="spearman").round(2).to_string())
# split-half reliability (odd/even days) of room-level metrics
R["half"]=R.groupby("room").cumcount()%2
for m in ["co2_occ","t700","max","q_day_p05","q_const420"]:
    P=R.pivot_table(index="room",columns="half",values=m,aggfunc="median"); print(m,"split-half Spearman:",round(spearmanr(P[0],P[1])[0],2))
# decay vs steady-state
print("decay events:",len(E)); print(E.groupby(E.room.str[:2])[["lam","ex_ss","g_imp","q_decay","q_ss"]].describe().loc[:,(slice(None),["50%","25%","75%"])].round(4).to_string())
E["ratio"]=E.q_decay/E.q_ss
print("ratio q_decay/q_ss quantiles:",E.ratio.quantile([.1,.25,.5,.75,.9]).round(2).values, "| log10 sd:",np.log10(E.ratio).std().round(2))
print("implied g per person (L/s) quantiles:",E.g_imp.quantile([.1,.25,.5,.75,.9]).round(4).values)
print(E.groupby("room").agg(n=("lam","size"),lam=("lam","median"),ratio=("ratio","median"),g=("g_imp","median")).round(3).to_string())
