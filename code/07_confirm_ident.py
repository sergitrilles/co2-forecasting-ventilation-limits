"""CONFIRMATORY C5: consistency between decay-based and steady-state-based physics, by regime.
Event definition (frozen, data-defined so that it also applies to the irregular end-of-term weeks):
  school day, 09:00-17:30 local; slots i with complete c[i-4:i+6];
  base = 5th percentile of that room-day; pre excess mean(c[i-4:i]) - base >= 80 ppm;
  c[i] >= max(c[i+1:i+6]); (c[i+5]-base) <= 0.6*(c[i]-base); all post excesses > 5 ppm;
  events at least 6 slots apart (first accepted wins).
  lambda = -slope of log(excess) over the 6 post slots; g_imp = (lambda*ex_ss + dC/dt_pre)*V/(N+1).
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from prep import grid, meta
G = grid(); M = meta(); DISC, PURGE = .6, 36
rows=[]
for r,x in G.items():
    n=int(len(x)*DISC); x=x.copy(); x["part"]="purge"; x.iloc[:n, x.columns.get_loc("part")]="discovery"; x.iloc[n+PURGE:, x.columns.get_loc("part")]="confirmation"
    N=M.loc[r,'pupils']; A=M.loc[r,'area_m2']
    for date,d in x[x.school_day].groupby(lambda t:t.date()):
        if d.co2.notna().sum()<100: continue
        base=d.co2.quantile(.05); c=d.co2.values; mod=d.index.hour*60+d.index.minute; i=4
        while i < len(c)-6:
            w=c[i-4:i+6]
            if 540<=mod[i]<=1050 and not np.isnan(w).any():
                ex=c[i:i+6]-base; ex_ss=c[i-4:i].mean()-base
                if ex_ss>=80 and c[i]>=c[i+1:i+6].max() and ex[5]<=.6*ex[0] and (ex>5).all():
                    lam=-np.polyfit(np.arange(6)*5/60,np.log(ex),1)[0]; slope=np.polyfit(np.arange(4)*5/60,c[i-4:i],1)[0]
                    rows.append(dict(room=r,school=r[:2],date=str(date),hhmm=d.index[i].strftime("%H:%M"),part=d.part.iloc[i],
                        tt_occ_pre=int(d.occ.values[i-4:i].mean()>=.5),special=bool(d.special.iloc[i]),lam=lam,ex_ss=ex_ss,slope=slope,
                        gA=(lam*ex_ss+slope)*A*1e-6*1000/3600/(N+1)))  # per metre of ceiling height
                    i+=6; continue
            i+=1
E=pd.DataFrame(rows); E.to_csv("../results/confirm_decay_events.csv",index=False)
rng=np.random.default_rng(0)
def boot_med(v,g,B=2000):
    keys=np.unique(g); out=[]
    for _ in range(B):
        k=rng.choice(keys,len(keys)); out.append(np.median(np.concatenate([v[g==q] for q in k])))
    return np.percentile(out,[2.5,97.5])
for part in ["discovery","confirmation"]:
    P=E[E.part==part]; print("=====",part,"events",len(P),"| timetable-occupied pre-window (non-special):",P[~P.special].tt_occ_pre.mean().round(2))
    for H in [2.5,3.0,3.6]:
        for s in ["VA","VF"]:
            q=P[P.school==s]; g=(q.gA*H).values; ci=boot_med(g,(q.room+q.date).values)
            print(f"  H={H} m {s}: n={len(q)} rooms={q.room.nunique()} median g_imp={np.median(g):.4f} L/s  95% CI [{ci[0]:.4f},{ci[1]:.4f}]  median ex_ss={q.ex_ss.median():.0f} lam={q.lam.median():.2f}")
    dev=np.abs(np.log(P.gA*3.0/0.0035)); rho=spearmanr(dev,P.ex_ss); print("  Spearman(|log g/g0|, ex_ss) =",round(rho[0],3),"p=",rho[1])
    for s in ["VA","VF"]:
        q=P[P.school==s]; print("   within",s,":",np.round(spearmanr(np.abs(np.log(q.gA*3/0.0035)),q.ex_ss)[0],3))
    print(P.assign(g=P.gA*3).groupby("room").agg(n=("g","size"),g=("g","median"),ex=("ex_ss","median"),lam=("lam","median")).round(4).to_string())
