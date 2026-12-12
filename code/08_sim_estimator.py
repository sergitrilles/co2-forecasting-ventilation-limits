"""Synthetic ground truth: when does (decay rate x steady excess) recover the true generation rate?
Single-zone (or two-zone) mass balance integrated at 1 s, sampled every 5 min, analysed with the
frozen C5 estimator. One mechanism is switched on at a time."""
import numpy as np, pandas as pd
rng=np.random.default_rng(0)
V,N,g=130.0,17,0.0035; S=(N+1)*g*3.6/V*1e6   # ppm/h source when occupied
CE=410.0
def sim(lam_occ=6.0, lam_after=None, noise=0.0, base_err=0.0, exit_ramp=0.0, two_zone=0.0, phase=None):
    lam_after=lam_occ if lam_after is None else lam_after
    dt=1/3600; T=int(3.0*3600); t_exit=2.0+ (rng.uniform(0,5/60) if phase is None else phase)
    c=CE; c2=CE; out=np.empty(T)
    for k in range(T):
        t=k*dt; f=1.0 if t<t_exit else max(0.0,1-(t-t_exit)/exit_ramp) if exit_ramp>0 else 0.0
        lam=lam_occ if t<t_exit else lam_after
        if two_zone>0:   # sensor zone (near facade, half the volume) exchanges with occupied core at rate two_zone h^-1
            dc =(-2*lam*(c-CE)+two_zone*(c2-c))*dt; dc2=(2*S*f - two_zone*(c2-c))*dt; c+=dc; c2+=dc2
        else:
            c+=(S*f-lam*(c-CE))*dt
        out[k]=c
    y=out[::300]+rng.normal(0,noise,len(out[::300])); i=int(np.ceil(t_exit*12))
    base=CE+base_err; ex=y[i:i+6]-base; ex_ss=y[i-4:i].mean()-base
    if (ex<=5).any(): return np.nan
    lam_hat=-np.polyfit(np.arange(6)*5/60,np.log(ex),1)[0]; slope=np.polyfit(np.arange(4)*5/60,y[i-4:i],1)[0]
    return (lam_hat*ex_ss+slope)*V*1e-6/3.6/(N+1)/g
cases={"ideal":{}, "noise 10 ppm":dict(noise=10), "baseline 30 ppm too low":dict(base_err=-30),"baseline 30 ppm too high":dict(base_err=30),
 "exit over 10 min":dict(exit_ramp=10/60),"ventilation halves at exit":dict(lam_after=.5),"ventilation doubles at exit":dict(lam_after=2.0),
 "two-zone, exchange 6 /h":dict(two_zone=6.0),"two-zone, exchange 2 /h":dict(two_zone=2.0)}
rows=[]
for lam in [1.5,3,6,12]:
    for name,kw in cases.items():
        kw=dict(kw)
        if "lam_after" in kw: kw["lam_after"]=kw["lam_after"]*lam
        r=np.array([sim(lam_occ=lam,**kw) for _ in range(60)])
        rows.append(dict(lam_occ=lam,ex_ss=round(S/lam),case=name,ratio_med=np.nanmedian(r),q10=np.nanpercentile(r,10),q90=np.nanpercentile(r,90),fail=np.isnan(r).mean()))
R=pd.DataFrame(rows); R.to_csv("../results/sim_estimator.csv",index=False)
print(R.pivot(index="case",columns="lam_occ",values="ratio_med").round(2).to_string())
print(R.pivot(index="case",columns="lam_occ",values="q10").round(2).to_string()); print(R.pivot(index="case",columns="lam_occ",values="q90").round(2).to_string())
