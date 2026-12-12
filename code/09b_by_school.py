"""Post-review analysis (NOT pre-specified): skill by test school, with paired cluster-bootstrap
intervals for real-minus-phase. Added after the adversarial review showed that pooled results hide
opposite signs in the two leave-one-school-out folds."""
import numpy as np, pandas as pd
D=pd.read_csv("../results/confirm_forecast_preds.csv.gz",parse_dates=["t"]); D["se"]=(D.y-D.p)**2; D["se0"]=(D.y-D["last"])**2; D["sch"]=D.room.str[:2]
D["day"]=D.room+"_"+D.t.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%m%d"); D["cond"]=D.tag+"|"+D.world+"|"+D.model+"|"+D.kind
A=D.groupby(["cond","sch","h","seed"])[["se","se0"]].sum(); A["skill"]=1-A.se/A.se0
S=A.groupby(["cond","sch","h"]).skill.mean().unstack("h"); S.to_csv("../results/confirm_skill_by_school.csv"); print(S.round(3).to_string())
C=D.groupby(["cond","sch","h","seed","day"],as_index=False)[["se","se0"]].sum().groupby(["cond","sch","h","day"],as_index=False)[["se","se0"]].mean()
rng=np.random.default_rng(0); rows=[]
for model in ["ridge","hgb","gru"]:
    for sch in ["VA","VF"]:
        for h in [1,3,6,12,24]:
            a=C[(C.cond==f"world|real|{model}|lags")&(C.sch==sch)&(C.h==h)].set_index("day"); b=C[(C.cond==f"world|phase|{model}|lags")&(C.sch==sch)&(C.h==h)].set_index("day").reindex(a.index)
            idx=rng.integers(0,len(a),(2000,len(a))); d=(b.se.values[idx].sum(1)-a.se.values[idx].sum(1))/a.se0.values[idx].sum(1)
            rows.append(dict(model=model,test_school=sch,h=h,real_minus_phase=(b.se.sum()-a.se.sum())/a.se0.sum(),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
R=pd.DataFrame(rows); R.to_csv("../results/confirm_real_minus_phase_by_school.csv",index=False); print(R.round(3).to_string(index=False))
