from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = out.parent.parent
v = root / "Results" / "Validation"
a = pd.read_csv(v / "moment_predictions_Source17.csv").query("Target == 'Mz'").copy()
assert len(a) == 7056 and a.SourceGroup.nunique() == 17
assert not a.duplicated(["CaseID","LocationID"]).any()
a["family"] = a.LocationID.str.split("|",regex=False).str[1]
assert set(a.family) == {"Tower","Horizontal","Brace"}
a["obs"] = 10**a.LogDamage
for model in ["R3","R35","R35H"]:
    a[model] = (10**a[model]-a.obs).abs()
w = a.groupby(["SourceGroup","family"])[["obs","R3","R35","R35H"]].sum().unstack()
n = len(w)
counts = np.random.default_rng(429736).multinomial(n,np.full(n,1/n),size=100000)
totals = w.obs.to_numpy()
den = counts@totals
rows=[]
for m1,m2 in [("R35","R3"),("R35","R35H")]:
    e = (w[m1]-w[m2]).to_numpy()
    num = counts@e
    eq = (num/den).mean(1)
    pw = num.sum(1)/den.sum(1)
    x = (e.sum(0)/totals.sum(0)).mean()
    y = e.sum()/totals.sum()
    for label,point,diff in [("equal",x,eq),("pooled",y,pw),("equal_minus_pooled",x-y,eq-pw)]:
        rows.append([m1,m2,label,point,*np.quantile(diff,[.025,.975])])
df=pd.DataFrame(rows,columns=["model","reference","metric","difference","p025","p975"])
df.to_csv(out/"paired_weights.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
print(df.round(7).to_string(index=False))
h=pd.read_csv(v/"block_results.csv").query("design=='group' and scope=='All47'").copy()
assert len(h)==16
h["excludes_zero"]=(h.p025>0)|(h.p975<0)
h["lower_fraction"]=h.lower_count/h.pairs
h.to_csv(out/"grouped_pairs.csv",index=False,encoding="utf-8-sig")
print(h.groupby(["metric","component"])[["pairs","lower_count","excludes_zero"]].sum())
