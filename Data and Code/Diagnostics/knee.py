import numpy as np
import pandas as pd
from pathlib import Path
import sys
base=Path(__file__).resolve().parent
data=base.parent/'Derived'/'Spectra'
out=Path(sys.argv[1]) if len(sys.argv)>1 else base/'Results'
out.mkdir(parents=True,exist_ok=True)
x=np.fromfile(data/'Cycles_Count_Range_float64le.bin',dtype='<f8').reshape(-1,2)
idx=pd.read_csv(data/'Independent_CycleBinary_Index.csv')
assert len(idx)==4704 and idx.NumberPairs.sum()==len(x)
summary=[]
for row in idx.itertuples():
    z=x[row.OffsetPairs:row.OffsetPairs+row.NumberPairs]
    n,r=z[np.argsort(-z[:,1])].T
    assert r.max()>0 and np.all(n>0)
    t=np.clip(n.sum()*.05-(n.cumsum()-n),0,n)
    frac3=(t@r**3)/(n@r**3)
    frac5=(t@r**5)/(n@r**5)
    for a in (.5,1.,2.,4.,8.,16.):
        q=a*(r/r.max())
        e=np.where(q<=1.,q**5,q**3)
        top=(t@e)/(n@e)
        high=(n@(e*(q>1)))/(n@e)
        ratio=(n@e)/(n@q**3)
        assert frac3-1e-10<=top<=frac5+1e-10
        summary.append((row.CaseID,row.LoadComponent,row.StationIndex,a,frac3,frac5,top,top-frac3,high,ratio))
s=pd.DataFrame(summary,columns=['CaseID','Target','Station','peak_over_knee','share3','share5','share_bilinear','excess_over_cubic','above_knee_fraction','damage_over_cubic'])
def hazen(a):
    return np.quantile(a,.5,method='hazen')
tab=s.groupby(['Target','peak_over_knee'])[list(s.columns[4:])].agg(hazen).reset_index()
tab.to_csv(out/'knee_summary.csv',index=False,float_format='%.12g')
s.to_csv(out/'knee_history.csv',index=False,float_format='%.12g')
print(tab.to_string(index=False))

c=pd.read_csv(data.parents[1]/'Results'/'Validation'/'ExampleCycles.csv')
r=c.Range_Nm.to_numpy(dtype=float)
u=c.SignedMean_Nm.to_numpy()
n=c.Count.to_numpy()
t=c.CountInLargest05.to_numpy()
assert u.min()>0 and abs(t.sum()-.05*n.sum())<1e-9
rows=[]
for a,b in [(.8,0),(1.6,0),(1.6,.2)]:
    q=a*(r/r.max())/(1-b*u/u.max())
    eff=np.minimum(q**3,q**5)
    assert abs((t@r**3)/(n@r**3)-.700057)<.000001
    rows.append([a,b,n[q>1].sum(),(n@eff)*1e-7,(t@eff)/(n@eff),(t@r**3)/(n@r**3)])
good=pd.DataFrame(rows,columns=['a','b','above_knee_count','damage','share_damage','share3'])
print(good.to_string(index=False))
good.to_csv(out/'mean_example.csv',index=False,float_format='%.12g')
v=s.pivot(index=['CaseID','Station','Target'],columns='peak_over_knee',values='share_bilinear')
assert np.all(np.diff(v.to_numpy(),axis=1)<=1e-10)
