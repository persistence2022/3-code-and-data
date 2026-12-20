from pathlib import Path
import sys
import numpy as np
import pandas as pd

folder=Path(__file__).resolve().parent
data=folder.parents[1]
out=Path(sys.argv[1]) if len(sys.argv)>1 else folder
out.mkdir(parents=True,exist_ok=True)
targets=np.array([.90,.95,.99])
peaks=np.array([.5,1.,2.,4.,8.,16.])
spec=data/'Derived'/'Spectra'
idx=pd.read_csv(spec/'Independent_CycleBinary_Index.csv')
cycles=np.fromfile(spec/'Cycles_Count_Range_float64le.bin',dtype='<f8').reshape(-1,2)
assert len(idx)==4704 and idx.NumberPairs.sum()==len(cycles)
rows=[]
for h in idx.itertuples():
    pairs=cycles[h.OffsetPairs:h.OffsetPairs+h.NumberPairs]
    n,r=pairs[np.argsort(-pairs[:,1],kind='stable')].T
    assert n.min()>0 and r.min()>=0 and r.max()>0
    r=r/r.max()
    cnt=np.r_[0.,np.cumsum(n)]
    q=cnt/cnt[-1]
    x=peaks[:,None]*r
    laws=np.vstack([r**5,r**3,np.minimum(x**3,x**5)])
    sums=np.column_stack([np.zeros(len(laws)),np.cumsum(laws*n,axis=1)])
    shares=sums/sums[:,[-1]]
    assert np.max(shares[1]-shares[2:])<1e-10 and np.max(shares[2:]-shares[0])<1e-10
    assert np.max(np.diff(shares[2:],axis=0))<1e-10
    cuts=np.array([np.interp(targets,s,q) for s in shares])
    assert np.max(cuts[0]-cuts[2:])<1e-10 and np.max(cuts[2:]-cuts[1])<1e-10
    assert np.min(np.diff(cuts[2:],axis=0))>-1e-10
    fixed=np.array([np.interp(.05,q,s) for s in shares])
    for j,goal in enumerate(targets):
        f=cuts[1,j]
        take=np.clip(cnt[-1]*f-cnt[:-1],0,n)
        got=(laws*take).sum(axis=1)/sums[:,-1]
        assert abs(got[1]-goal)<1e-10 and got.min()>=goal-1e-10
        rows.append([h.CaseID,h.LoadComponent,h.StationIndex,cnt[-1],goal,*cuts[:,j],fixed[0],fixed[1],*fixed[2:]])
suffix=['05','1','2','4','8','16']
cols=['CaseID','Target','Station','count','goal','f5','f3']+['fD_'+s for s in suffix]+['H5','H3']+['HD_'+s for s in suffix]
records=pd.DataFrame(rows,columns=cols)
records.to_csv(out/'retention_by_spectrum.csv',index=False,float_format='%.14g')
report=[]
for (target,goal),a in records.groupby(['Target','goal']):
    assert len(a)==2352
    counts=[(a[c]>=goal).sum() for c in ['H3','H5','HD_2','HD_4','HD_16']]
    report.append([target,goal,len(a),a.f5.median(),a.fD_2.median(),a.fD_4.median(),a.f3.median(),a.f3.quantile(.9),a.f3.max(),*counts])
res=pd.DataFrame(report,columns=['component','goal','spectra','med_f5','med_fD2','med_fD4','med_f3','p90_f3','max_f3','pass_H3','pass_H5','pass_HD2','pass_HD4','pass_HD16'])
res.to_csv(out/'retention_summary.csv',index=False,float_format='%.12g')
print(res.round(6).to_string(index=False))
