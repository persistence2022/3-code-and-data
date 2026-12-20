from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=a.package;start=time.time()
t=pd.read_csv(r/'Derived/Spectra/AnalysisRows.csv');o=pd.read_csv(r/'Derived/OuterAssignments.csv');s=pd.read_csv(r/'Derived/Spectra/SpectrumDescriptors.csv')
assert len(t)==21168 and t.ConditionID.nunique()==56 and t.CaseID.nunique()==336
assert not t.duplicated(['Target','CaseID','LocationID']).any()
assert np.all(t.Damage>0) and np.max(np.abs(np.log10(t.Damage)-t.LogDamage))<1e-12
assert np.max(np.abs(t.LogRate-(t.LogDamage-np.log10(t.Duration))))<1e-12
assert (t.groupby(['Target','LocationID','ConditionID']).size()==6).all()
for part,g in o.groupby('Partition'):
 assert len(g)==336 and g.CaseID.nunique()==336 and (g.groupby('ConditionID').OuterFold.nunique()==1).all()
 for fold,h in g.groupby('OuterFold'):assert not set(h.ConditionID)&set(g[g.OuterFold!=fold].ConditionID)
ix=pd.read_csv(r/'Derived/Spectra/Independent_CycleBinary_Index.csv');c=np.fromfile(r/'Derived/Spectra/Cycles_Count_Range_float64le.bin',dtype='<f8').reshape(-1,2)
ss=s.set_index(['CaseID','StationIndex','LoadComponent']);err=0.
for x in ix.itertuples(index=False):
 z=c[x.OffsetPairs:x.OffsetPairs+x.NumberPairs];n=z[:,0];rr=z[:,1];q=ss.loc[(x.CaseID,x.StationIndex,x.LoadComponent)]
 v=np.array([n.sum()/q.EquivalentCycles,np.sqrt((n*rr**2).sum()/n.sum())/q.CycleRMS,(n*rr**3).sum()/q.Duration_s/q.MomentRate3,(n*rr**5).sum()/q.Duration_s/q.MomentRate5]);err=max(err,float(abs(v-1).max()))
assert err<1e-12
h3=pd.read_csv(r/'Results/Shape/CaseMetrics.csv');identity=float(abs(h3.LogMSE-h3.AmplitudeMSE-h3.ShapeMSE).max());assert identity<1e-11
q=dict(Passed=True,ResponseRows=len(t),Conditions=t.ConditionID.nunique(),Cases=t.CaseID.nunique(),Spectra=len(s),MaximumCycleMomentRelativeError=err,MaximumShapeIdentityError=identity,ElapsedSeconds=time.time()-start)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(q,indent=2));print(json.dumps(q))
