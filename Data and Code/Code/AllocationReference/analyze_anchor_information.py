
from pathlib import Path
import argparse,hashlib,itertools,json
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--project-root',type=Path);a=ap.parse_args()
 root=a.root.resolve();project=a.project_root.resolve();out=root;out.mkdir(parents=True,exist_ok=True)
 base=project/'Derived/AllocationReference/CommonAnchor';summary=project/'Results/AllocationReference/CommonAnchor/Summary'
 reg=pd.read_csv(base/'CaseRegistry_MetadataOnly.csv');schedule=pd.read_csv(base/'PurchasedCaseSchedules.csv');effects=pd.read_csv(summary/'ConditionPairedEffects.csv');paired=pd.read_csv(summary/'PairedEffects_AllRepetitions.csv');cond=reg.drop_duplicates('ConditionID').set_index('ConditionID')
 def group(c):
  return 'Test U2, DLC64' if c.DLC=='DLC64' and c.WindSpeed==2 else ('Other DLC64' if c.DLC=='DLC64' else 'Other DLCs')
 cond['Group']=[group(r) for r in cond.itertuples()]
 truthpath=project/'Derived/Spectra/AnalysisRows.csv';truth=pd.read_csv(truthpath)
 assert len(truth)==21168 and not truth.duplicated(['Target','CaseID','LocationID']).any()
 variance=[];maximum_formula_error=0.
 for (target,cid,loc),g in truth.groupby(['Target','ConditionID','LocationID']):
  y=g.LogDamage.to_numpy();assert len(y)==6;mu=y.mean();s2=y.var(ddof=1)
  for r in range(1,7):
   direct=np.mean([(y[list(j)].mean()-mu)**2 for j in itertools.combinations(range(6),r)])
   theoretical=(1/r-1/6)*s2;maximum_formula_error=max(maximum_formula_error,abs(direct-theoretical))
   variance.append(dict(Target=target,ConditionID=cid,LocationID=loc,ArchiveGroup=cond.loc[cid,'Group'].replace('Test U2','U2'),Realizations=r,ArchiveMean=mu,ArchiveSampleVariance=s2,ExpectedMeanSquaredError=theoretical,EnumeratedMeanSquaredError=direct))
 var=pd.DataFrame(variance);var.to_csv(out/'FiniteArchiveVariance_AllLocations.csv',index=False)
 curves=var.groupby(['Target','ArchiveGroup','Realizations']).agg(MeanVariance=('ExpectedMeanSquaredError','mean'),Q25=('ExpectedMeanSquaredError',lambda x:x.quantile(.25)),Q75=('ExpectedMeanSquaredError',lambda x:x.quantile(.75)),ConditionLocations=('ExpectedMeanSquaredError','size')).reset_index();curves.to_csv(out/'FiniteArchiveVariance_Summary.csv',index=False)
 actual=[]
 for target,T in truth.groupby('Target'):
  matrix=T.pivot(index='CaseID',columns='LocationID',values='LogDamage');means=T.groupby(['ConditionID','LocationID']).LogDamage.mean().unstack();s2=T.groupby(['ConditionID','LocationID']).LogDamage.var().unstack()
  for key,S in schedule.groupby(['Partition','OuterFold','Budget','Repetition','Arm']):
   anchor=S[S.IsCommonAnchor.eq(1)];assert anchor.ConditionID.nunique()==2
   for cid,A in anchor.groupby('ConditionID'):
    n=len(A);err=matrix.loc[A.CaseID].mean(axis=0)-means.loc[cid]
    actual.append(dict(zip(['Partition','OuterFold','Budget','Repetition','Arm'],key),Target=target,ConditionID=cid,Realizations=n,ActualArchiveMeanMSE=float(np.mean(err**2)),ExpectedArchiveMeanMSE=float((1/n-1/6)*s2.loc[cid].mean()),NLocations=matrix.shape[1]))
 anchor=pd.DataFrame(actual);anchor.to_csv(out/'TrainingAnchorInformation_AllAllocations.csv',index=False)
 anc=anchor.groupby(['Target','Partition','Budget','Repetition','OuterFold','Arm']).agg(ActualArchiveMeanMSE=('ActualArchiveMeanMSE','mean'),ExpectedArchiveMeanMSE=('ExpectedArchiveMeanMSE','mean'),Realizations=('Realizations','first')).reset_index();anc.to_csv(out/'TrainingAnchorInformation_PairedAllocationMeans.csv',index=False)
 a_summary=anc.groupby(['Target','Budget','Arm']).agg(ActualMeanMSE=('ActualArchiveMeanMSE','mean'),ActualQ25=('ActualArchiveMeanMSE',lambda x:x.quantile(.25)),ActualQ75=('ActualArchiveMeanMSE',lambda x:x.quantile(.75)),ExpectedMeanMSE=('ExpectedArchiveMeanMSE','mean'),Allocations=('ActualArchiveMeanMSE','size'),Realizations=('Realizations','first')).reset_index();a_summary.to_csv(out/'TrainingAnchorInformation_Summary.csv',index=False)
 effects['TestGroup']=effects.ConditionID.map(cond.Group);keys=['Target','Method','Partition','Budget','Repetition'];rows=[]
 for key,G in effects.groupby(keys):
  total=G.NRows_Coverage.sum();assert G.NRows_Coverage.eq(G.NRows_Replication).all()
  for group_name,Z in G.groupby('TestGroup'):
   n=Z.NRows_Coverage.to_numpy();w=n/n.sum();contribution=float(np.sum(n*Z.DeltaMSE)/total)
   rows.append(dict(zip(keys,key),TestGroup=group_name,NConditions=Z.ConditionID.nunique(),NRows=int(n.sum()),TotalRows=int(total),CoverageMSE=float(np.sum(w*Z.MSE_Coverage)),ReplicationMSE=float(np.sum(w*Z.MSE_Replication)),GroupDeltaMSE=float(np.sum(w*Z.DeltaMSE)),TotalMSEContribution=contribution))
 detail=pd.DataFrame(rows);detail.to_csv(out/'TestGroupContributions_AllAllocations.csv',index=False)
 reconstruction=detail.groupby(keys).TotalMSEContribution.sum().reset_index().merge(paired[paired.Scope.eq('All')][keys+['DeltaMSE']],on=keys,validate='one_to_one');reconstruction['AbsDifference']=abs(reconstruction.TotalMSEContribution-reconstruction.DeltaMSE);reconstruction.to_csv(out/'TestGroupContributions_Reconstruction.csv',index=False)
 summary=detail.groupby(['Target','Method','Partition','Budget','TestGroup']).agg(MeanContribution=('TotalMSEContribution','mean'),Q25=('TotalMSEContribution',lambda x:x.quantile(.25)),Q75=('TotalMSEContribution',lambda x:x.quantile(.75)),MeanGroupDeltaMSE=('GroupDeltaMSE','mean'),NAllocations=('Repetition','size'),NConditions=('NConditions','first')).reset_index();summary.to_csv(out/'TestGroupContributions_Summary.csv',index=False)
 assert maximum_formula_error<1e-12 and reconstruction.AbsDifference.max()<1e-12
 result=dict(Passed=True,FiniteArchiveConditionLocations=3528,EnumerationRows=len(var),MaximumEnumerationDifference=maximum_formula_error,TrainingAnchorConditionRows=len(anchor),ExactPairedEffectReconstructions=len(reconstruction),MaximumReconstructionDifference=float(reconstruction.AbsDifference.max()),TestU2Conditions=int((cond.Group=='Test U2, DLC64').sum()))
 (out/'AnchorInformation_Check.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
