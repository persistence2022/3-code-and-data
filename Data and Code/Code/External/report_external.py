from pathlib import Path
import json,argparse
HERE=Path(__file__).resolve().parent
import numpy as np
import pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('--sensitivity',action='store_true');ap.add_argument('--input-root',type=Path,default=HERE);ap.add_argument('--output-root',type=Path,default=HERE);args=ap.parse_args();I=args.input_root;O=args.output_root;O.mkdir(exist_ok=True,parents=True)
is_sensitivity=args.sensitivity or 'OptimizerSensitivity' in I.parts
P=json.loads((I/'PROTOCOL.json').read_text(encoding='utf-8'));D=pd.read_csv(I/'All_Condition_Predictions.csv');F=pd.read_csv(I/'Independent_Fit_Diagnostics.csv');metrics=[];effects=[];allocations=[]
for (scenario,part,target,budget),g in D.groupby(['Scenario','Partition','Target','Budget']):
 keys=[(a,m) for a in ['Coverage','Replication'] for m in P['covariance_models']];vals={};boot={};rng=np.random.default_rng(P['bootstrap']['seed']+part+P['scenarios'].index(scenario)*100);W=np.zeros((2000,50),dtype=int)
 for b in range(2000):W[b]=np.bincount(rng.integers(50,size=50),minlength=50)
 for arm,model in keys:
  q=g[(g.Arm==arm)&(g.Method==model)];assert len(q)==500
  mats={c:q.pivot(index='ConditionID',columns='Allocation',values=c).loc[range(1,51),range(1,11)].to_numpy() for c in ['SSE','MeanSquaredError','SAE','SumDEL','N']}
  vv={'LogRMSE':np.sqrt(mats['SSE'].sum(0)/mats['N'].sum(0)),'MeanLogRMSE':np.sqrt(mats['MeanSquaredError'].mean(0)),'DELWAPE':mats['SAE'].sum(0)/mats['SumDEL'].sum(0)}
  bb={'LogRMSE':np.sqrt((W@mats['SSE'])/(W@mats['N'])),'MeanLogRMSE':np.sqrt((W@mats['MeanSquaredError'])/50),'DELWAPE':(W@mats['SAE'])/(W@mats['SumDEL'])}
  for endpoint,v in vv.items():
   vals[(arm,model,endpoint)]=v;boot[(arm,model,endpoint)]=bb[endpoint];mb=bb[endpoint].mean(1);metrics.append(dict(Scenario=scenario,Partition=part,Target=target,Budget=budget,Arm=arm,Method=model,Endpoint=endpoint,Error=v.mean(),CI_Low=np.quantile(mb,.025),CI_High=np.quantile(mb,.975),AllocationSD=v.std(ddof=1),AllocationMin=v.min(),AllocationMax=v.max(),Conditions=50,Allocations=10))
   for k,value in enumerate(v,1):allocations.append(dict(Scenario=scenario,Partition=part,Target=target,Budget=budget,Arm=arm,Method=model,Endpoint=endpoint,Allocation=k,Error=value))
 for endpoint in ['LogRMSE','MeanLogRMSE','DELWAPE']:
  comparisons=[('CoverageVsReplication','Coverage',m,'Replication',m) for m in P['covariance_models']]+[('MethodVsHomo',a,m,a,'HomoML') for a in ['Coverage','Replication'] for m in P['covariance_models'][1:]]
  for family,aa,mm,ba,bm in comparisons:
   ga=1-vals[(aa,mm,endpoint)]/vals[(ba,bm,endpoint)];gb=(1-boot[(aa,mm,endpoint)]/boot[(ba,bm,endpoint)]).mean(1)
   effects.append(dict(Scenario=scenario,Partition=part,Target=target,Budget=budget,Family=family,Arm=aa,Method=mm,ComparatorArm=ba,ComparatorMethod=bm,Endpoint=endpoint,Gain=ga.mean(),CI_Low=np.quantile(gb,.025),CI_High=np.quantile(gb,.975),AllocationGainSD=ga.std(ddof=1),AllocationGainMin=ga.min(),AllocationGainMax=ga.max(),PositiveAllocations=int((ga>0).sum()),Allocations=10))
M=pd.DataFrame(metrics);E=pd.DataFrame(effects);A=pd.DataFrame(allocations);M.to_csv(O/'Metrics_All.csv',index=False);E.to_csv(O/'Paired_Effects_All.csv',index=False);A.to_csv(O/'Allocation_Metrics.csv',index=False)
diag=F.groupby(['Scenario','Method']).agg(Fits=('ExitFlag','size'),NonpositiveExit=('ExitFlag',lambda x:int((x<=0).sum())),MaxProjectedGradient=('ProjectedGradientInf','max'),MaxKKT=('KKTStationarityInf','max'),MedianSeconds=('Seconds','median'),WithActiveBounds=('ActiveBounds',lambda x:int((x>0).sum()))).reset_index();diag.to_csv(O/'Optimizer_Summary.csv',index=False)
