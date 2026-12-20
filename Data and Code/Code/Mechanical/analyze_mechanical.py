from pathlib import Path
import json,hashlib,argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--input-root',type=Path,default=HERE.parents[1]);ap.add_argument('--output-root',type=Path,required=True);args=ap.parse_args();OUT=args.output_root;ROOT=args.input_root
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=json.loads((HERE/'PROTOCOL.json').read_text());t=pd.read_csv(ROOT/P['source_rows']);o=pd.read_csv(ROOT/P['source_folds'])
new=[];old=[];maximum=0.;fits=0;inputs={P['source_rows']:sha(ROOT/P['source_rows']),P['source_folds']:sha(ROOT/P['source_folds'])}
for part in P['partitions']:
 for fold in P['outer_folds']:
  unit=OUT/f'P{part}_F{fold}';mat=pd.read_csv(unit/'Predictions_MATLAB.csv')
  gate=json.loads((unit/'Execution_MATLAB.json').read_text());assert gate['Passed'] and gate['ProtocolSHA256']==sha(HERE/'PROTOCOL.json')
  oo=o[o.Partition==part];train=set(oo[oo.OuterFold!=fold].CaseID);test=set(oo[oo.OuterFold==fold].CaseID)
  assert not set(oo[oo.OuterFold!=fold].ConditionID)&set(oo[oo.OuterFold==fold].ConditionID)
  assert set(mat.CaseID)==test
  pp=[]
  for (target,loc),d in t.groupby(['Target','LocationID'],sort=True):
   a=d[d.CaseID.isin(train)];b=d[d.CaseID.isin(test)];levels=sorted(a.DLC.unique())
   x=np.log10(a[['MomentRate3','MomentRate5']].to_numpy());z=np.log10(b[['MomentRate3','MomentRate5']].to_numpy());mu=x.mean(0);sd=x.std(0,ddof=1)
   u=(a.DLC.to_numpy()[:,None]==np.array(levels)[None,:]).astype(float);v=(b.DLC.to_numpy()[:,None]==np.array(levels)[None,:]).astype(float);y=a.LogRate.to_numpy()
   for k,model in enumerate(P['moment_models']):
    if k==0: pred=z[:,0]+np.mean(y-x[:,0])
    elif k==1:pred=z[:,0]+v@np.linalg.lstsq(u,y-x[:,0],rcond=None)[0]
    else:
     n=k-1;aa=np.column_stack([u,(x[:,:n]-mu[:n])/sd[:n]]);bb=np.column_stack([v,(z[:,:n]-mu[:n])/sd[:n]])
     assert np.linalg.matrix_rank(aa)==aa.shape[1];pred=bb@np.linalg.lstsq(aa,y,rcond=None)[0]
    r=b[['Target','CaseID','LocationID']].copy();r['Model']=model;r['IndependentPred']=pred+np.log10(b.Duration.to_numpy());pp.append(r);fits+=1
  q=mat.merge(pd.concat(pp),on=['Target','CaseID','LocationID','Model'],validate='one_to_one')
  maximum=max(maximum,float(np.max(np.abs(q.PredictedLogDamage-q.IndependentPred))));assert maximum<1e-9
  mat['Origin']='CalibratedMechanicalReference';new.append(mat)
  for target in P['targets']:
   path=ROOT/P['spectrum_predictions'].format(partition=part,fold=fold,target=target);v=pd.read_csv(path);inputs[str(path.relative_to(ROOT))]=sha(path)
   assert set(v.CaseID)==test and set(v.Model)==set(P['spectrum_models'])
   z=v[['Target','CaseID','LocationID','Model','PredictedLogDamage']].merge(t[['Target','CaseID','LocationID','ConditionID','DLC','Member','Duration','Damage','LogDamage']],on=['Target','CaseID','LocationID'],validate='many_to_one')
   z['Partition']=part;z['OuterFold']=fold;z['Origin']='ExistingFrozenH1';old.append(z)
A=pd.concat(new+old,ignore_index=True);assert fits==2520 and len(A)==2*21168*9
assert not A.duplicated(['Partition','Target','CaseID','LocationID','Model']).any()
A['Residual']=A.PredictedLogDamage-A.LogDamage;A['SquaredError']=A.Residual**2;A['AbsoluteDamageError']=np.abs(10**A.PredictedLogDamage-A.Damage)
A.to_csv(OUT/'All_Predictions.csv.gz',index=False,compression='gzip')
models=P['moment_models']+P['spectrum_models'];metrics=[];effects=[];condtables=[]
for (part,target),d in A.groupby(['Partition','Target']):
 strata=[('All','All',d)]+[('DLC',str(k),x) for k,x in d.groupby('DLC')]+[('Member',str(k),x) for k,x in d.groupby('Member')]
 for st,sv,x in strata:
  g=x.groupby(['ConditionID','DLC','Model']).agg(SSE=('SquaredError','sum'),SAE=('AbsoluteDamageError','sum'),SumDamage=('Damage','sum'),N=('Damage','size')).reset_index()
  g['Partition']=part;g['Target']=target;g['Stratum']=st;g['StratumValue']=sv;condtables.append(g)
  cond=g[['ConditionID','DLC']].drop_duplicates().sort_values('ConditionID');ids=cond.ConditionID.tolist();n=len(ids)
  sse=g.pivot(index='ConditionID',columns='Model',values='SSE').loc[ids,models].to_numpy();sae=g.pivot(index='ConditionID',columns='Model',values='SAE').loc[ids,models].to_numpy()
  nrow=g.pivot(index='ConditionID',columns='Model',values='N').loc[ids,models].to_numpy();dam=g.pivot(index='ConditionID',columns='Model',values='SumDamage').loc[ids,models].to_numpy()
  assert np.all(nrow==nrow[:,[0]]) and np.allclose(dam,dam[:,[0]],rtol=1e-13,atol=0)
  rng=np.random.default_rng(P['bootstrap']['seed']+part);W=np.zeros((P['bootstrap']['replicates'],n),dtype=int)
  for dlc in sorted(cond.DLC.unique()):
   ix=np.flatnonzero(cond.DLC.to_numpy()==dlc);draw=rng.integers(len(ix),size=(len(W),len(ix)))
   for b in range(len(W)):W[b,ix]=np.bincount(draw[b],minlength=len(ix))
  rm=np.sqrt(sse.sum(0)/nrow.sum(0));wa=sae.sum(0)/dam.sum(0)
  br=np.sqrt((W@sse)/(W@nrow));bw=(W@sae)/(W@dam)
  for j,model in enumerate(models):
   metrics.append(dict(Partition=part,Target=target,Stratum=st,StratumValue=sv,Model=model,Rows=int(nrow[:,j].sum()),Conditions=n,LogRMSE=rm[j],LogRMSE_Low=np.quantile(br[:,j],.025),LogRMSE_High=np.quantile(br[:,j],.975),DamageWAPE=wa[j],DamageWAPE_Low=np.quantile(bw[:,j],.025),DamageWAPE_High=np.quantile(bw[:,j],.975)))
  for aa in P['moment_models']:
   i=models.index(aa)
   for bb in P['spectrum_models']:
    j=models.index(bb)
    for metric,values,boots in [('LogRMSE',rm,br),('DamageWAPE',wa,bw)]:
     gain=1-values[i]/values[j];bg=1-boots[:,i]/boots[:,j]
     effects.append(dict(Partition=part,Target=target,Stratum=st,StratumValue=sv,NewModel=aa,Comparator=bb,Metric=metric,Gain=gain,GainLow=np.quantile(bg,.025),GainHigh=np.quantile(bg,.975),AbsoluteDifference=values[i]-values[j],NewError=values[i],ComparatorError=values[j],Conditions=n))
M=pd.DataFrame(metrics);E=pd.DataFrame(effects);M.to_csv(OUT/'Metrics_All_Strata.csv',index=False);E.to_csv(OUT/'Paired_Effects_All_Strata.csv',index=False);pd.concat(condtables).to_csv(OUT/'Condition_Sufficient_Statistics.csv.gz',index=False,compression='gzip')
M[M.Stratum=='All'].to_csv(OUT/'Figure_H1_Strong_References_Data.csv',index=False);E[(E.Stratum=='All')&(E.Comparator=='C2_A2_Quadratic')].to_csv(OUT/'Figure_H1_Paired_Gains_Data.csv',index=False)
summary={'Passed':True,'NewChannelModelsIndependentlyRefitted':fits,'NewPredictionRows':sum(len(x) for x in new),'AllNewOldPredictionRows':len(A),'MaximumIndependentPredictionDifference':maximum,'BootstrapReplicates':2000,'EffectRows':len(E),'ProtocolSHA256':sha(HERE/'PROTOCOL.json'),'MATLABSHA256':sha(HERE/'run_mechanical.m'),'PythonSHA256':sha(__file__),'SourceHashes':inputs,'OriginalDataUnchanged':all(sha(ROOT/k)==v for k,v in inputs.items()),'Scope':'fixed-fit condition-composition intervals'}
(OUT/'Independent_Verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
