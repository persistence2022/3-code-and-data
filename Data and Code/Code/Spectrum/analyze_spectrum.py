from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
arg=argparse.ArgumentParser();arg.add_argument('--stage',choices=['pilot','formal'],default='formal')
arg.add_argument('--root');arg.add_argument('--project-root');args=arg.parse_args()
ROOT=Path(args.root).resolve();PROJECT=Path(args.project_root).resolve();OUT=ROOT;V=ROOT;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol=json.loads((Path(__file__).parent/'PROTOCOL.json').read_text(encoding='utf8'));ph=sha(Path(__file__).parent/'PROTOCOL.json')
gate={'CodeSHA256':sha(Path(__file__).parent/'run_spectrum.m')}
IN=PROJECT/'Derived/Spectra'
T=pd.read_csv(IN/'AnalysisRows.csv');spec=pd.read_csv(IN/'SpectrumDescriptors.csv')
models={z['Name']:z for z in protocol['Models']};grid=np.array(protocol['Training']['Lambda'],float)
checks=[]
def check(name,value,tol=1e-9,**kw):
 d=dict(Check=name,Error=float(value),Tolerance=tol,Passed=bool(np.isfinite(value) and value<=tol),**kw);checks.append(d)
 assert d['Passed'],d
check('Stored logarithms reproduce positive damage and duration',max(np.max(np.abs(np.log10(T.Damage)-T.LogDamage)),np.max(np.abs(T.LogRate-(np.log10(T.Damage)-np.log10(T.Duration))))),1e-12)

ci=pd.read_csv(IN/'Independent_CycleBinary_Index.csv')
cy=np.memmap(IN/'Cycles_Count_Range_float64le.bin',dtype='<f8',mode='r').reshape(-1,2)
si=spec.set_index(['CaseID','StationIndex','LoadComponent']);max_cycle=0.
for r in ci.itertuples(index=False):
 a=cy[r.OffsetPairs:r.OffsetPairs+r.NumberPairs];n=a[:,0];x=a[:,1];q=si.loc[(r.CaseID,r.StationIndex,r.LoadComponent)]
 vals=[n.sum()/q.EquivalentCycles,np.sqrt(np.dot(n,x*x)/n.sum())/q.CycleRMS,np.dot(n,x**3)/(q.Duration_s*q.MomentRate3),np.dot(n,x**5)/(q.Duration_s*q.MomentRate5)]
 max_cycle=max(max_cycle,float(np.max(np.abs(np.array(vals)-1))))
check('Independent original cycles: all 4704 arrays',max_cycle,1e-12)
def raw(d,scale):
 return np.log10(d[['PeakToPeak' if scale=='PeakToPeak' else 'CycleRMS','CycleRate','P3' if scale=='PeakToPeak' else 'P3_RMS']].to_numpy())
def terms(x,e):return np.column_stack([np.prod(x**row,axis=1) for row in e])
def dm(d,levels):
 assert set(np.unique(d))<=set(levels)
 return np.column_stack([np.ones(len(d))]+[(d==a).astype(float) for a in levels[1:]])
def fit(x,y,d,lam,model):
 e=np.array(model['Exponents'],int);active=np.flatnonzero(e.any(0));a=x[:,active]
 if model['BaseStandardization']:
  bm=a.mean(0);bs=a.std(0,ddof=1);bs[bs<1e-12]=1
 else:bm=np.zeros(len(active));bs=np.ones(len(active))
 b=terms((a-bm)/bs,e[:,active]);mu=b.mean(0);sd=b.std(0,ddof=1);sd[sd<1e-12]=1
 levels=np.unique(d);a=np.column_stack([dm(d,levels),(b-mu)/sd]);g=a.T@a/len(y);pen=np.diag([0.]*len(levels)+[1.]*b.shape[1]);sys=g+lam*pen
 beta=np.linalg.solve(sys,a.T@y/len(y));edf=np.trace(np.linalg.solve(sys,g))
 return dict(e=e,active=active,bm=bm,bs=bs,mu=mu,sd=sd,levels=levels,beta=beta,edf=edf)
def predict(f,x,d):
 b=terms((x[:,f['active']]-f['bm'])/f['bs'],f['e'][:,f['active']])
 return np.column_stack([dm(d,f['levels']),(b-f['mu'])/f['sd']])@f['beta']
preds=[];meta=[];selections=[];refits=0;max_coef=0.;max_inner=0.;max_refit=0.;max_edf=0.;max_binding=0.
for unit in sorted((OUT/args.stage.title()).glob('P*_F*')):
 P=pd.read_csv(unit/'Predictions.csv');preds.append(P);comp={'Partition':int(P.Partition.iloc[0]),'OuterFold':int(P.OuterFold.iloc[0])}
 K=pd.read_csv(unit/'CaseMembership.csv');traincases=set(K[K.Role=='Train'].CaseID);testcases=set(K[K.Role=='Test'].CaseID)
 assert not traincases&testcases
 target=P.Target.iloc[0];scale=P.Scale.iloc[0];D=T[T.Target==target]
 assert not set(D[D.CaseID.isin(traincases)].ConditionID)&set(D[D.CaseID.isin(testcases)].ConditionID)
 C=pd.read_csv(unit/'Coefficients.csv');B=pd.read_csv(unit/'Transforms.csv');M=pd.read_csv(unit/'FitMetadata.csv')
 S=pd.read_csv(unit/'Selection.csv');M['Partition']=comp['Partition'];M['OuterFold']=comp['OuterFold'];M['Target']=target;M['Scale']=scale;meta.append(M)
 S['Partition']=comp['Partition'];S['OuterFold']=comp['OuterFold'];S['Target']=target;S['Scale']=scale;selections.append(S)
 inner=pd.read_csv(unit/'InnerConditions.csv').set_index('ConditionID').InnerFold
 assert inner.index.is_unique and set(inner.index)==set(D[D.CaseID.isin(traincases)].ConditionID) and set(inner)=={1,2,3}
 for (loc,model),p in P.groupby(['LocationID','Model'],sort=False):
  b=p.merge(D,on=['CaseID','LocationID'],validate='one_to_one',suffixes=('_saved',''))
  c=C[(C.LocationID==loc)&(C.Model==model)];bb=B[(B.LocationID==loc)&(B.Model==model)].sort_values('VariableIndex')
  act=bb.VariableIndex.to_numpy(dtype=int)-1;e=np.array(models[model]['Exponents'],int)
  features=terms((raw(b,scale)[:,act]-bb.BaseMean.to_numpy())/bb.BaseSD.to_numpy(),e[:,act])
  cont=c.TermIndex>0;mu=c.loc[cont,'TrainingMean'].to_numpy();sd=c.loc[cont,'TrainingSD'].to_numpy()
  U=[np.ones(len(b))]
  for term in c.loc[~cont,'Term'].iloc[1:]:U.append((b.DLC==term.split('=',1)[1]).to_numpy(dtype=float))
  actual=np.column_stack(U+list(((features-mu)/sd).T))@c.Coefficient.to_numpy()+np.log10(b.Duration)
  max_coef=max(max_coef,float(np.max(np.abs(actual-b.PredictedLogDamage))))
  a=D[(D.LocationID==loc)&D.CaseID.isin(traincases)].copy()
  folds=a.ConditionID.map(inner).to_numpy();x=raw(a,scale);z=raw(b,scale);y=a.LogRate.to_numpy();d=a.DLC.to_numpy()
  scores=[]
  for lam in grid:
   err=[]
   for g in [1,2,3]:
    tr=folds!=g;va=~tr;f=fit(x[tr],y[tr],d[tr],lam,models[model])
    err.extend((predict(f,x[va],d[va])-y[va])**2)
   scores.append(np.mean(err))
  chosen=int(np.argmin(scores));ss=S[(S.LocationID==loc)&(S.Model==model)].sort_values('Lambda')
  max_inner=max(max_inner,float(np.max(np.abs(ss.InnerPooledMSE.to_numpy()-scores))))
  assert grid[chosen]==p.Lambda.iloc[0],(unit.name,loc,model,grid[chosen],p.Lambda.iloc[0])
  f=fit(x,y,d,grid[chosen],models[model]);v=predict(f,z,b.DLC.to_numpy())+np.log10(b.Duration)
  max_refit=max(max_refit,float(np.max(np.abs(v-b.PredictedLogDamage))))
  expected=M[(M.LocationID==loc)&(M.Model==model)].EffectiveDF.iloc[0];max_edf=max(max_edf,abs(float(f['edf']-expected)));refits+=1
 prior=pd.read_csv(PROJECT/'Derived/SpectrumReference'/unit.name/'Predictions.csv')
 for new,old in [('L1_A1','A1'),('L2_A2_3','A2_3')]:
  a=P[P.Model==new].merge(prior[prior.Model==old],on=['CaseID','LocationID'],validate='one_to_one',suffixes=('_new','_old'))
  assert (a.Lambda_new==a.Lambda_old).all()
  max_binding=max(max_binding,float(np.max(np.abs(a.PredictedLogDamage_new-a.PredictedLogDamage_old))))
P=pd.concat(preds,ignore_index=True);Meta=pd.concat(meta,ignore_index=True);Sel=pd.concat(selections,ignore_index=True)
check('All saved predictions from independent coefficient evaluation',max_coef,1e-8)
check('Independent tuning and refitting of every channel model',max_refit,1e-8)
check('All candidate losses across the inner folds',max_inner,1e-8)
check('Independent effective degrees of freedom for every smoother',max_edf,1e-7)
check('Predictions and selected penalties for the linear reference models',max_binding,1e-9)
assert refits==len(Meta)
assert not P.duplicated(['Partition','Target','Scale','Model','CaseID','LocationID']).any()
if args.stage=='formal':assert len(P)==423360 and len(Meta)==6300 and len(preds)==40
else:assert len(Meta)==630 and len(preds)==4
verification=dict(Passed=True,Stage=args.stage,Units=len(preds),Models=len(Meta),Predictions=len(P),IndependentRetunedModels=refits,
 MaximumCoefficientReplayDifference=max_coef,MaximumRefitDifference=max_refit,MaximumInnerLossDifference=max_inner,
 MaximumEffectiveDFDifference=max_edf,MaximumBindingDifference=max_binding,ProtocolSHA256=ph,
 MATLABCodeSHA256=gate['CodeSHA256'],PythonCodeSHA256=sha(__file__),
 OriginalCycleArrays=len(ci),OriginalCycleRecords=len(cy))
if args.stage=='formal':
 P['SquaredError']=P.Residual**2;P['AbsoluteError']=P.Residual.abs()
 contrasts=[('C1_A1_Cubic','C2_A2_Quadratic'),('C1_A1_Cubic','C3_A1_CubicPlusP3'),('L1_A1','C1_A1_Cubic'),('L2_A2_3','C2_A2_Quadratic'),('L1_A1','L2_A2_3'),('C1_A1_Cubic','L2_A2_3')]
 rng=np.random.default_rng(protocol['Evaluation']['Bootstrap']['Seed']);nboot=protocol['Evaluation']['Bootstrap']['Replicates']
 metrics=[];effects=[];conditions=[]
 for (partition,target,scale),d in P.groupby(['Partition','Target','Scale'],sort=True):
  strata=[('All','All',d)]+[('Member',v,x) for v,x in d.groupby('Member',sort=True)]+[('DLC',v,x) for v,x in d.groupby('DLC',sort=True)]
  for st,sv,x in strata:
   for model,g in x.groupby('Model',sort=True):
    metrics.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Model=model,Rows=len(g),Conditions=g.ConditionID.nunique(),
     MSE=g.SquaredError.mean(),RMSE=np.sqrt(g.SquaredError.mean()),MAE=g.AbsoluteError.mean()))
   cm=x.groupby(['ConditionID','DLC','Model'],sort=True).SquaredError.mean().unstack('Model').reset_index()
   chunks=[rng.choice(g.index.to_numpy(),(nboot,len(g)),replace=True) for _,g in cm.groupby('DLC',sort=True)];bi=np.concatenate(chunks,axis=1)
   for base,new in contrasts:
    a=cm[base].to_numpy();b=cm[new].to_numpy();ra=np.sqrt(a.mean());rb=np.sqrt(b.mean());ba=np.sqrt(a[bi].mean(1));bb=np.sqrt(b[bi].mean(1))
    dlo,dhi=np.quantile(bb-ba,[.025,.975]);glo,ghi=np.quantile(1-bb/ba,[.025,.975])
    effects.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Contrast=new+'-'+base,BaseModel=base,NewModel=new,
     BaseRMSE=ra,NewRMSE=rb,DeltaRMSE=rb-ra,RelativeGain=1-rb/ra,DeltaLow95=dlo,DeltaHigh95=dhi,GainLow95=glo,GainHigh95=ghi,
     GainAbove0=bool(rb<ra),GainAtLeast2=bool(1-rb/ra>=.02),GainAtLeast5=bool(1-rb/ra>=.05),GainAtLeast10=bool(1-rb/ra>=.1),
     Conditions=len(cm),BootstrapReplicates=nboot,IntervalMeaning='Condition evaluation-weight sensitivity given saved fits'))
    for i,r in cm.iterrows():conditions.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Contrast=new+'-'+base,
     ConditionID=r.ConditionID,DLC=r.DLC,BaseMSE=a[i],NewMSE=b[i],DeltaMSE=b[i]-a[i]))
 pd.DataFrame(metrics).to_csv(OUT/'ModelMetrics.csv',index=False)
 E=pd.DataFrame(effects);E.to_csv(OUT/'PairedEffects_Summary.csv',index=False)
 pd.DataFrame(conditions).to_csv(OUT/'ConditionPairedEffects.csv',index=False)
 Meta.to_csv(OUT/'AllFitMetadata.csv',index=False)
 summary=Meta.groupby(['Partition','Target','Scale','Model'],sort=True).agg(Fits=('LocationID','size'),ContinuousTerms=('ContinuousTerms','first'),EffectiveDFMean=('EffectiveDF','mean'),
  ContinuousEDFMean=('ContinuousEffectiveDF','mean'),ContinuousEDFMin=('ContinuousEffectiveDF','min'),ContinuousEDFMax=('ContinuousEffectiveDF','max'),
  TrainingRMSEMean=('TrainingRMSE','mean'),SelectedInnerMSEMean=('SelectedInnerMSE','mean')).reset_index()
 summary.to_csv(OUT/'CapacityDiagnostics_Summary.csv',index=False)
 Sel[Sel.Selected.astype(bool)].groupby(['Partition','Target','Scale','Model','Lambda'],sort=True).size().rename('SelectedFits').reset_index().to_csv(OUT/'LambdaSelection_Frequency.csv',index=False)
 D=[]
 for (target,scale),d in E[E.Stratum=='All'].groupby(['Target','Scale'],sort=True):
  m=d[(d.BaseModel=='C1_A1_Cubic')&(d.NewModel=='C2_A2_Quadratic')].sort_values('Partition')
  n=d[(d.BaseModel=='C1_A1_Cubic')&(d.NewModel=='C3_A1_CubicPlusP3')].sort_values('Partition')
  main=bool((m.RelativeGain>0).all());nested=bool((n.RelativeGain>0).all())
  cls='Both predefined controls support the shape increment' if main and nested else ('Nested added shape is supported, with function-class dependence in the equal-term comparison' if nested else ('Equal-term comparison favours shape; nested shape main effect is not stable' if main else 'Nonlinear control does not retain stable pooled shape advantage'))
  D.append(dict(Target=target,Scale=scale,MatchedTermsGainP1=m.RelativeGain.iloc[0],MatchedTermsGainP2=m.RelativeGain.iloc[1],
   NestedGainP1=n.RelativeGain.iloc[0],NestedGainP2=n.RelativeGain.iloc[1],MatchedTermsBothPositive=main,NestedBothPositive=nested,
   BothControlsAtLeast5Percent=bool((m.RelativeGain>=.05).all() and (n.RelativeGain>=.05).all()),EvidenceClass=cls))
 pd.DataFrame(D).to_csv(OUT/'NonlinearControls_DecisionTable.csv',index=False)
 verification['SummariesWritten']=True
pd.DataFrame(checks).to_csv(V/f'H1_{args.stage.title()}_IndependentChecks.csv',index=False)
(V/f'H1_{args.stage.title()}_IndependentVerification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(json.dumps(verification,indent=2))
