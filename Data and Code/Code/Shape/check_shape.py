
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1];W=R.parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def raw_truth():
    f=W/'Derived/Damage_Labels.xlsx';rows=[]
    for j,(sheet,member) in enumerate(zip(['bar11','bar12','bar21','bar22','bar31','bar32'],['Tower','Tower','Brace','Brace','Horizontal','Horizontal'])):
        x=pd.read_excel(f,sheet_name=sheet)
        a=x.iloc[:,1].astype(str).str.replace('dm','-',regex=False).str.replace('d','',regex=False).astype(float)
        u=x.iloc[:,2].astype(str).str.replace('v','',regex=False).astype(float);seed=x.iloc[:,3].astype(str).str.replace('s','',regex=False).astype(int)
        height=x.iloc[:,4].astype(str).str.replace('m','',regex=False).astype(float);az=45*(j%2)
        case=x.iloc[:,0].astype(str)+'|a'+a.map(lambda z:f'{z:g}')+'|u'+u.map(lambda z:f'{z:g}')+'|s'+seed.astype(str)
        loc=height.map(lambda z:f'h{z:04.1f}')+'|'+member+f'|az{az}'
        for target,col in [('My',5)]+([('Mz',6)] if az==0 else []):
            rows.append(pd.DataFrame(dict(Target=target,CaseID=case,LocationID=loc,Damage=x.iloc[:,col])))
    t=pd.concat(rows,ignore_index=True).set_index(['Target','CaseID','LocationID']).sort_index()
    assert t.index.is_unique and len(t)==21546
    return t,f

def native_gp(replay):
    scale=replay['Scale'];center=replay['Center']
    if replay['Constant']:
        return np.full(len(replay['Metadata']['TestingCases']),replay['ConstantValue']*scale+center)
    mean=np.asarray(replay['PredictorLocation']);sd=np.asarray(replay['PredictorScale'])
    x=(np.asarray(replay['XTrainRaw'])-mean)/sd;xt=(np.asarray(replay['XTestRaw'])-mean)/sd
    p=np.asarray(replay['KernelParameters']);ls=p[:-1];sf=p[-1]
    k=sf**2*np.exp(-.5*np.sum(((xt[:,None,:]-x[None,:,:])/ls)**2,axis=2))
    pred=float(replay['Beta'])+k@np.asarray(replay['Alpha']).reshape(-1)
                                                                        
    kt=sf**2*np.exp(-.5*np.sum(((x[:,None,:]-x[None,:,:])/ls)**2,axis=2))
    alpha=np.asarray(replay['Alpha']).reshape(-1)
    residual=(kt+replay['Sigma']**2*np.eye(len(x)))@alpha+float(replay['Beta'])-np.asarray(replay['YTrainNormalized']).reshape(-1)
    assert np.max(np.abs(residual))<2e-6, np.max(np.abs(residual))
    return pred*scale+center

def compare(a,b,atol=2e-10,rtol=2e-9):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);assert a.shape==b.shape,(a.shape,b.shape)
    diff=np.abs(a-b);assert np.all(diff<=atol+rtol*np.abs(b)),np.max(diff)
    return float(np.max(diff)) if diff.size else 0.

def case_metrics(p):
    keys=['PartitionLabel','Target','OuterFold','CaseID','ConditionID','DLC','Duration','Method','OracleDiagnostic']
    p=p.sort_values(keys+['LocationID'],kind='stable').copy();g=p.groupby(keys,sort=True,dropna=False)
    p['TrueA']=g.LogDamage.transform('mean');p['PredA']=g.PredLogDamage.transform('mean')
    p['e2']=(p.PredLogDamage-p.LogDamage)**2;p['am2']=(p.PredA-p.TrueA)**2
    p['sh2']=((p.PredLogDamage-p.PredA)-(p.LogDamage-p.TrueA))**2
    p['SAE']=np.abs(10**p.PredLogDamage-p.Damage);p['SAERate']=p.SAE/p.Duration;p['DR']=p.Damage/p.Duration
    n=g.Damage.transform('size');k=np.ceil(.1*n)
    p['TruthRank']=g.Damage.rank(method='first',ascending=False);p['PredRank']=g.PredLogDamage.rank(method='first',ascending=False)
    p['Hit']=((p.TruthRank<=k)&(p.PredRank<=k)).astype(float)/k;p['Chosen']=np.where(p.PredRank==1,p.Damage,0)
    g=p.groupby(keys,sort=True,dropna=False)
    q=g.agg(NLocations=('Damage','size'),LogMSE=('e2','mean'),AmplitudeMSE=('am2','mean'),ShapeMSE=('sh2','mean'),SAE=('SAE','sum'),SumDamage=('Damage','sum'),SAERate=('SAERate','sum'),SumDamageRate=('DR','sum'),TopKRecall=('Hit','sum'),Chosen=('Chosen','sum'),Max=('Damage','max'),TrueLogAmplitude=('TrueA','first'),PredLogAmplitude=('PredA','first'))
    q['Top1Regret']=(q.Max-q.Chosen)/q.Max;q['TopK']=np.ceil(.1*q.NLocations)
    return q.drop(columns=['Chosen','Max'])

def summary(c):
    keys=['PartitionLabel','Target','Method','OracleDiagnostic'];rows=[]
    def vals(v):
        return dict(LogMSE=v.LogMSE.mean(),LogRMSE=np.sqrt(v.LogMSE.mean()),AmplitudeMSE=v.AmplitudeMSE.mean(),ShapeMSE=v.ShapeMSE.mean(),WAPE=v.SAE.sum()/v.SumDamage.sum(),DamageRateWAPE=v.SAERate.sum()/v.SumDamageRate.sum(),TopKRecall=v.TopKRecall.mean(),Top1Regret=v.Top1Regret.mean())
    for key,v in c.groupby(keys,sort=True):
        sub=[]
        for dlc,z in v.groupby('DLC'):
            d=dict(zip(keys,key));d.update(Scope='DLC',DLC=dlc,Cases=len(z),Conditions=z.ConditionID.nunique());d.update(vals(z));rows.append(d);sub.append(d)
        d=dict(zip(keys,key));d.update(Scope='ArchiveCase',DLC='All',Cases=len(v),Conditions=v.ConditionID.nunique());d.update(vals(v));rows.append(d)
        d=d.copy();d['Scope']='DLCEqual'
        for k in vals(v):d[k]=np.mean([x[k] for x in sub])
        d['LogRMSE']=np.sqrt(d['LogMSE']);rows.append(d)
    return pd.DataFrame(rows)

def bootstrap_check(c,out):
    obs=pd.read_csv(out/'ConditionBootstrap.csv');draws=pd.read_csv(out/'ConditionBootstrap_Draws.csv');allerr=0.;count=0
    for part in c.PartitionLabel.unique():
        columns=pd.read_csv(out/f'{part}_BootstrapConditions.csv');weights=pd.read_csv(out/f'{part}_BootstrapWeights.csv')[columns.WeightColumn].to_numpy().T
        assert weights.shape==(56,2500) and np.all(weights.sum(axis=0)==56)
        for dlc in columns.DLC.unique():
            mask=columns.DLC.eq(dlc);assert np.all(weights[mask].sum(axis=0)==mask.sum())
        weights=np.column_stack([np.ones(56),weights])
        for q in obs[obs.PartitionLabel.eq(part)].itertuples(index=False):
            arrays=[]
            for method in [q.Method,q.Reference]:
                z=c[c.PartitionLabel.eq(part)&c.Target.eq(q.Target)&c.Method.eq(method)]
                h=z.groupby('ConditionID').agg(LogMSE=('LogMSE','mean'),AmplitudeMSE=('AmplitudeMSE','mean'),ShapeMSE=('ShapeMSE','mean'),SAE=('SAE','sum'),SumDamage=('SumDamage','sum'),SAERate=('SAERate','sum'),SumDamageRate=('SumDamageRate','sum'),TopKRecall=('TopKRecall','mean'),Top1Regret=('Top1Regret','mean')).reindex(columns.ConditionID)
                result={k:h[k].to_numpy()@weights/56 for k in ['LogMSE','AmplitudeMSE','ShapeMSE','TopKRecall','Top1Regret']}
                result['LogRMSE']=np.sqrt(result['LogMSE']);result['WAPE']=(h.SAE.to_numpy()@weights)/(h.SumDamage.to_numpy()@weights);result['DamageRateWAPE']=(h.SAERate.to_numpy()@weights)/(h.SumDamageRate.to_numpy()@weights);arrays.append(result)
            ds=draws[draws.PartitionLabel.eq(part)&draws.Target.eq(q.Target)&draws.Method.eq(q.Method)&draws.Reference.eq(q.Reference)].sort_values('BootstrapID')
            metrics={k+'Delta':arrays[0][k]-arrays[1][k] for k in arrays[0]}
            for k in ['LogRMSE','WAPE']:metrics[k+'RelativeChange']=(arrays[0][k]-arrays[1][k])/arrays[1][k]
            for name,v in metrics.items():
                allerr=max(allerr,compare(ds[name],v[1:]))
                allerr=max(allerr,compare([getattr(q,name),getattr(q,name+'Lo'),getattr(q,name+'Hi')],[v[0],*np.quantile(v[1:],[.025,.975],method='hazen')]))
                count+=len(v)+2
    return allerr,count

def main(stage):
    start=time.time();out=R/stage.capitalize();gate={'ProtocolSHA256':sha(Path(__file__).parent/'PROTOCOL.json')};checksums=0
    codehash=sha(Path(__file__).parent/'run_shape.m')
    raw,rawpath=raw_truth();p=pd.read_csv(out/'Predictions.csv');saved=pd.read_csv(out/'CaseMetrics.csv');profile=pd.read_csv(out/'TrainingProfiles.csv')
    index=pd.MultiIndex.from_frame(p[['Target','CaseID','LocationID']]);truth=raw.reindex(index).Damage.to_numpy();assert np.isfinite(truth).all()
    raw_error=float(np.max(np.abs(p.Damage-truth)/truth));assert raw_error<1e-12
    p['Damage']=truth;p['LogDamage']=np.log10(truth)
    ref=case_metrics(p);actual=saved.set_index(ref.index.names).reindex(ref.index)
    maximum=max(compare(actual[n],ref[n]) for n in ref.columns)
    assert np.max(np.abs(saved.LogMSE-saved.AmplitudeMSE-saved.ShapeMSE))<1e-11
    profile_error=gp_error=0.;units=0
    for folder in sorted(x for x in out.iterdir() if x.is_dir()):
        replay=json.loads((folder/'GPReplay.json').read_text());m=replay['Metadata'];part=m['PartitionLabel'];target=m['Target'];fold=m['OuterFold'];tr=m['TrainingCases'];te=m['TestingCases']
        assert not set(x.rsplit('|s',1)[0] for x in tr)&set(x.rsplit('|s',1)[0] for x in te)
        z=np.log10(raw.loc[target].loc[tr].reset_index().pivot(index='CaseID',columns='LocationID',values='Damage').sort_index())
        s=z.sub(z.mean(axis=1),axis=0);global_shape=s.mean()
        env=pd.DataFrame({'CaseID':tr});env['DLC']=env.CaseID.str.split('|').str[0]
        profiles=profile[profile.PartitionLabel.eq(part)&profile.Target.eq(target)&profile.OuterFold.eq(fold)]
        for dlc,rows in profiles.groupby('ProfileDLC'):
            refb=global_shape if dlc=='Global' else s.loc[env.loc[env.DLC.eq(dlc),'CaseID']].mean()
            profile_error=max(profile_error,compare(rows.LogShape,refb.reindex(rows.LocationID)))
        a=native_gp(replay)
        ss=saved[saved.PartitionLabel.eq(part)&saved.Target.eq(target)&saved.OuterFold.eq(fold)&saved.Method.eq('GlobalShapeScalarGP')].set_index('CaseID').reindex(te)
        gp_error=max(gp_error,compare(ss.PredLogAmplitude,a,atol=2e-7,rtol=2e-8))
        ztest=np.log10(raw.loc[target].loc[te].reset_index().pivot(index='CaseID',columns='LocationID',values='Damage').sort_index())
        for method in ['GlobalShapeScalarGP','DLCShapeScalarGP','GlobalShapeOracle','DLCShapeOracle']:
            pv=p[p.PartitionLabel.eq(part)&p.Target.eq(target)&p.OuterFold.eq(fold)&p.Method.eq(method)]
            for case,grp in pv.groupby('CaseID'):
                prof='Global' if method.startswith('Global') else case.split('|')[0]
                b=profiles[profiles.ProfileDLC.eq(prof)].set_index('LocationID').LogShape.reindex(grp.LocationID)
                amp=ztest.loc[case].mean() if method.endswith('Oracle') else a[te.index(case)]
                maximum=max(maximum,compare(grp.PredLogDamage,amp+b.to_numpy(),atol=2e-7,rtol=2e-8))
        units+=1
    aggregate_error=bootstrap_error=0.;bootstrap_values=0
    if stage=='formal':
        keys=['PartitionLabel','Target','Method','OracleDiagnostic','Scope','DLC'];r=summary(saved).set_index(keys).sort_index();o=pd.read_csv(out/'EndpointMetrics.csv').set_index(keys).sort_index()
        aggregate_error=max(compare(o[k],r[k]) for k in r.columns)
        bootstrap_error,bootstrap_values=bootstrap_check(saved,out)
    report=dict(Passed=True,AnalysisID='SpatialProfiles',Stage=stage,ProtocolSHA256=gate['ProtocolSHA256'],CodeSHA256=codehash,InputAndUnitFileHashesVerified=checksums,RawWorkbookSHA256=sha(rawpath),Units=units,PredictionRows=len(p),CaseMethodRows=len(saved),TrainingProfileRows=len(profile),MaxRawDamageRelativeError=raw_error,MaxEndpointOrPredictionAbsoluteError=maximum,MaxTrainingProfileError=profile_error,MaxIndependentKernelReplayError=gp_error,MaxAggregateError=aggregate_error,MaxBootstrapError=bootstrap_error,BootstrapValuesVerified=bootstrap_values,VerifierSHA256=sha(Path(__file__)),ElapsedSeconds=time.time()-start)
    (R/f'Shape_{stage.capitalize()}Verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','formal'],nargs='?',default='formal');parser.add_argument('--root',type=Path,default=R);parser.add_argument('--project-root',type=Path,default=None)
    args=parser.parse_args();R=args.root.resolve();W=args.project_root.resolve() if args.project_root else R.parent;main(args.stage)
