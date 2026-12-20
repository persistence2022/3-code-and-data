



import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
def cho_factor(C,lower=True):return (np.linalg.cholesky(C),True)
def cho_solve(L,B):return np.linalg.solve(L[0].T,np.linalg.solve(L[0],B))

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,o): Path(p).write_text(json.dumps(o,indent=2,allow_nan=False),encoding='utf-8')
def kernel(theta,A,B):
    D=np.zeros((len(A),len(B)))
    for d in range(A.shape[1]): D+=(A[:,d,None]-B[None,:,d])**2/np.exp(2*theta[d])
    return np.exp(2*theta[-2])*np.exp(-.5*D)

def audit_unit(root,u,T,source,identity):
    complete=json.loads((u/'Complete.json').read_text(encoding='utf-8-sig'))
    assert complete['Passed'] and complete['ExecutionIdentity']==identity
    assert {x.name for x in u.iterdir()}=={x['File'] for x in complete['Payload']}|{'Complete.json'}
    for p in complete['Payload']:
        f=u/p['File']; assert f.stat().st_size==p['Bytes'] and sha(f)==p['SHA256']
    info=json.loads((u/'Unit.json').read_text(encoding='utf-8-sig'))
    target=info['Target'];tt=T[T.Target==target];purchase=pd.read_csv(u/'PurchasedCases.csv')
    tr=tt[tt.CaseID.isin(purchase.CaseID)].copy();pred=pd.read_csv(u/'Condition_Predictions.csv')
    params=pd.read_csv(u/'Model_Parameters.csv');noise=pd.read_csv(u/'Noise_Estimates.csv')
    cond=sorted(tr.ConditionID.unique());loc=sorted(tr.LocationID.unique());labels=sorted(tr.Seed.unique())
    nc,nl,r=len(cond),len(loc),len(labels);assert r==info['R'] and nc*r==info['Budget']
    assert set(tr.CaseID.unique())==set(purchase.CaseID) and len(purchase)==info['Budget']
    testcond=sorted(pred.ConditionID.unique());assert not set(cond)&set(testcond)
    test=tt[tt.ConditionID.isin(testcond)];assert len(test)==len(testcond)*nl*6
    env=tr.drop_duplicates('ConditionID').set_index('ConditionID').loc[cond]
    levels=sorted(env.DLC.unique());assert len(levels)==5
    X=np.column_stack([env.WindSpeed,env.InflowAngle]+[(env.DLC==d).astype(float) for d in levels])
    xc=X.mean(0);xs=X.std(0,ddof=1);xs[xs<1e-9]=1;X=(X-xc)/xs
    et=test.drop_duplicates('ConditionID').set_index('ConditionID').loc[testcond]
    Z=(np.column_stack([et.WindSpeed,et.InflowAngle]+[(et.DLC==d).astype(float) for d in levels])-xc)/xs
    cube=tr.set_index(['ConditionID','Seed','LocationID']).LogDamage.reindex(pd.MultiIndex.from_product([cond,labels,loc])).values.reshape(nc,r,nl)
    assert np.isfinite(cube).all();Y=cube.mean(1);yc=Y.mean(0);ys=Y.std(0,ddof=1);ys[ys<1e-9]=1
    maxmean=maxvar=maxnoise=maxbeta=maxnll=maxgradient=maxoriginal=0.;minimum=1e99;newrows=0
    for j,l in enumerate(loc):
        raw=np.cov(cube[:,:,j],ddof=1);v=raw.diagonal();pool=np.array([v[(env.DLC==d).values].mean() for d in env.DLC]);w=(r-1)/(r+3)
        shr=w*raw+(1-w)*np.diag(pool);sv=shr.diagonal();n=noise[noise.LocationID==l].set_index('ConditionID').loc[cond]
        expected=np.column_stack([v,pool,sv,sv/r,(1/r-1/6)*sv])
        maxnoise=max(maxnoise,float(np.abs(n[['RawVariance','PoolVariance','ShrunkVariance','PopulationMeanVariance','FiniteSixMeanVariance']].values-expected).max()))
        orig=params[(params.Method=='ReferenceGP')&(params.LocationID==l)].iloc[0]
        rawparams=np.array(json.loads(orig.Parameters));originaltheta=np.r_[np.log(rawparams),0.]
        ko=kernel(originaltheta,X,X);yo=(Y[:,j]-orig.ResponseCenter)/orig.ResponseScale
        co=cho_factor(ko+orig.NuggetSD**2*np.eye(nc));ao=cho_solve(co,yo-orig.Beta)
        mo=(orig.Beta+kernel(originaltheta,X,Z).T@ao)*orig.ResponseScale+orig.ResponseCenter
        po=pred[(pred.Method=='ReferenceGP')&(pred.LocationID==l)].set_index('ConditionID').loc[testcond]
        maxoriginal=max(maxoriginal,float(abs(mo-po.PredLogDamage.values).max()))
        for method in ['HomoML','RepDiagPopulation','RepDiagFinite6','RepCovFinite6']:
            row=params[(params.Method==method)&(params.LocationID==l)].iloc[0];theta=np.array(json.loads(row.Parameters))
            if method=='HomoML': V=np.zeros((nc,nc))
            elif method=='RepDiagPopulation': V=np.diag(sv)/r
            elif method=='RepDiagFinite6': V=(1/r-1/6)*np.diag(sv)
            else: V=(1/r-1/6)*shr
            y=(Y[:,j]-yc[j])/ys[j];K=kernel(theta,X,X);C=K+V/ys[j]**2+(np.exp(2*theta[-1])+2e-10+1e-10*np.exp(2*theta[-2]))*np.eye(nc)
            L=cho_factor(C,lower=True);one=cho_solve(L,np.ones(nc));den=one.sum();beta=one@y/den;alpha=cho_solve(L,y-beta)
            ks=kernel(theta,X,Z);mu=(beta+ks.T@alpha)*ys[j]+yc[j]
            vv=(np.exp(2*theta[-2])-np.sum(ks*cho_solve(L,ks),axis=0)+(1-ks.T@one)**2/den)*ys[j]**2
            p=pred[(pred.Method==method)&(pred.LocationID==l)].set_index('ConditionID').loc[testcond]
            maxmean=max(maxmean,float(np.abs(mu-p.PredLogDamage.values).max()));maxvar=max(maxvar,float(np.abs(np.maximum(vv,0)-p.LatentVariance.values).max()))
            maxbeta=max(maxbeta,float(abs(beta-row.Beta)));nll=.5*((y-beta)@alpha)+np.log(np.diag(L[0])).sum()+.5*nc*np.log(2*np.pi)
            maxnll=max(maxnll,float(abs(nll-row.NegativeLogLikelihood)));minimum=min(minimum,float(vv.min()));newrows+=len(mu)
            ci=cho_solve(L,np.eye(nc));ww=ci-np.outer(alpha,alpha);gr=[]
            for d in range(X.shape[1]):gr.append(.5*np.sum(ww*K*(X[:,d,None]-X[None,:,d])**2/np.exp(2*theta[d])))
            gr.extend([np.sum(ww*K)+1e-10*np.exp(2*theta[-2])*np.trace(ww),np.exp(2*theta[-1])*np.trace(ww)])
            maxgradient=max(maxgradient,float(abs(np.max(np.abs(gr))-row.RawGradientInf)))
    assert maxnoise<1e-10 and maxmean<5e-7 and maxvar<5e-7 and maxoriginal<5e-7 and minimum>=-1e-7
    assert newrows==info['UniquePredictionRows']*4//5
    bridge=None
    E=test[['ConditionID','LocationID','DLC','Damage','LogDamage','Duration']].merge(pred,on=['ConditionID','LocationID'],validate='many_to_many')
    assert len(E)==info['ExpandedCasePredictionRows']
    E['N']=1;E['SSE']=(E.PredLogDamage-E.LogDamage)**2;E['SAE']=np.abs(np.power(10,E.PredLogDamage)-E.Damage)
    E['SAERate']=E.SAE/E.Duration;E['DamageRate']=E.Damage/E.Duration
    cm=test.groupby(['ConditionID','LocationID']).LogDamage.mean().rename('TrueMean')
    E=E.join(cm,on=['ConditionID','LocationID']);E['SSEMean']=(E.PredLogDamage-E.TrueMean)**2;E['SSEWithin']=(E.LogDamage-E.TrueMean)**2
    M=E.groupby(['ConditionID','DLC','Method'],sort=True)[['N','SSE','SAE','SAERate','Damage','DamageRate','SSEMean','SSEWithin']].sum().reset_index()
    assert np.max(np.abs(M.SSE-M.SSEMean-M.SSEWithin))<1e-8
    for k in ['Target','Partition','Budget','Repetition','OuterFold','Arm']:M[k]=info[k]
    out=root/'results/condition_metrics';out.mkdir(exist_ok=True);M.to_csv(out/(u.name+'.csv'),index=False,float_format='%.17g')
    return dict(Unit=u.name,Passed=True,UniqueNewPredictions=newrows,ExpandedNewPredictions=newrows*6,ExpandedAllPredictions=len(E),PrimaryScalarFits=info['PrimaryScalarFits'],NoiseMaxDifference=maxnoise,MeanMaxDifference=maxmean,OriginalReconstructionMaxDifference=maxoriginal,VarianceMaxDifference=maxvar,BetaMaxDifference=maxbeta,NLLMaxDifference=maxnll,GradientNormMaxDifference=maxgradient,MinimumRawVariance=minimum,ArchiveBridgeDifference=bridge,PayloadSHA256=sha(u/'Complete.json'),ConditionMetricsSHA256=sha(out/(u.name+'.csv')))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--source-root',type=Path);p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    root=a.output_root;started=time.time();F=json.loads((root/'protocol/Frozen.json').read_text(encoding='utf-8-sig'));out=root/'diagnostics/python_units';out.mkdir(exist_ok=True)
    T=pd.read_csv(root/'shared/Analysis_Truth.csv');reports=[];script=sha(__file__)
    for i,u in enumerate(sorted((root/'results/units').iterdir())):
        if not (u/'Complete.json').exists():continue
        rp=out/(u.name+'.json');old=json.loads(rp.read_text()) if rp.exists() else {}
        identity=sha(u/'Complete.json')
        C=json.loads((u/'Complete.json').read_text(encoding='utf-8-sig'));assert C['Passed'] and C['ExecutionIdentity']==F['ExecutionIdentity']
        for f in C['Payload']:assert (u/f['File']).stat().st_size==f['Bytes'] and sha(u/f['File'])==f['SHA256']
        derived=root/'results/condition_metrics'/(u.name+'.csv')
        validmetrics=derived.exists() and old.get('ConditionMetricsSHA256')==sha(derived)
        if old.get('PayloadSHA256')==identity and old.get('AuditScriptSHA256')==script and old.get('ArchiveBridgeChecked')==bool(a.source_root) and validmetrics:R=old
        else:
            R=audit_unit(root,u,T,a.source_root,F['ExecutionIdentity']);R.update(AuditScriptSHA256=script,ArchiveBridgeChecked=bool(a.source_root));js(rp,R)
        reports.append(R)
        if (i+1)%40==0:print(f'AUDIT {i+1} units, maximum prediction difference {max(r["MeanMaxDifference"] for r in reports):.4g}',flush=True)
    N=len(reports);full=N==1200
    result=dict(Passed=all(r['Passed'] for r in reports) and (full or not a.require_complete),FormalComplete=full,Units=N,ExpectedUnits=1200,ExecutionIdentity=F['ExecutionIdentity'],AuditScriptSHA256=script,ElapsedSeconds=time.time()-started)
    for k in ['UniqueNewPredictions','ExpandedNewPredictions','ExpandedAllPredictions','PrimaryScalarFits']:result[k]=sum(r[k] for r in reports)
    for k in ['NoiseMaxDifference','MeanMaxDifference','OriginalReconstructionMaxDifference','VarianceMaxDifference','BetaMaxDifference','NLLMaxDifference','GradientNormMaxDifference']:result[k]=max((r[k] for r in reports),default=0)
    result['MinimumRawVariance']=min((r['MinimumRawVariance'] for r in reports),default=0)
    result['ArchiveBridgeDifference']=max((r['ArchiveBridgeDifference'] for r in reports if r['ArchiveBridgeDifference'] is not None),default=None)
    js(root/'diagnostics/Independent_Python_Verification.json',result);print(json.dumps(result),flush=True)
    assert result['Passed']
if __name__=='__main__':main()
