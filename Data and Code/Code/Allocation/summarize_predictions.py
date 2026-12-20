


import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
METHODS=['ReferenceGP','HomoML','RepDiagPopulation','RepDiagFinite6','RepCovFinite6']
MEASURES=['N','SSE','SAE','SAERate','Damage','DamageRate','SSEMean','SSEWithin']
def save(root,name,rows):
    pd.DataFrame(rows).to_csv(root/'results'/name,index=False,float_format='%.17g')
def endpoints(A,W,di,scope,scale):
                                                                       
                                                                
    groups=[np.arange(len(di))] if scope=='ArchiveCase' else [np.where(di==d)[0] for d in sorted(set(di))]
    values=[]
    for ix in groups:
        s=np.einsum('rmacv,cd->rmadv',A[:,:,:,ix,:],W[ix],optimize=True)
        mse=s[...,1]/s[...,0];wp=s[...,2 if scale=='Damage' else 3]/s[...,4 if scale=='Damage' else 5]
        values.append(np.stack([mse,wp,s[...,6]/s[...,0],s[...,7]/s[...,0]],axis=-1))
    E=np.mean(values,axis=0)
    return np.concatenate([E[...,0:1],np.sqrt(E[...,0:1]),E[...,1:]],axis=-1)
def quant(x):return np.quantile(x,[.025,.975],method='hazen')
def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--source-root',type=Path);a=p.parse_args();root=a.output_root
    audit=json.loads((root/'diagnostics/Independent_Python_Verification.json').read_text());assert audit['Passed'] and audit['FormalComplete']
    files=sorted((root/'results/condition_metrics').glob('*.csv'));assert len(files)==1200
    T=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);registry=pd.read_csv(root/'shared/Bootstrap_Conditions.csv');conditions=registry.ConditionID.tolist();di=registry.DLC.values
    groups=pd.read_csv(root/'shared/Bootstrap_Groups.csv');endpointrows=[];pairedrows=[];summary=[];bootstrap=[];comparisons=[];dlcrows=[];dlcsummary=[];drawsave={}
    metrics=['LogMSE','LogRMSE','WAPE','ConditionMeanMSE','WithinConditionMSE']
    for g in groups.itertuples(index=False):
        G=T[(T.Target==g.Target)&(T.Partition==g.Partition)&(T.Budget==g.Budget)];reps=sorted(G.Repetition.unique());assert len(reps)==(20 if g.Budget==72 else 10)
        index=pd.MultiIndex.from_product([reps,METHODS,['Coverage','Replication'],conditions],names=['Repetition','Method','Arm','ConditionID'])
        A=G.set_index(['Repetition','Method','Arm','ConditionID'])[MEASURES].reindex(index).values.reshape(len(reps),5,2,56,8);assert np.isfinite(A).all()
        W=np.loadtxt(root/'shared'/f'Bootstrap_Weights_G{g.Group:02d}.csv',delimiter=',');assert W.shape==(56,2500) and (W.sum(0)==56).all()
        key=dict(Target=g.Target,Partition=g.Partition,Budget=g.Budget)
        for scope in ['ArchiveCase','DLCEqual']:
          for scale in ['Damage','DamageRate']:
            P=endpoints(A,np.ones((56,1)),di,scope,scale)[...,0,:];B=endpoints(A,W,di,scope,scale)
            delta=P[:,:,0,:]-P[:,:,1,:];gain=1-P[:,:,0,:]/P[:,:,1,:]
            bd=B[:,:,0,:]-B[:,:,1,:];bg=1-B[:,:,0,:]/B[:,:,1,:]
            for mi,method in enumerate(METHODS):
                for ri,rep in enumerate(reps):
                    for ai,arm in enumerate(['Coverage','Replication']):endpointrows.append(dict(**key,Method=method,Repetition=rep,Arm=arm,Scale=scale,Scope=scope,**dict(zip(metrics,P[ri,mi,ai]))))
                    pairedrows.append(dict(**key,Method=method,Repetition=rep,Scale=scale,Scope=scope,**{'Delta'+m:delta[ri,mi,k] for k,m in enumerate(metrics)},**{'Gain'+m:gain[ri,mi,k] for k,m in enumerate(metrics[:3])}))
                for k,m in enumerate(metrics):
                    q=np.quantile(delta[:,mi,k],[.25,.75]);ci=quant(bd[:,mi,:,k].mean(0));point=delta[:,mi,k].mean()
                    summary.append(dict(**key,Method=method,Scope=scope,Scale=scale,Metric=m,NAllocation=len(reps),MeanDelta=point,Q25=q[0],Q75=q[1],CoverageWins=int((delta[:,mi,k]<-1e-14).sum()),ReplicationWins=int((delta[:,mi,k]>1e-14).sum()),FixedFitLo=ci[0],FixedFitHi=ci[1]))
                dpoint=(gain[:,mi,0]-gain[:,mi,2]).mean();dboot=(bg[:,mi,:,0]-bg[:,mi,:,2]).mean(0)
                row=dict(**key,Method=method,Scale=scale,Scope=scope,NBootstrap=2500,Seed=202610113)
                for k,m in [(0,'LogMSEGain'),(2,'WAPEGain')]:
                    q=quant(bg[:,mi,:,k].mean(0));row.update({m:gain[:,mi,k].mean(),m+'Lo':q[0],m+'Hi':q[1]})
                q=quant(dboot);row.update(ProtocolGainDifferenceLogMSEMinusWAPE=dpoint,ProtocolGainDifferenceLo=q[0],ProtocolGainDifferenceHi=q[1]);bootstrap.append(row)
                drawsave[f'G{g.Group}_{scope}_{scale}_{method}_delta']=bd[:,mi].mean(0)
                drawsave[f'G{g.Group}_{scope}_{scale}_{method}_gain']=bg[:,mi].mean(0)
                                                                                      
            for mi,method in enumerate(METHODS):
                if mi==1:continue
                for ai,arm in enumerate(['Coverage','Replication']):
                    for k,m in enumerate(metrics[:3]):
                        diff=P[:,mi,ai,k]-P[:,1,ai,k];boot=(B[:,mi,ai,:,k]-B[:,1,ai,:,k]).mean(0);q=quant(boot)
                        comparisons.append(dict(**key,Method=method,Comparator='HomoML',ComparisonType='EngineReference' if mi==0 else 'NoiseCovariance',Arm=arm,Scope=scope,Scale=scale,Metric=m,MeanDelta=diff.mean(),Q25=np.quantile(diff,.25),Q75=np.quantile(diff,.75),MethodWins=int((diff<0).sum()),NAllocation=len(reps),FixedFitLo=q[0],FixedFitHi=q[1]))
        for d in sorted(set(di)):
            ix=np.where(di==d)[0];part=A[:,:,:,ix,:].sum(3);total=A.sum(3)
            pd0=endpoints(A[:,:,:,ix,:],np.ones((len(ix),1)),di[ix],'ArchiveCase','Damage')[...,0,:]
            bd0=endpoints(A[:,:,:,ix,:],W[ix],di[ix],'ArchiveCase','Damage')
            for mi,method in enumerate(METHODS):
                for k,m in enumerate(metrics[:3]):
                    delta=pd0[:,mi,0,k]-pd0[:,mi,1,k];boot=(bd0[:,mi,0,:,k]-bd0[:,mi,1,:,k]).mean(0);q=quant(boot)
                    dlcsummary.append(dict(**key,Method=method,DLC=d,Metric=m,MeanDelta=delta.mean(),FixedFitLo=q[0],FixedFitHi=q[1],CoverageWins=int((delta<0).sum()),NAllocation=len(reps)))
            for mi,method in enumerate(METHODS):
                for ri,rep in enumerate(reps):
                    for ai,arm in enumerate(['Coverage','Replication']):
                        x=part[ri,mi,ai];s=total[ri,mi,ai]
                        dlcrows.append(dict(**key,Method=method,Repetition=rep,Arm=arm,DLC=d,LogMSE=x[1]/x[0],LogRMSE=np.sqrt(x[1]/x[0]),WAPE=x[2]/x[4],RateWAPE=x[3]/x[5],AdditiveLogMSE=x[1]/s[0],AdditiveWAPE=x[2]/s[4],AdditiveRateWAPE=x[3]/s[5]))
        print(f'SUMMARY {key}',flush=True)
    for name,rows in [('Endpoint_Metrics.csv',endpointrows),('Paired_Allocation_Contrasts.csv',pairedrows),('Paired_Summary.csv',summary),('Primary_ConditionBootstrap.csv',bootstrap),('Method_Comparisons.csv',comparisons),('DLC_Endpoints_Contributions.csv',dlcrows),('DLC_Paired_Summary.csv',dlcsummary)]:save(root,name,rows)
    np.savez_compressed(root/'results/Bootstrap_Draws.npz',**drawsave)
    Q=[];U=[]
    for f in sorted((root/'results/units').glob('*/Model_Parameters.csv')):
        info=json.loads((f.parent/'Unit.json').read_text());M=pd.read_csv(f);M=M[M.Method!='ReferenceGP'].copy()
        for k in ['Target','Partition','Budget','Repetition','OuterFold','Arm']:M[k]=info[k]
        theta=np.array([json.loads(x) for x in M.Parameters]);sf2=np.exp(2*theta[:,-2]);M['JitterVariance']=1e-10*(1+sf2);M['JitterToSignalVariance']=M.JitterVariance/sf2
        Q.append(M.drop(columns=['Parameters']));U.append(info)
    Q=pd.concat(Q,ignore_index=True);Q.to_csv(root/'results/Optimizer_Diagnostics.csv',index=False,float_format='%.17g')
    agg=[]
    for keys,M in Q.groupby(['Target','Method','Budget','Arm']):
        agg.append(dict(zip(['Target','Method','Budget','Arm'],keys))|dict(Fits=len(M),Warnings=int(M.NumericalWarning.sum()),Continuations=int((M.OptimizerCalls>1).sum()),MaxProjectedGradient=M.ProjectedGradientInf.max(),MaxKKT=M.KKTStationarityInf.max(),ActiveBoundFits=int(((M.ActiveLowerCount+M.ActiveUpperCount)>0).sum()),MaxJitter=M.JitterVariance.max(),MaxJitterToSignal=M.JitterToSignalVariance.max()))
    save(root,'Optimizer_Summary.csv',agg)
    bridge={}
    report=dict(Passed=True,FormalComplete=True,Units=len(U),PairedFiveFoldAllocations=60,PrimaryScalarFits=sum(u['PrimaryScalarFits'] for u in U),UniqueConditionPredictions=sum(u['UniquePredictionRows'] for u in U),ExpandedCasePredictions=sum(u['ExpandedCasePredictionRows'] for u in U),NewModelScalarFits=len(Q),OptimizerCalls=sum(u['OptimizerCalls'] for u in U),NumericalWarnings=int(Q.NumericalWarning.sum()),Continuations=int((Q.OptimizerCalls>1).sum()),MaximumProjectedGradient=float(Q.ProjectedGradientInf.max()),MaximumKKT=float(Q.KKTStationarityInf.max()),OriginalBootstrapBridge=bridge,FixedFitBootstrap=2500)
    (root/'diagnostics/Formal_Complete.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
