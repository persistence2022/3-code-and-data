from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

import argparse
ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
ROOT=args.package;OUT=args.output;VERIFY=OUT;IN=ROOT/'Derived/Spectra';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol=json.loads((Path(__file__).parent/'PROTOCOL.json').read_text(encoding='utf8'))
T=pd.read_csv(IN/'AnalysisRows.csv');spec=pd.read_csv(IN/'SpectrumDescriptors.csv')
checks=[]
def check(name,error,tol=1e-9,**kw):
    passed=bool(np.isfinite(error) and error<=tol)
    checks.append(dict(Check=name,Error=float(error),Tolerance=tol,Passed=passed,**kw))
    assert passed, checks[-1]



cycle_index=pd.read_csv(IN/'Independent_CycleBinary_Index.csv')
cycle_data=np.memmap(IN/'Cycles_Count_Range_float64le.bin',dtype='<f8',mode='r').reshape(-1,2)
max_n=max_rms=max_j3=max_j5=0.0
n_arrays=0
indexed=spec.set_index(['CaseID','StationIndex','LoadComponent'])
for r in cycle_index.itertuples(index=False):
    row=indexed.loc[(r.CaseID,r.StationIndex,r.LoadComponent)]
    values=cycle_data[r.OffsetPairs:r.OffsetPairs+r.NumberPairs]
    n,rr=values[:,0],values[:,1]
    nc=n.sum();rms=np.sqrt(np.dot(n,rr**2)/nc)
    j3=np.dot(n,rr**3)/row.Duration_s;j5=np.dot(n,rr**5)/row.Duration_s
    max_n=max(max_n,abs(nc-row.EquivalentCycles))
    max_rms=max(max_rms,abs(rms/row.CycleRMS-1))
    max_j3=max(max_j3,abs(j3/row.MomentRate3-1))
    max_j5=max(max_j5,abs(j5/row.MomentRate5-1));n_arrays+=1
check('All 4704 cycle arrays: equivalent cycle counts',max_n,0)
check('All cycle arrays: RMS ranges',max_rms,1e-12)
check('All cycle arrays: third moment rates',max_j3,1e-12)
check('All cycle arrays: fifth moment rates',max_j5,1e-12)
assert n_arrays==4704

def feature(x,scale,model):
    col='PeakToPeak' if scale=='PeakToPeak' else 'CycleRMS'
    cols=[col]
    if model!='A0':cols+=['CycleRate']
    if model in ('A2_3','A2_5'):
        cols+=[('P3' if model=='A2_3' else 'P5')+('' if scale=='PeakToPeak' else '_RMS')]
    return np.log10(x[cols].to_numpy())

def fit(x,y,d,lam):
    levels=np.unique(d);mu=x.mean(0);sd=x.std(0,ddof=1);sd[sd<1e-12]=1
    u=np.column_stack([np.ones(len(d))]+[(d==z).astype(float) for z in levels[1:]])
    a=np.column_stack((u,(x-mu)/sd));pen=np.diag([0.]*len(levels)+[1.]*x.shape[1])
    beta=np.linalg.solve(a.T@a/len(y)+lam*pen,a.T@y/len(y))
    return levels,mu,sd,beta

def predict(f,x,d):
    levels,mu,sd,beta=f
    u=np.column_stack([np.ones(len(d))]+[(d==z).astype(float) for z in levels[1:]])
    return np.column_stack((u,(x-mu)/sd))@beta

predictions=[];refit_checks=0;max_refit_error=0.;max_prediction_error=0.;max_score_error=0.
for unit in sorted((ROOT/'Derived/SpectrumReference').glob('P*_F*_*_*')):
    P=pd.read_csv(unit/'Predictions.csv');predictions.append(P);comp={'Partition':int(P.Partition.iloc[0]),'OuterFold':int(P.OuterFold.iloc[0])}
    mem=pd.read_csv(unit/'CaseMembership.csv');trcases=set(mem[mem.Role.eq('Train')].CaseID)
    tecases=set(mem[mem.Role.eq('Test')].CaseID);assert not trcases&tecases
    target=P.Target.iloc[0];scale=P.Scale.iloc[0]
    D=T[T.Target.eq(target)]
    check('Rate and window residuals agree',np.max(np.abs((P.PredictedLogRate-P.LogRate)-P.Residual)),1e-11,Unit=unit.name)

    coeff=pd.read_csv(unit/'Coefficients.csv')
    for (loc,model),pp in P.groupby(['LocationID','Model'],sort=False):
        bb=pp.merge(D,on=['CaseID','LocationID'],validate='one_to_one',suffixes=('_p',''))
        cc=coeff[(coeff.LocationID==loc)&(coeff.Model==model)]
        continuous=cc.Term.str.startswith('log')
        xc=feature(bb,scale,model);mu=cc.loc[continuous,'TrainingMean'].to_numpy();sd=cc.loc[continuous,'TrainingSD'].to_numpy()
        u=[np.ones(len(bb))]
        for term in cc.loc[~continuous,'Term'].iloc[1:]:u.append((bb.DLC==term.split('=',1)[1]).astype(float).to_numpy())
        xp=np.column_stack(u+list(((xc-mu)/sd).T))@cc.Coefficient.to_numpy()+np.log10(bb.Duration)
        max_prediction_error=max(max_prediction_error,float(np.max(np.abs(xp-bb.PredictedLogDamage))))

    inner=pd.read_csv(unit/'InnerConditions.csv').set_index('ConditionID').InnerFold
    assert inner.index.is_unique and set(inner.index)==set(D[D.CaseID.isin(trcases)].ConditionID) and set(inner)=={1,2,3}
    assert not trcases.intersection(P.CaseID)
    assert not set(inner.index).intersection(D[D.CaseID.isin(P.CaseID)].ConditionID)
    sel=pd.read_csv(unit/'Selection.csv')
    for (loc,model),pp in P.groupby(['LocationID','Model'],sort=False):
        a=D[D.LocationID.eq(loc)&D.CaseID.isin(trcases)].copy();b=pp.merge(D,on=['CaseID','LocationID'],validate='one_to_one',suffixes=('_p',''))
        x=feature(a,scale,model);z=feature(b,scale,model);yy=a.LogRate.to_numpy();dlc=a.DLC.to_numpy();fold=a.ConditionID.map(inner).to_numpy()
        scores=[]
        grid=protocol['H1']['Lambda']
        for lam in grid:
            errors=[]
            for g in range(1,4):
                it=fold!=g;iv=~it
                ff=fit(x[it],yy[it],dlc[it],lam)
                errors.extend((predict(ff,x[iv],dlc[iv])-yy[iv])**2)
            scores.append(np.mean(errors))
        chosen=int(np.argmin(scores));chosen_lam=grid[chosen]
        ss=sel[(sel.LocationID==loc)&(sel.Model==model)].sort_values('Lambda')
        max_score_error=max(max_score_error,float(np.max(np.abs(ss.InnerPooledMSE.to_numpy()-scores))))
        assert np.isclose(chosen_lam,pp.Lambda.iloc[0],rtol=1e-12,atol=0)
        ff=fit(x,yy,dlc,chosen_lam);pr=predict(ff,z,b.DLC.to_numpy())+np.log10(b.Duration)
        check('Independent full retune/refit predictions',np.max(np.abs(pr-b.PredictedLogDamage)),1e-8,Unit=unit.name,LocationID=loc,Model=model)
        max_refit_error=max(max_refit_error,float(np.max(np.abs(pr-b.PredictedLogDamage))))
        refit_checks+=1
check('Every saved prediction from independent coefficient evaluation',max_prediction_error,1e-9)
check('Independent three-fold candidate losses',max_score_error,1e-9)
P=pd.concat(predictions,ignore_index=True)
assert len(P)==338688 and len(predictions)==40 and refit_checks==5040
assert not P.duplicated(['Partition','Target','Scale','Model','CaseID','LocationID']).any()
P['SquaredError']=P.Residual**2;P['AbsoluteError']=np.abs(P.Residual)



metric_rows=[];effects=[];condition_effects=[]
rng=np.random.default_rng(protocol['H1']['Bootstrap']['Seed']);nboot=protocol['H1']['Bootstrap']['Replicates']
for (partition,target,scale),D in P.groupby(['Partition','Target','Scale'],sort=True):
    strata=[('All','All',D)]
    strata += [('Member',v,x) for v,x in D.groupby('Member',sort=True)]
    strata += [('DLC',v,x) for v,x in D.groupby('DLC',sort=True)]
    for st,sv,X in strata:
        for model,G in X.groupby('Model',sort=True):
            metric_rows.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Model=model,
                Rows=len(G),Conditions=G.ConditionID.nunique(),MSE=float(G.SquaredError.mean()),RMSE=float(np.sqrt(G.SquaredError.mean())),MAE=float(G.AbsoluteError.mean())))
        cm=X.groupby(['ConditionID','DLC','Model'],sort=True).SquaredError.mean().unstack('Model').reset_index()
        chunks=[]
        for dlc,g in cm.groupby('DLC',sort=True):
            ix=g.index.to_numpy();chunks.append(rng.choice(ix,(nboot,len(ix)),replace=True))
        bootix=np.concatenate(chunks,axis=1)
        for base,new in [('A0','A1'),('A1','A2_3'),('A1','A2_5')]:
            a=cm[base].to_numpy();b=cm[new].to_numpy()
            ra=float(np.sqrt(a.mean()));rb=float(np.sqrt(b.mean()));delta=rb-ra;gain=1-rb/ra
            aa=np.sqrt(a[bootix].mean(1));bb=np.sqrt(b[bootix].mean(1));d=bb-aa;g=1-bb/aa
            lo,hi=np.quantile(d,[.025,.975]);glo,ghi=np.quantile(g,[.025,.975])
            effects.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Contrast=new+'-'+base,
                BaseModel=base,NewModel=new,BaseRMSE=ra,NewRMSE=rb,DeltaRMSE=delta,RelativeGain=gain,DeltaLow95=lo,DeltaHigh95=hi,
                GainLow95=glo,GainHigh95=ghi,GainAbove0=gain>0,GainAtLeast2=gain>=.02,GainAtLeast5=gain>=.05,GainAtLeast10=gain>=.10,
                Conditions=len(cm),BootstrapReplicates=nboot,IntervalMeaning='DLC-stratified condition evaluation-weight sensitivity; fixed fitted models'))
            for i,row in cm.iterrows():condition_effects.append(dict(Partition=partition,Target=target,Scale=scale,Stratum=st,StratumValue=sv,Contrast=new+'-'+base,
                ConditionID=row.ConditionID,DLC=row.DLC,BaseMSE=a[i],NewMSE=b[i],DeltaMSE=b[i]-a[i]))
pd.DataFrame(metric_rows).to_csv(OUT/'ModelMetrics.csv',index=False)
E=pd.DataFrame(effects);E.to_csv(OUT/'PairedEffects_Summary.csv',index=False)
pd.DataFrame(condition_effects).to_csv(OUT/'ConditionPairedEffects.csv',index=False)


C=pd.read_csv(OUT/'WithinConditionCenteredRows.csv');associations=[];decomposition=[]
for (target,scale),D in C.groupby(['Target','Scale'],sort=True):
    for member,G in [('All',D)]+list(D.groupby('Member',sort=True)):
        x=G[['CenteredLogR','CenteredLogNu']].to_numpy();y=G.CenteredLogRate.to_numpy();er=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        ids=G.ConditionID.to_numpy();metadata=G[['ConditionID','DLC']].drop_duplicates().sort_values('ConditionID').reset_index(drop=True)
        for order in [3,5]:
            z=G['CenteredLogP'+str(order)].to_numpy();ez=z-x@np.linalg.lstsq(x,z,rcond=None)[0]
            cor=float(np.corrcoef(er,ez)[0,1]);beta=float(np.dot(er,ez)/np.dot(ez,ez));full=er-beta*ez
            rr=[]
            for c in metadata.ConditionID:
                mask=ids==c;rr.append([np.dot(er[mask],ez[mask]),np.dot(er[mask],er[mask]),np.dot(ez[mask],ez[mask])])
            rr=np.array(rr);chunks=[]
            for dlc,m in metadata.groupby('DLC',sort=True):
                ix=m.index.to_numpy();chunks.append(rng.choice(ix,(nboot,len(ix)),replace=True))
            bi=np.concatenate(chunks,axis=1);sums=rr[bi].sum(1);corrs=sums[:,0]/np.sqrt(sums[:,1]*sums[:,2]);cl,ch=np.quantile(corrs,[.025,.975])
            associations.append(dict(Target=target,Scale=scale,Member=member,Order=order,PartialCorrelation=cor,PartialCorrelationLow95=cl,PartialCorrelationHigh95=ch,
                PartialSlope=beta,IncrementalExplainedFractionOfA1Residual=1-np.dot(full,full)/np.dot(er,er),Rows=len(G),Conditions=len(metadata),
                Meaning='Centered archive association; interval changes condition weights with fixed residualization'))

            z1=G.CenteredLogNu.to_numpy();z2=order*G.CenteredLogR.to_numpy();z3=z
            total=z1+z2+z3;v=np.var(total,ddof=1)
            for term,a in [('Cycle rate',z1),('Amplitude',z2),('Spectrum shape',z3)]:
                decomposition.append(dict(Target=target,Scale=scale,Member=member,Order=order,Term=term,
                    Variance=float(np.var(a,ddof=1)),CovarianceWithTotal=float(np.cov(a,total,ddof=1)[0,1]),TotalVariance=float(v),
                    SignedCovarianceFraction=float(np.cov(a,total,ddof=1)[0,1]/v),Meaning='Algebraic log moment variability'))
pd.DataFrame(associations).to_csv(OUT/'WithinConditionPartialAssociation.csv',index=False)
pd.DataFrame(decomposition).to_csv(OUT/'LogMomentVarianceDecomposition.csv',index=False)

pd.DataFrame(checks).to_csv(VERIFY/'H1_IndependentChecks.csv',index=False)
status=dict(Passed=True,CycleArrays=n_arrays,FormalUnits=len(predictions),Predictions=len(P),IndependentRetunedModels=refit_checks,MaxCycleMomentError=max(max_j3,max_j5),MaxCoefficientPredictionError=max_prediction_error,MaximumRefitDifference=max_refit_error,MaxInnerLossError=max_score_error,Checks=len(checks),BootstrapReplicates=nboot)
(VERIFY/'SpectrumDetails_Check.json').write_text(json.dumps(status,indent=2),encoding='utf8');print(json.dumps(status))
