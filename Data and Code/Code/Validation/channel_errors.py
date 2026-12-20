from pathlib import Path
import numpy as np,pandas as pd
import sys
G=Path(__file__).resolve().parents[2]
A=Path(sys.argv[1]).resolve()
assert A!=G and G not in A.parents
A.mkdir(exist_ok=True,parents=True)
pred=pd.read_csv(G/'Results/Shape/Predictions.csv')
raw=pd.read_csv(G/'Derived/Spectra/AnalysisRows.csv')
rows=[]; cases=[]; conditions=[]; intervals=[]
for (tar,partition),f in pred[pred.OracleDiagnostic==0].groupby(['Target','PartitionLabel']):
    K={'My':5,'Mz':3}[tar]
    nchan={'My':42,'Mz':21}[tar]
    key=f[['CaseID','ConditionID','OuterFold']].drop_duplicates().sort_values(['ConditionID','CaseID']).set_index('CaseID')
    assert key.index.is_unique and key.shape[0]==336 and key.ConditionID.nunique()==56
    assert (key.groupby('ConditionID').OuterFold.nunique()==1).all() and (key.groupby('ConditionID').size()==6).all()
    ref=raw[raw.Target==tar].pivot(index='CaseID',columns='LocationID',values='Damage').loc[key.index].sort_index(axis=1)
    a=ref.to_numpy()
    assert a.shape==(336,nchan) and np.all(a>0)
    zz=np.log10(a)
    def sel(x):
        order=np.argsort(-x,axis=1,kind='stable')
        return order[:,0],np.sort(order[:,:K],axis=1)
    lead,real=sel(zz)
    tr=np.empty_like(a)
    for fold in key.OuterFold.unique():
        test=(key.OuterFold==fold).values
        tr[test]=a[~test].mean(axis=0)
    fixlead,fix=sel(tr)
    deviates=np.any(fix!=real,axis=1)
    for meth,sub in f.groupby('Method'):
        def panel(v):
            return sub.pivot(index='CaseID',columns='LocationID',values=v).loc[key.index,ref.columns].to_numpy()
        assert np.max(abs(panel('LogDamage')-zz))<1e-11
        est=panel('PredLogDamage')
        assert np.max(np.ptp(est.reshape(56,6,nchan),axis=1))<1e-10
        predlead,top=sel(est)
        err=(est-zz).reshape(56,6,nchan)
        means=err.mean(axis=1,keepdims=True)
        scatter=err-means
        mse=lambda x:np.mean(x**2)
        share=lambda x:mse(x.mean(axis=-1))/mse(x)
        def split(x):
            common=x.mean(axis=-1,keepdims=True)
            return [mse(common),mse(x-common)]
        ms,mp=split(means)
        ss,sp=split(scatter)
        assert abs(ms+mp+ss+sp-mse(err))<1e-12
        assert abs(mse(err)-mse(means)-mse(scatter))<1e-12
        assert abs(mse(err.mean(axis=-1))-mse(means.mean(axis=-1))-mse(scatter.mean(axis=-1)))<1e-12
        recall=lambda x:np.array([len(set(y).intersection(z))/K for y,z in zip(x,real)])
        correct=(real==top).all(axis=1)
        same=(top==fix).all(axis=1)
        rows.append(dict(component=tar,partition=partition,model=meth,k=K,all_cases=len(a),leaders=len(np.unique(lead)),leader_accuracy=(predlead==lead).mean(),baseline_leader_accuracy=(fixlead==lead).mean(),baseline_exact=np.sum(~deviates),baseline_recall=recall(fix).mean(),unusual_cases=deviates.sum(),conditions_with_deviations=key.ConditionID[deviates].nunique(),exact=correct.sum(),recall=recall(top).mean(),matches_baseline=same.sum(),unusual_cases_recovered=(deviates&correct).sum(),unusual_recall=recall(top)[deviates].mean(),logRMSE=mse(err)**0.5,WAPE=np.abs(10.0**est-a).sum()/a.sum(),common_share=share(err),six_mean_common_share=share(means),seed_common_share=share(scatter),six_mean_MSE=mse(means),within_condition_MSE=mse(scatter),within_condition_share=mse(scatter)/mse(err),mean_common_MSE=ms,mean_profile_MSE=mp,scatter_common_MSE=ss,scatter_profile_MSE=sp))
        if meth=='LowRankGP':
            lev=means[:,0].mean(axis=1)
            proj=means[:,0]-lev[:,None]
            deviations=scatter.mean(axis=2)
            x=pd.DataFrame({
                'component':tar, 'partition':partition,
                'condition':key.ConditionID.to_numpy()[::6],
                'fold':key.OuterFold.to_numpy()[::6],
                'mean_shift':lev,
                'mean_common_MSE':lev**2,
                'mean_profile_MSE':(proj**2).mean(axis=1),
                'scatter_common_MSE':(deviations**2).mean(axis=1),
                'scatter_profile_MSE':((scatter-deviations[:,:,None])**2).mean(axis=(1,2)),
                'baseline_misses':deviates.reshape(56,6).sum(axis=1),
                'gp_misses':(~correct).reshape(56,6).sum(axis=1)
            })
            cols=['mean_common_MSE','mean_profile_MSE','scatter_common_MSE','scatter_profile_MSE']
            np.testing.assert_allclose(x[cols].sum(axis=1),(err**2).mean(axis=(1,2)),rtol=1e-11,atol=1e-15)
            conditions.append(x)
            folder=G/'Results/Shape'
            order=pd.read_csv(folder/(partition+'_BootstrapConditions.csv'))
            weights=pd.read_csv(folder/(partition+'_BootstrapWeights.csv'))[order.WeightColumn].to_numpy()
            assert weights.shape==(2500,56)
            for dlc in order.DLC.unique():
                part=order.DLC==dlc
                assert np.all(weights[:,part].sum(axis=1)==part.sum())
            v=x.set_index('condition').loc[order.ConditionID,cols].to_numpy()
            u=np.vstack((np.ones(56),weights))@v/56
            for scale,i,j in [('ConditionMean',[0],[0,1]),('AllRuns',[0,2],[0,1,2,3]),('Within',[2],[2,3])]:
                y=u[:,i].sum(axis=1)/u[:,j].sum(axis=1)
                assert abs(y[0]-share({'ConditionMean':means,'AllRuns':err,'Within':scatter}[scale]))<1e-12
                intervals.append([tar,partition,scale,y[0],*np.quantile(y[1:],[.025,.975])])
            for i in range(len(key)):
                cases.append(dict(component=tar,partition=partition,simulation=key.index[i],condition=key.ConditionID.iloc[i],fold=key.OuterFold.iloc[i],unusual=int(deviates[i]),exact=int(correct[i]),same_as_fixed=int(same[i]),missed=' '.join(ref.columns[j] for j in sorted(set(real[i])-set(top[i])))))
t=pd.DataFrame(rows)
t.to_csv(A/'conditional_ranking.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
pd.DataFrame(cases).to_csv(A/'ranking_cases.csv',index=False,encoding='utf-8-sig')

pd.concat(conditions,ignore_index=True).to_csv(A/'condition_components.csv',index=False,float_format='%.17g')
pd.DataFrame(intervals,columns=['component','partition','scale','share','p025','p975']).to_csv(A/'shift_intervals.csv',index=False,float_format='%.17g')
