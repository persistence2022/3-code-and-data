from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import pandas as pd,numpy as np
import json
import sys
G=Path(__file__).resolve().parents[2]
A=Path(sys.argv[1]).resolve()
assert A!=G and G not in A.parents
A.mkdir(exist_ok=True,parents=True)
c=G/'Results'/'CycleContributions'
def load(path):return pd.read_csv(path,float_precision='round_trip')
q=load(G/'Derived/Spectra/AnalysisRows.csv')
added=load(c/'CycleContributions.csv').rename(columns={'LoadComponent':'Target'})
q=q.merge(added,on=['CaseID','Target','StationIndex'],validate='many_to_one')
source=load(G/'Results/SourceGroups/SourceGroups.csv')
q=q.merge(source[['ConditionID','SourceGroup']],on='ConditionID',validate='many_to_one')
assert len(q)==21168
q['log3']=np.log10(q.MomentRate3)
q['log5']=np.log10(q.MomentRate5)
q['h']=np.log10(q.Upper05/q.P3)
q=q.rename(columns={'Upper05':'shape_05'})
np.testing.assert_allclose(q.LogDamage,q.LogRate+np.log10(q.Duration),atol=3e-13,rtol=0)
key=['Target','CaseID','LocationID']
sh=load(c/'SharePredictions.csv').rename(columns={'R3Share':'R3H'})
jo=load(c/'JointPredictions.csv')
ks=key+['Partition','OuterFold']
lookup=sh[ks+['RD','R3','R35','R3H']].merge(jo,on=ks,validate='one_to_one')
assert len(lookup)==3*len(q)
cross=lookup[['CaseID','Target','Partition','OuterFold']].drop_duplicates()
spec={'R3':['log3'],'R5':['log5'],'R35':['log3','log5'],'R3H':['log3','h'],'R5H':['log5','h'],'R35H':['log3','log5','h'],'RD':['log3'],'RD5':['log5']}
def fit_frame(x):
    out=np.zeros((len(x),len(spec)))
    dummies=pd.get_dummies(x.DLC).to_numpy(float)
    y=x.LogRate.to_numpy()
    assert len(x)==336 and dummies.shape[1]==5
    outer=x.OuterFold.to_numpy()
    for m,(model,cols) in enumerate(spec.items()):
        z=x[cols].to_numpy(float)
        for fold in np.unique(outer):
            te=outer==fold
            tr=~te
            assert dummies[tr].sum(axis=0).min()>0
            if model.startswith('RD'):
                delta=y[tr]-z[tr,0]
                b=dummies[tr].T@delta/dummies[tr].sum(axis=0)
                out[te,m]=z[te,0]+dummies[te]@b
            else:
                design=np.c_[dummies,(z-z[tr].mean(axis=0))/z[tr].std(axis=0,ddof=1)]
                coef,_,rank,_=np.linalg.lstsq(design[tr],y[tr],rcond=None)
                assert rank==design.shape[1]
                out[te,m]=design[te]@coef
    out+=np.log10(x.Duration.to_numpy())[:,None]
    return pd.concat([x,pd.DataFrame(out,index=x.index,columns=list(spec))],axis=1)
with (G/'Code/Mechanical/PROTOCOL.json').open(encoding='utf-8-sig') as f:
    protocol=json.load(f)['bootstrap']
absolute=load(G/'Results/Mechanical/Figure_H1_Strong_References_Data.csv')
paired=load(c/'JointEffects.csv')
r5rows=[]
results=[];sums=[];detail=[]
for part in ('P1','P2','Speed','Source17'):
    if part!='Source17':
        x=q.merge(cross[cross.Partition==part],on=['CaseID','Target'],validate='many_to_one')
    else:
        x=q.assign(Partition=part,OuterFold=q.SourceGroup)
    assert len(x)==21168
    assert (x.groupby(['Target','ConditionID']).OuterFold.nunique()==1).all()
    if part in ('Speed','Source17'):
        assert (x.groupby(['Target','SourceGroup']).OuterFold.nunique()==1).all()
    z=pd.concat([fit_frame(g) for _,g in x.groupby(['Target','LocationID'])],axis=0).sort_index()
    models=list(spec)
    assert np.isfinite(z[models].to_numpy()).all()
    pairs=[('R35','R5'),('R5','R3'),('R35H','R3H'),('R35H','R35'),('R35H','R5H'),('RD5','RD')]
    if part!='Source17':
        z=z.merge(lookup[lookup.Partition==part],on=ks,suffixes=('','_ref'),validate='one_to_one')
        assert len(z)==21168
        for m in ('RD','R3','R35','R3H','R35H'):
            mx=float(np.max(np.abs(z[m]-z[m+'_ref'])))
            assert mx<5e-10,(part,m,mx)
    z[ks+['ConditionID','SourceGroup','LogDamage']+list(spec)].to_csv(A/f'moment_predictions_{part}.csv',index=False,float_format='%.17g')
    unit={'Speed':'WindSpeed','Source17':'SourceGroup'}.get(part,'ConditionID')
    u=sorted(z[unit].unique())
    rng=np.random.default_rng(429733+['P1','P2','Speed','Source17'].index(part))
    if unit=='ConditionID':
        w=np.zeros((100000,len(u)),np.int16)
        for _,g in z[['DLC',unit]].drop_duplicates().groupby('DLC'):
            j=sorted(u.index(a) for a in g[unit])
            w[:,j]=rng.multinomial(len(j),[1/len(j)]*len(j),size=100000)
    else:
        w=rng.multinomial(len(u),[1/len(u)]*len(u),size=100000)
    assert (w.sum(1)==len(u)).all()
    ids=z[[unit,'DLC']].drop_duplicates(unit).set_index(unit).loc[u].DLC.to_numpy()
    if part in ('P1','P2'):
        ixpart=int(part[-1])
        wa=np.zeros((int(protocol['replicates']),len(u)),int)
        original_rng=np.random.default_rng(int(protocol['seed'])+ixpart)
        for dlc in sorted(set(ids)):
            k=np.flatnonzero(ids==dlc)
            draws=original_rng.integers(len(k),size=(len(wa),len(k)))
            for j,id0 in enumerate(k):
                wa[:,id0]=(draws==j).sum(axis=1)
        assert np.all(wa.sum(axis=1)==56)
    for target,g in z.groupby('Target'):
        yy=g[models].to_numpy()
        d=g.Damage.to_numpy()
        a=(yy-g.LogDamage.to_numpy()[:,None])**2
        b=np.abs(10.0**yy-d[:,None])
        row=np.array([u.index(s) for s in g[unit]])
        ag=np.zeros((len(u),2+2*len(models)))
        np.add.at(ag,row,np.c_[np.ones(len(d)),d,a,b])
        for ix,uid in enumerate(u):
            for j,name in enumerate(models):
                detail.append([part,target,unit,uid,name,ag[ix,0],ag[ix,1],ag[ix,j+2],ag[ix,j+2+len(models)]])
        v=np.r_[np.ones((1,len(u))),w]@ag
        se=np.sqrt(v[:,2:2+len(models)]/v[:,0:1])
        ae=v[:,2+len(models):]/v[:,1:2]
        for j,name in enumerate(models):
            sums.append([part,target,name,len(d),len(u),se[0,j],ae[0,j]])
        if part in ('P1','P2'):
            babs=wa@ag
            rm=np.sqrt(babs[:,2:2+len(models)]/babs[:,0:1])
            aw=babs[:,2+len(models):]/babs[:,1:2]
            for key,name in [('R3','J3_FreeSlope_DLC'),('R35','J3J5_FreeSlope_DLC'),('R5','J5_FreeSlope_DLC')]:
                j=models.index(key)
                stats=[se[0,j],*np.quantile(rm[:,j],[.025,.975]),ae[0,j],*np.quantile(aw[:,j],[.025,.975])]
                if key=='R5':
                    r5rows.append([ixpart,target,'All','All',name,len(d),len(u),*stats])
                else:
                    record=absolute.query('Partition==@ixpart and Target==@target and Model==@name')
                    assert len(record)==1 and np.max(abs(record.iloc[0,7:].to_numpy(float)-stats))<1e-10
        for new,ref in pairs:
            for loss,values in [('logRMSE',se),('WAPE',ae)]:
                delta=values[:,models.index(new)]-values[:,models.index(ref)]
                if part!='Source17' and new=='R35H' and ref in ('R3H','R35'):
                    legacy='R3Share' if ref=='R3H' else 'R35'
                    test=paired.query('Partition==@part and Target==@target and Reference==@legacy and Metric==@loss')
                    row=test[['Difference','Lower','Upper']].to_numpy(float)
                    assert len(test)==1 and np.max(abs(row[0]-[delta[0],*np.quantile(delta[1:],[.025,.975])]))<1.e-10,(part,target,new,ref,loss,row[0],delta[0],np.quantile(delta[1:],[.025,.975]))
                results.append([part,target,new,ref,loss,delta[0],*np.quantile(delta[1:],[.025,.975])])
def write(fname,values,columns):
    df=pd.DataFrame(values,columns=columns.split())
    df.to_csv(A/(fname+'.csv'),encoding='utf-8-sig',index=False,float_format='%.13g')
    return df
df=write('moment_refits',sums,'validation component model entries blocks logRMSE WAPE')
dr=write('moment_contrasts',results,'validation component model versus loss change p025 p975')
write('moment_blocks',detail,'validation component kind block model entries damage SSE SAE')

assert len(r5rows)==4
pd.DataFrame(r5rows,columns=absolute.columns).to_csv(A/'fifth_rate_levels.csv',index=False,float_format='%.17g')
