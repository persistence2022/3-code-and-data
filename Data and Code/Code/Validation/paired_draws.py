from pathlib import Path
import numpy as np
import pandas as pd
import sys
G=Path(__file__).resolve().parents[2]
A=Path(sys.argv[1]).resolve()
assert A!=G and G not in A.parents
A.mkdir(exist_ok=True,parents=True)
res=G/'Results'
def save(name,rows):
    t=pd.DataFrame(rows)
    t.to_csv(A/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
    return t
def allocations():
    contrasts=pd.read_csv(res/'Allocation'/'Paired_Allocation_Contrasts.csv')
    metrics=pd.read_csv(res/'Allocation'/'Endpoint_Metrics.csv')
    idx=['Target','Partition','Budget','Method','Repetition']
    c=contrasts.query('Scale=="Damage" and Scope=="ArchiveCase"').set_index(idx).sort_index()
    assert c.index.is_unique and len(c)==600
    d=metrics.query('Scale=="Damage" and Scope=="ArchiveCase"')
    for metric in ['LogRMSE','WAPE','LogMSE']:
        u=d.pivot(index=idx,columns='Arm',values=metric).reindex(c.index)
        assert np.allclose(u.Coverage-u.Replication,c['Delta'+metric],rtol=0,atol=4e-14)
    c=c.reset_index()
    assert not ((c.DeltaWAPE==0)|(c.DeltaLogRMSE==0)).any()
    x=c.DeltaLogRMSE<0
    y=c.DeltaWAPE<0
    c['Both']=x&y
    c['LogOnly']=x&~y
    c['WapeOnly']=~x&y
    c['Neither']=~x&~y
    c['LogWin']=x
    c['WapeWin']=y
    detail=c.groupby(idx[:-1],as_index=False).agg(N=('Both','size'),Both=('Both','sum'),LogOnly=('LogOnly','sum'),WapeOnly=('WapeOnly','sum'),Neither=('Neither','sum'),WinLog=('LogWin','sum'),WinWAPE=('WapeWin','sum'),DeltaLogRMSE=('DeltaLogRMSE','mean'),DeltaWAPE=('DeltaWAPE','mean'),MedianLogRMSE=('DeltaLogRMSE','median'),MedianWAPE=('DeltaWAPE','median'))
    assert len(detail)==40 and (detail.DeltaLogRMSE<0).all() and (detail.DeltaWAPE<0).all()
    save('allocation_by_design',detail)
    g=c.pivot_table(index=['Partition','Budget','Repetition'],columns=['Method','Target'],values='Both',aggfunc='first')
    assert g.shape==(60,10) and not g.isna().any().any()
    info=g['ReferenceGP'].rename(columns=lambda s:'ReferenceGP_both_'+s).copy()
    info['both_metrics_both_components']=g['ReferenceGP'].all(axis=1)
    info['both_in_all_10']=g.all(axis=1)
    info['n_of_10']=g.sum(axis=1)
    save('allocation_by_draw',info.reset_index())
    k=['Partition','Budget','Repetition','OuterFold']
    a=pd.read_csv(G/'Derived/AllocationReference/CommonAnchor/PurchasedCaseSchedules.csv')
    sel=pd.read_csv(G/'Derived/Spectra/AnalysisRows.csv')[['CaseID','Duration_s']].drop_duplicates()
    a=a.merge(sel,on='CaseID',validate='many_to_one')
    h=pd.read_csv(G/'Derived/OuterAssignments.csv')[['Partition','ConditionID','OuterFold']].drop_duplicates().rename(columns={'OuterFold':'ValidationFold'})
    a=a.merge(h,on=['Partition','ConditionID'],validate='many_to_one')
    assert (a.ValidationFold!=a.OuterFold).all()
    folds=0
    for ids,t in a.groupby(k):
        p=t[t.Arm=='Coverage']
        q=t[t.Arm=='Replication']
        assert len(p)==len(q)==ids[1] and p.CaseID.is_unique and q.CaseID.is_unique
        assert p.ConditionID.nunique()==36 and q.ConditionID.nunique()==18 and set(q.ConditionID)<set(p.ConditionID)
        assert p.DLC.value_counts().sort_index().equals(q.DLC.value_counts().sort_index())
        assert p.Duration_s.sum()==q.Duration_s.sum()
        anchors=lambda z:set(z.loc[(z.WindSpeed==2)&(z.DLC=='DLC64'),'ConditionID'])
        assert len(anchors(p))==2 and anchors(p)==anchors(q)
        folds+=1
    assert folds==300
if __name__=='__main__':
    allocations()
