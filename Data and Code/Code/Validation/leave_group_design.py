from pathlib import Path
import pandas as pd,numpy as np
import sys
G=Path(__file__).resolve().parents[2]
A=Path(sys.argv[1]).resolve()
assert A!=G and G not in A.parents
A.mkdir(exist_ok=True,parents=True)
f=pd.read_csv(G/'Derived/OuterAssignments.csv')
g=pd.read_csv(G/'Results/SourceGroups/SourceGroups.csv')
h=pd.read_csv(G/'Derived/HistoryIndex.csv').dropna(subset=['SourceSuffix'])
k=f[['ConditionID','DLC','WindSpeed']].drop_duplicates().merge(g,on='ConditionID',validate='one_to_one')
assert len(k)==56 and (k.WindSpeed==k.Speed).all()
v=h.merge(k[['ConditionID','Speed','SourceGroup','DLC']],on='ConditionID',validate='many_to_one')
assert v.groupby('SourceSuffix').SourceGroup.nunique().max()==1
assert len(v)==336 and v.SourceSuffix.nunique()==102
lookup=v.set_index(['ConditionID','Realization']).CaseID.to_dict()
v=v.set_index('CaseID')
alloc=[];checks=[];test=[];rng=np.random.default_rng(2026121714)
job=0
quota={'DLC12':16,'DLC24A':4,'DLC24B':4,'DLC24C':6,'DLC64':6}
part=3
target=k[k.DLC!='DLC64']
for fold,group in enumerate(sorted(target.SourceGroup.unique()),1):
    te=target[target.SourceGroup==group]
    candidates=k[k.SourceGroup!=group]
    cases=v[v.ConditionID.isin(te.ConditionID)]
    test.extend([[part,fold,c,b] for c,b in zip(te.ConditionID,te.SourceGroup)])
    for rep in range(1,21):
        seq={dlc:rng.permutation(sorted(candidates.loc[candidates.DLC==dlc,'ConditionID']))[:q] for dlc,q in quota.items() if dlc!='DLC64'}
        pool=k[k.DLC=='DLC64']
        seq['DLC64']=np.r_[rng.permutation(sorted(pool.loc[pool.Speed==2,'ConditionID']))[:2],rng.permutation(sorted(pool.loc[pool.Speed!=2,'ConditionID']))[:4]]
        order=rng.permutation(np.arange(1,7))
        fix=int(rng.integers(1,2**31))
        for B in ([72,108] if rep<=10 else [72]):
            check=[]
            for arm in ['Coverage','Replication']:
                divisor=1 if arm=='Coverage' else 2
                ids=[]
                for dlc,q in quota.items():
                    ids.extend(lookup[(cc,int(seed))] for cc in seq[dlc][:q//divisor] for seed in order[:B*divisor//36])
                train=v.loc[ids]
                assert train.ConditionID.nunique()==36//divisor and len(ids)==B==len(set(ids))
                assert not set(train.SourceSuffix)&set(cases.SourceSuffix)
                assert not set(train.ConditionID)&set(cases.ConditionID)
                assert train.groupby('ConditionID').size().nunique()==1
                check.append(train)
                job+=1
                alloc.extend([[job,part,fold,B,rep,arm,fix,case] for case in ids])
            xx,yy=check
            assert set(yy.ConditionID)<set(xx.ConditionID)
            assert xx.Duration_s.sum()==yy.Duration_s.sum()
            assert xx.DLC.value_counts().to_dict()==yy.DLC.value_counts().to_dict()
            assert set(xx[xx.Speed==2].ConditionID)==set(yy[yy.Speed==2].ConditionID) and xx[xx.Speed==2].ConditionID.nunique()==2
            checks.append([part,fold,B,rep,len(te),len(cases),len(set(cases.SourceSuffix)),len(set(cases.SourceSuffix)&(set(xx.SourceSuffix)|set(yy.SourceSuffix)))])
assert job==840
assigned=pd.DataFrame(test,columns=['Part','Fold','ConditionID','GroupID'])
assert assigned.ConditionID.nunique()==47 and len(assigned)==47
assert (assigned.groupby(['Part','GroupID']).Fold.nunique()==1).all()
assigned.to_csv(A/'loo_folds.csv',index=False)
pd.DataFrame(alloc,columns=['Job','Part','Fold','Budget','Rep','Arm','FitSeed','CaseID']).to_csv(A/'loo_schedule.csv',index=False)
pd.DataFrame(checks,columns=['Part','Fold','Budget','Rep','ScoredConditions','ScoredRuns','ScoredSuffixes','TrainingTestSuffixOverlap']).to_csv(A/'loo_no_overlap.csv',index=False)
