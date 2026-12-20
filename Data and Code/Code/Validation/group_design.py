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
s=pd.read_csv(G/'Derived/AllocationReference/CommonAnchor/PurchasedCaseSchedules.csv')
k=f[['ConditionID','DLC','WindSpeed']].drop_duplicates().merge(g,on='ConditionID',validate='one_to_one')
assert len(k)==56 and (k.WindSpeed==k.Speed).all()
assert (k.groupby('SourceGroup').size().value_counts().sort_index().tolist()==[12,5])
v=h[['SourceSuffix','CaseID','ConditionID','Realization','Duration_s']].merge(g,on='ConditionID').merge(k[['ConditionID','DLC']],on='ConditionID',validate='many_to_one')
assert v.groupby('SourceSuffix').SourceGroup.nunique().max()==1
assert len(v)==336 and v.SourceSuffix.nunique()==102
lookup=v.set_index(['ConditionID','Realization']).CaseID.to_dict()
v=v.set_index('CaseID')
alloc=[];checks=[];test=[];rng=np.random.default_rng(2026121708)
job=0
quota={'DLC12':16,'DLC24A':4,'DLC24B':4,'DLC24C':6}
for p in [1,2]:
    other=k[k.DLC!='DLC64']
    groups1=np.array_split(rng.permutation(sorted(k.loc[k.DLC=='DLC12','SourceGroup'].unique())),5)
    groups2=np.array_split(rng.permutation(sorted(k.loc[k.DLC=='DLC24A','SourceGroup'].unique())),5)
    for fold,(norm,fault) in enumerate(zip(groups1,groups2),1):
        m=other.SourceGroup.isin(np.r_[norm,fault])
        te=other[m]
        candidates=other[~m]
        cases=v[v.ConditionID.isin(te.ConditionID)]
        test.extend([[p,fold,c,b] for c,b in zip(te.ConditionID,te.SourceGroup)])
        anchor_pool=s[(s.DLC=='DLC64')&(s.Partition==p)&(s.OuterFold==fold)]
        for rep in range(1,21):
            seq={dlc:rng.permutation(sorted(candidates.loc[candidates.DLC==dlc,'ConditionID']))[:q] for dlc,q in quota.items()}
            for B in ([72,108] if rep<=10 else [72]):
                sample=anchor_pool[(anchor_pool.Budget==B)&(anchor_pool.Repetition==rep)]
                order=sample[sample.Arm=='Replication'].drop_duplicates('SeedDrawRank').sort_values('SeedDrawRank').Seed.tolist()
                seeds=order[:B//36]
                assert len(order)==B//18 and len(set(order))==B//18
                assert sample[sample.Arm=='Coverage'].drop_duplicates('SeedDrawRank').sort_values('SeedDrawRank').Seed.tolist()==seeds
                check=[]
                for arm in ['Coverage','Replication']:
                    divisor=1 if arm=='Coverage' else 2
                    part=sample[sample.Arm==arm]
                    ids=list(part.CaseID)
                    for dlc,q in quota.items():
                        ids.extend(lookup[(cc,int(seed))] for cc in seq[dlc][:q//divisor] for seed in order[:B*divisor//36])
                    train=v.loc[ids]
                    assert train.ConditionID.nunique()==36//divisor and len(ids)==B==len(set(ids))
                    assert not set(train.SourceSuffix)&set(cases.SourceSuffix)
                    assert not set(train.ConditionID)&set(cases.ConditionID)
                    assert train.groupby('ConditionID').size().nunique()==1
                    check.append(train)
                    job+=1
                    alloc.extend([[job,p,fold,B,rep,arm,int(part.FitSeed.iloc[0]),case] for case in ids])
                xx,yy=check
                assert set(yy.ConditionID)<set(xx.ConditionID)
                assert xx.Duration_s.sum()==yy.Duration_s.sum()
                assert xx.DLC.value_counts().to_dict()==yy.DLC.value_counts().to_dict()
                assert set(xx[xx.Speed==2].ConditionID)==set(yy[yy.Speed==2].ConditionID) and xx[xx.Speed==2].ConditionID.nunique()==2
                checks.append([p,fold,B,rep,len(te),len(cases),len(set(cases.SourceSuffix)),len(set(cases.SourceSuffix)&(set(xx.SourceSuffix)|set(yy.SourceSuffix)))])
assert job==600
assigned=pd.DataFrame(test,columns=['Part','Fold','ConditionID','GroupID'])
assert (assigned.groupby('Part').ConditionID.nunique()==47).all() and len(assigned)==94
assert (assigned.groupby(['Part','GroupID']).Fold.nunique()==1).all()
assigned.to_csv(A/'group_folds.csv',index=False)
pd.DataFrame(alloc,columns=['Job','Part','Fold','Budget','Rep','Arm','FitSeed','CaseID']).to_csv(A/'group_schedule.csv',index=False)
pd.DataFrame(checks,columns=['Part','Fold','Budget','Rep','ScoredConditions','ScoredRuns','ScoredSuffixes','TrainingTestSuffixOverlap']).to_csv(A/'group_no_overlap.csv',index=False)

df=s.rename(columns={'Partition':'Part','OuterFold':'Fold','Repetition':'Rep'})
key=['Part','Fold','Budget','Rep','Arm']
assert df.groupby(key).FitSeed.nunique().eq(1).all()
df['Job']=df.groupby(key,sort=True).ngroup()+1
assert df.Job.nunique()==600
df[['Job',*key,'FitSeed','CaseID']].to_csv(A/'archive_schedule.csv',index=False)
assign=f[['Partition','OuterFold','ConditionID']].drop_duplicates()
assign=assign.rename(columns={'Partition':'Part','OuterFold':'Fold'})
assert len(assign)==112 and assign.groupby('Part').ConditionID.nunique().eq(56).all()
assign.to_csv(A/'archive_folds.csv',index=False)
