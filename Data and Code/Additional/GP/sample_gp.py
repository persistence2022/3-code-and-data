from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SEED=202612212
PARTITIONS=20
DRAWS=4
QUOTA={"DLC12":16,"DLC24A":4,"DLC24B":4,"DLC24C":6,"DLC64":6}

def schedule(data,out):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    sg=pd.read_csv(data/"Results/SourceGroups/SourceGroups.csv")
    z=pd.read_csv(data/"Derived/OuterAssignments.csv")
    labels=z[["ConditionID","DLC","WindSpeed"]].drop_duplicates().merge(sg,on="ConditionID",validate="1:1")
    labels=labels.sort_values("ConditionID").reset_index(drop=True)
    hist=pd.read_csv(data/"Derived/HistoryIndex.csv").dropna(subset=["SourceSuffix"])
    rec=hist[["CaseID","ConditionID","Realization","Duration_s","SourceSuffix"]].merge(labels,on="ConditionID",validate="m:1")
    assert len(rec)==336 and len(labels)==56 and rec.SourceSuffix.nunique()==102
    assert rec.groupby("SourceSuffix").SourceGroup.nunique().max()==1
    case=rec.set_index(["ConditionID","Realization"]).CaseID.to_dict()
    rec=rec.set_index("CaseID")
    main=np.sort(labels.loc[labels.DLC=="DLC12","SourceGroup"].unique())
    fault=np.sort(labels.loc[labels.DLC=="DLC24A","SourceGroup"].unique())
    assert len(main)==9 and len(fault)==5
    folds,alloc=[],[]
    job=0
    for part in range(1,PARTITIONS+1):
        left=np.array_split(rng.permutation(main),5)
        right=np.array_split(rng.permutation(fault),5)
        for fold,(a,b) in enumerate(zip(left,right),1):
            test=labels.SourceGroup.isin(np.r_[a,b])
            held=labels[test]
            train=labels[~test]
            folds.extend((part,fold,c,g) for c,g in zip(held.ConditionID,held.SourceGroup))
            held_suffix=set(rec.loc[rec.ConditionID.isin(held.ConditionID),"SourceSuffix"])
            pools={k:train.loc[train.DLC==k,"ConditionID"].to_numpy() for k in QUOTA}
            parked=train[train.DLC=="DLC64"]
            low=parked.loc[parked.WindSpeed==2,"ConditionID"].to_numpy()
            high=parked.loc[parked.WindSpeed!=2,"ConditionID"].to_numpy()
            for budget in (72,108):
                for draw in range(1,DRAWS+1):
                    seeds=rng.permutation(np.arange(1,7))
                    sets={k:rng.permutation(pools[k])[:n] for k,n in QUOTA.items() if k!="DLC64"}
                    sets["DLC64"]=np.r_[rng.permutation(low)[:2],rng.permutation(high)[:4]]
                    fitseed=int(rng.integers(1,2**31))
                    for arm,divisor in [("Coverage",1),("Replication",2)]:
                        chosen=[c for k,n in QUOTA.items() for c in sets[k][:n//divisor]]
                        nper=budget//len(chosen)
                        ids=[case[c,s] for c in chosen for s in seeds[:nper]]
                        assert len(chosen)==36//divisor and len(ids)==len(set(ids))==budget
                        rows=rec.loc[ids]
                        assert not held_suffix.intersection(rows.SourceSuffix)
                        assert rows.Duration_s.sum()==budget/72*30480
                        assert rows.DLC.value_counts().to_dict()=={k:n*budget//36 for k,n in QUOTA.items()}
                        assert rows[rows.WindSpeed==2].ConditionID.nunique()==2
                        job+=1
                        alloc.extend((job,part,fold,budget,draw,arm,fitseed,i) for i in ids)
    tests=pd.DataFrame(folds,columns=["Part","Fold","ConditionID","GroupID"])
    assert len(tests)==47*PARTITIONS and tests.groupby("Part").ConditionID.nunique().eq(47).all()
    assert tests.groupby(["Part","GroupID"]).Fold.nunique().eq(1).all()
    tests.to_csv(out/"test_folds.csv",index=False)
    assert job==PARTITIONS*DRAWS*2*2*5
    pd.DataFrame(alloc,columns=["Job","Part","Fold","Budget","Draw","Arm","FitSeed","CaseID"]).to_csv(out/"training_cases.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    schedule(a.data,a.out)
