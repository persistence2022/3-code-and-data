from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parents[2]
METHODS = ["StateInterpolation", "TunedStateInterpolation", "LSBoost",
           "IndependentLocationGP", "LowRankGP", "Rank1GP"]
METRICS = ["logRMSE", "WAPE", "Recall", "Regret", "AmplitudeShare"]
def read(p):
    return pd.read_csv(p, float_precision="round_trip")

def scores(t, order, w):
    k = 5 if t.Target.iloc[0] == "My" else 3
    t = t.sort_values(["CaseID", "LocationID"])
    assert t.groupby("CaseID").size().nunique() == 1
    n = t.LocationID.nunique()
    assert n in (21,42) and len(t)==336*n
    ids = t[["CaseID","ConditionID"]].drop_duplicates().reset_index(drop=True)
    assert len(ids)==336 and ids.ConditionID.nunique()==56
    y, v, d = (t[key].to_numpy().reshape(336,n) for key in ["LogDamage","PredLogDamage","Damage"])
    a = np.argsort(-d,axis=1,kind="stable")[:, :k]
    b = np.argsort(-v,axis=1,kind="stable")[:, :k]
    recall = (a[:, :, None] == b[:, None, :]).sum((1,2))/k
    regret = 1 - d[np.arange(336),b[:,0]]/d.max(1)
    e = v-y
    stats = pd.DataFrame(dict(Condition=ids.ConditionID, sq=(e**2).mean(1),
        sae=abs(10.**v-d).sum(1), amount=d.sum(1), hits=recall, shortfall=regret,
        level=e.mean(1)**2)).groupby("Condition").mean().loc[order]
    assert stats.shape==(56,6) and np.isfinite(stats).all().all()
    m = (w @ stats.to_numpy())/56.
    return np.column_stack([np.sqrt(m[:,0]),m[:,1]/m[:,2],m[:,3],m[:,4],m[:,5]/m[:,0]])

def compare(output, fitted=None):
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    reference = read(HOME / "Results/Shape/EndpointMetrics.csv")
    for part in ("Partition1","Partition2","Partition3"):
        d = HOME / "Derived/ShapeInputs" / part
        if fitted is not None:
            files = sorted(fitted.glob(part+"_*_F*/Predictions.csv"))
            assert len(files) == 10
        else:
            files = [d/"OutputAblationPredictions.csv", d/"AdditionalBaselinePredictions.csv"]
        p = pd.concat([read(x) for x in files], ignore_index=True)
        assert set(p.Method)==set(METHODS) and len(p)==127008
        assert p.groupby(["Target","ConditionID"]).OuterFold.nunique().max()==1
        assert not p.duplicated(["Target","CaseID","LocationID","Method"]).any()
        cols = read(HOME / "Results/Shape" / (part+"_BootstrapConditions.csv"))
        draws = read(HOME / "Results/Shape" / (part+"_BootstrapWeights.csv"))[cols.WeightColumn]
        assert draws.shape==(2500,56)
        for _, rows in cols.groupby("DLC"):
            assert (draws[rows.WeightColumn].sum(axis=1)==len(rows)).all()
        weights=np.vstack([np.ones(56),draws.to_numpy()])
        for target, sample in p.groupby("Target"):
            check=sample.groupby(["CaseID","LocationID"])
            assert check.size().eq(6).all() and check.LogDamage.nunique().eq(1).all()
            estimates={m:scores(sample[sample.Method==m], cols.ConditionID, weights) for m in METHODS}
            for name,z in estimates.items():
                baseline=estimates["LowRankGP"]
                if name in METHODS[3:]:
                    rows=reference[(reference.PartitionLabel==part)&(reference.Method==name)&
                                   (reference.Scope=="ArchiveCase")&(reference.Target==target)]
                    assert len(rows)==1
                    a=rows.iloc[0]
                    assert np.max(abs(z[0]-[a.LogRMSE,a.WAPE,a.TopKRecall,a.Top1Regret,a.AmplitudeMSE/a.LogMSE])) < 1e-8
                dif=z-baseline
                for j,label in enumerate(METRICS):
                    lo,hi=np.quantile(dif[1:,j],[.025,.975],method="hazen")
                    results.append([part,target,name,label,z[0,j],baseline[0,j],dif[0,j],lo,hi])
    t=pd.DataFrame(results,columns=["Partition","Target","Method","Metric","Estimate","SharedGP","Difference","Low","High"])
    assert len(t)==180
    t.to_csv(output/"EnvironmentalModelComparison.csv", index=False)
    print("Environmental comparisons: 381024 predictions, 36 model estimates per endpoint.")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    ap.add_argument("--fitted",type=Path)
    args=ap.parse_args()
    compare(args.output,args.fitted)
