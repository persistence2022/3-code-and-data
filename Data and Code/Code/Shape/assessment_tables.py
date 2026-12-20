import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def write(frame, path):
    if path.exists():
        raise FileExistsError(path)
    frame.to_csv(path, index=False)


def distribution(row, name, x):
    x = x.to_numpy(dtype=float)
    for stat, v in zip(["Mean", "Median", "Min", "Max", "Q25", "Q75"],
                       [x.mean(), np.median(x), x.min(), x.max(), *np.quantile(x, [.25, .75])]):
        row[name + "_" + stat] = v


def design_tables(inputs, output):
    labels = read(ROOT / "Derived" / "OuterAssignments.csv")
    assert labels.groupby("Partition").PartitionSeed.nunique().eq(1).all()
    seeds = labels.set_index("Partition").PartitionSeed.to_dict()
    for design in ["Original", "CommonAnchor"]:
        a = read(inputs / (design + "_Errors.csv"))
        a = a.loc[a.Scope.eq("All")]
        rows = []
        for keys, g in a.groupby(["Partition", "Budget", "Target", "Method", "Scope"]):
            values = g.pivot(index="Repetition", columns="Arm", values="LogRMSE")
            assert not values.isna().any().any()
            c, r = values.Coverage, values.Replication
            assert len(c) == {72: 20, 108: 10}[keys[1]]
            v = dict(Partition=keys[0], PartitionSeed=seeds[keys[0]], Budget=keys[1],
                     Target=keys[2], Method=keys[3], Scope=keys[4], NPairedRepetitions=len(c),
                     CoverageLowerRMSECount=int((c < r).sum()),
                     ReplicationLowerRMSECount=int((r < c).sum()),
                     ExactTieCount=int((c == r).sum()))
            distribution(v, "DeltaRMSE", c - r)
            distribution(v, "RelativeRMSEChangePercent", 100 * (c - r) / r)
            distribution(v, "RMSE_Coverage", c)
            distribution(v, "RMSE_Replication", r)
            distribution(v, "DeltaConditionMeanMSE", c ** 2 - r ** 2)
            rows.append(v)
        res = pd.DataFrame(rows)
        p = res.loc[res.Method.eq("IndependentLocationGP")]
        assert len(p) == 8 and len(res) == 24
        write(p, output / (design + "_PrimaryIndependentGP_Summary.csv"))
        write(res, output / (design + "_AllModels.csv"))

    ranks = read(inputs / "ChannelRanks.csv")
    keys = ["Target"]
    scores = ranks.groupby(keys, as_index=False).agg(
        Cases=("CaseID", "nunique"),
        DistinctTop1Locations=("TrueTop1Location", "nunique"),
        DistinctTopKSets=("TrueTopKSet", "nunique"),
        MedianTopKBoundaryRelativeGap=("TopKBoundaryRelativeGap", "median"),
        MinimumTopKBoundaryRelativeGap=("TopKBoundaryRelativeGap", "min"))
    assert len(ranks) == 672 and scores.Cases.eq(336).all()
    write(scores, output / "RankStructureSummary.csv")
    for name, end in [("TrueTop1Location", "TrueTop1"), ("TrueTopKSet", "TrueTopKSet")]:
        freq = ranks.groupby(keys + [name], as_index=False).CaseID.nunique()
        write(freq.rename(columns={"CaseID": "CaseCount"}), output / (end + "Frequency.csv"))
    q = read(inputs / "TrainingRanks.csv")
    q["Method"] = "TrainOnlyConstantMemberRank"
    summary = q.groupby(["PartitionLabel", "Target", "Method"], as_index=False).agg(
        Cases=("CaseID", "nunique"), TopKRecall=("TopKRecall", "mean"),
        Top1Regret=("Top1Regret", "mean"),
        PositiveRegretCases=("Top1Regret", lambda x: int((x > 0).sum())))
    assert len(q) == 2016 and summary.Cases.eq(336).all()
    write(summary, output / "TrainingRankSummary.csv")


def profile_tables(shape, output):
    v = read(shape / "EndpointMetrics.csv")
    v = v.loc[v.Scope.eq("ArchiveCase")]
    rows = []
    for (part, target), r in v.groupby(["PartitionLabel", "Target"]):
        x = r.set_index("Method")
        assert x.index.is_unique and len(x) == 7
        fixed, dlc, shared = x.loc["GlobalShapeScalarGP"], x.loc["DLCShapeScalarGP"], x.loc["LowRankGP"]
        o, d = x.loc["GlobalShapeOracle"], x.loc["DLCShapeOracle"]
        for method in (fixed, dlc, shared, o, d, x.loc["Rank1GP"]):
            assert np.isclose(method.LogMSE, method.AmplitudeMSE + method.ShapeMSE, atol=1e-12, rtol=0)
        rows.append(dict(PartitionLabel=part, Target=target,
                         GlobalShapeMSE=fixed.ShapeMSE, DLCShapeMSE=dlc.ShapeMSE,
                         DLCShapeReduction=1 - dlc.ShapeMSE / fixed.ShapeMSE,
                         SelectedShapeMSE=shared.ShapeMSE,
                         SelectedAmplitudeShare=shared.AmplitudeMSE / shared.LogMSE,
                         DLCGPRelativeLogRMSE=dlc.LogRMSE / shared.LogRMSE - 1,
                         DLCGPRelativeWAPE=dlc.WAPE / shared.WAPE - 1,
                         GlobalGPRelativeLogRMSE=fixed.LogRMSE / shared.LogRMSE - 1,
                         GlobalGPRelativeWAPE=fixed.WAPE / shared.WAPE - 1,
                         GlobalOracleLogMSE=o.LogMSE, DLCOracleLogMSE=d.LogMSE,
                         Rank1LogMSE=x.loc["Rank1GP", "LogMSE"],
                         GlobalOracleWAPE=o.WAPE, GlobalGPWAPE=fixed.WAPE,
                         TopKRecall=shared.TopKRecall, Top1Regret=shared.Top1Regret))
    assert len(rows) == 6
    write(pd.DataFrame(rows), output / "SpatialProfileEffects.csv")
    cases = read(shape / "CaseMetrics.csv")
    ids = ["PartitionLabel", "Target", "CaseID"]
    rc = cases.pivot(index=ids, columns="Method", values="TopKRecall")
    assert not rc.isna().any().any() and rc.shape == (2016, 7)
    profiles = ["GlobalShapeScalarGP", "DLCShapeScalarGP", "GlobalShapeOracle", "DLCShapeOracle"]
    frames = []
    for ref in ["LowRankGP", "Rank1GP"]:
        delta = rc[profiles].sub(rc[ref], axis=0).reset_index()
        differences = delta.melt(id_vars=ids, var_name="Method", value_name="TopKRecallDelta")
        differences["Reference"] = ref
        frames.append(differences)
    differences = pd.concat(frames, ignore_index=True)
    write(differences[ids + ["TopKRecallDelta", "Method", "Reference"]],
          output / "Ranking_Casewise_Differences.csv")
    group = ["PartitionLabel", "Target", "Method", "Reference"]
    summary = differences.groupby(group, as_index=False).agg(
        Mean=("TopKRecallDelta", "mean"), Min=("TopKRecallDelta", "min"),
        Max=("TopKRecallDelta", "max"),
        MismatchedCases=("TopKRecallDelta", lambda x: int((x != 0).sum())))
    write(summary, output / "Ranking_Casewise_Summary.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", type=Path)
    p.add_argument("--design", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    if out.is_relative_to(ROOT) or not (a.shape or a.design):
        raise ValueError("Choose a new output directory outside Data and Code and supply inputs.")
    out.mkdir(parents=True, exist_ok=False)
    if a.shape:
        profile_tables(a.shape, out)
    if a.design:
        design_tables(a.design, out)


if __name__ == "__main__":
    main()
