"""Paired torsion errors under the two 108-run GP response definitions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CELL = ["ConditionID", "Target", "LocationID"]
PAIR = ["Response", "Part", "Draw"]
KEY = ["Job", *CELL]


def load_design(folder):
    schedule = pd.read_csv(folder / "training_cases.csv")
    schedule = schedule.loc[schedule.Budget == 108]
    assert not schedule.duplicated(["Job", "CaseID"]).any()
    assert schedule.groupby("Job").size().eq(108).all()
    jobs = schedule.drop(columns="CaseID").drop_duplicates()
    assert len(jobs) == jobs.Job.nunique() == 800
    assert jobs.groupby(["Part", "Fold", "Draw"]).FitSeed.nunique().eq(1).all()
    assert not jobs.duplicated(["Part", "Fold", "Draw", "Arm"]).any()
    folds = pd.read_csv(folder / "test_folds.csv")
    assert folds.groupby("Part").ConditionID.nunique().eq(47).all()
    assert folds.groupby(["Part", "GroupID"]).Fold.nunique().eq(1).all()
    assert not folds.duplicated(["Part", "ConditionID"]).any()
    return jobs, folds


def observations(data, folds):
    cols = CELL + ["Seed", "DLC", "WindSpeed", "Damage"]
    raw = pd.read_csv(data / "Derived/Spectra/AnalysisRows.csv", usecols=cols)
    raw = raw.loc[(raw.Target == "Mz") & raw.ConditionID.isin(folds.ConditionID)]
    damage = raw.pivot(index=CELL, columns="Seed", values="Damage").sort_index()
    assert damage.shape == (47 * 21, 6) and (damage > 0).all().all()
    mean = damage.mean(axis=1)
    leader = mean.eq(mean.groupby(level="ConditionID").transform("max"))
    assert leader.sum() == 47
    high = raw.loc[(raw.WindSpeed == 20) & raw.DLC.isin(["DLC24A", "DLC24B", "DLC24C"])]
    assert high.ConditionID.nunique() == 4
    fault = mean.index.get_level_values("ConditionID").isin(high.ConditionID)
    assert fault.sum() == 4 * 21
    return damage, leader.to_numpy(), fault


def score(z, obs, leader, fault):
    pred = np.power(10., z)
    assert np.isfinite(pred).all() and (pred > 0).all()
    ref = obs.mean(axis=1)
    run = pred[:, None] - obs
    bias = pred - ref
    loss = np.maximum(-bias, 0.)
    severe = pred < .5 * ref
    result = {
        "run_logRMSE": np.sqrt(np.mean((z[:, None] - np.log10(obs)) ** 2)),
        "run_WAPE": np.abs(run).sum() / obs.sum(),
        "mean_WAPE": np.abs(bias).sum() / ref.sum(),
        "shortfall": loss.sum() / ref.sum(),
        "excess": np.maximum(bias, 0.).sum() / ref.sum(),
        "severe_fraction": severe.mean(),
        "leader_severe_fraction": severe[leader].mean(),
        "leader_shortfall": loss[leader].sum() / ref[leader].sum(),
        "fault20_contribution": np.abs(run[fault]).sum() / obs.sum(),
        "fault20_under": np.maximum(-run[fault], 0.).sum() / obs.sum(),
        "fault20_over": np.maximum(run[fault], 0.).sum() / obs.sum(),
    }
    assert np.isclose(result["mean_WAPE"], result["shortfall"] + result["excess"])
    assert np.isclose(result["fault20_contribution"], result["fault20_under"] + result["fault20_over"])
    assert result["run_WAPE"] + 1.e-12 >= result["mean_WAPE"]
    return result


def compare(data, out):
    folder = data / "Additional/GP/Output"
    jobs, folds = load_design(folder)
    damage, leader, fault = observations(data, folds)
    scores = []
    for part, block in jobs.groupby("Part"):
        base = pd.read_csv(folder / f"predictions_{80 * (part - 1) + 1:04d}.csv")
        base = base.loc[(base.Target == "Mz") & base.Job.isin(block.Job)]
        alt = pd.read_csv(out / f"predictions_{part:02d}.csv")
        joined = base.merge(alt, on=KEY, validate="1:1", suffixes=("_meanLog", "_logMean"))
        joined = joined.merge(block, on="Job", validate="m:1")
        joined = joined.merge(folds, on=["Part", "Fold", "ConditionID"], validate="m:1")
        assert len(joined) == len(base) == len(alt) == 47 * 21 * 8
        for (draw, arm), table in joined.groupby(["Draw", "Arm"]):
            assert table.Job.nunique() == table.Fold.nunique() == 5
            frame = table.set_index(CELL).sort_index()
            assert frame.index.equals(damage.index)
            for response in ["meanLog", "logMean"]:
                z = frame["PredLogDamage_" + response].to_numpy()
                values = score(z, damage.to_numpy(), leader, fault)
                scores.append(dict(Response=response, Part=part, Draw=draw, Arm=arm, **values))
    long = pd.DataFrame(scores).melt(id_vars=PAIR + ["Arm"], var_name="Metric", value_name="Value")
    pairs = long.pivot(index=PAIR + ["Metric"], columns="Arm", values="Value").reset_index()
    pairs["Delta"] = pairs.Coverage - pairs.Replication
    assert pairs.notna().all().all()
    pairs.to_csv(out / "pairs.csv", index=False)
    summary = []
    for (response, metric), group in pairs.groupby(["Response", "Metric"]):
        assert len(group) == 80 and group.groupby("Part").size().eq(4).all()
        delta = group.Delta
        part = group.groupby("Part").Delta.mean()
        summary.append(dict(
            Response=response, Metric=metric, Coverage=group.Coverage.mean(),
            Replication=group.Replication.mean(), Delta=delta.mean(),
            MedianDelta=delta.median(), LowerCount=(delta < 0).sum(),
            EqualCount=(delta == 0).sum(), HigherCount=(delta > 0).sum(),
            LowerParts=(part < 0).sum(), HigherParts=(part > 0).sum(),
        ))
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    sensitivity = []
    for (response, metric), group in pairs.groupby(["Response", "Metric"]):
        delta = group.Delta
        part = group.groupby("Part").Delta.mean()
        leave_pair = (delta.sum() - delta) / (len(delta) - 1)
        leave_part = (part.sum() - part) / (len(part) - 1)
        sensitivity.append(dict(
            Response=response, Metric=metric, MinOmitPair=leave_pair.min(),
            MaxOmitPair=leave_pair.max(), MinOmitPartition=leave_part.min(),
            MaxOmitPartition=leave_part.max(),
        ))
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    directions = []
    for metric, frame in pairs.groupby("Metric"):
        aligned = frame.pivot(index=["Part", "Draw"], columns="Response", values="Delta")
        code = np.sign(aligned)
        for (base, alt), z in code.groupby(["meanLog", "logMean"]):
            directions.append(dict(Metric=metric, meanLog=int(base), logMean=int(alt), Count=len(z)))
    pd.DataFrame(directions).to_csv(out / "directions.csv", index=False)
    joint = []
    deltas = pairs.pivot(index=PAIR, columns="Metric", values="Delta")
    for response, group in deltas.groupby(level="Response"):
        better = group.loc[group.mean_WAPE < 0]
        severe = better.leader_severe_fraction
        larger = better.leader_shortfall > 0
        joint.append(dict(
            Response=response, LowerMeanWAPE=len(better), MoreSevere=(severe > 0).sum(),
            SameSevere=(severe == 0).sum(), FewerSevere=(severe < 0).sum(),
            LargerLeaderShortfall=larger.sum(), MoreSevereAndLarger=((severe > 0) & larger).sum(),
        ))
    pd.DataFrame(joint).to_csv(out / "joint.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.data, args.out)
