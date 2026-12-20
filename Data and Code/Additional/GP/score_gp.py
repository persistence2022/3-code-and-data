from pathlib import Path
import argparse
import numpy as np
import pandas as pd

KEY = ["ConditionID", "Target", "LocationID"]
PAIR = ["Part", "Budget", "Draw", "Target"]
CELLS = {"My": 42, "Mz": 21}


def reference(data, tests):
    source = data / "Derived/Spectra/AnalysisRows.csv"
    raw = pd.read_csv(source, usecols=KEY + ["Seed", "Damage", "LogDamage"])
    raw = raw.loc[raw.ConditionID.isin(tests.ConditionID)]
    assert not raw.duplicated(KEY + ["Seed"]).any()
    assert np.allclose(np.log10(raw.Damage), raw.LogDamage, rtol=0, atol=1e-11)
    table = raw.pivot(index=KEY, columns="Seed", values="Damage").sort_index()
    assert table.shape == (47 * sum(CELLS.values()), 6)
    assert table.notna().all().all() and (table > 0).all().all()
    means = table.mean(axis=1)
    leader = means.groupby(level=["ConditionID", "Target"]).transform("max")
    top = means.eq(leader)
    assert top.sum() == 47 * len(CELLS)
    records = table.reset_index()[KEY].copy()
    records["Row"] = np.arange(len(records))
    records["Leader"] = top.to_numpy()
    return records, table.to_numpy()


def score(frame, damage):
    nloc = CELLS[frame.Target.iat[0]]
    assert len(frame) == nloc * 47 and frame.Row.nunique() == len(frame)
    assert frame.Leader.sum() == 47
    obs = damage[frame.Row.to_numpy()]
    z = frame.PredLogDamage.to_numpy()
    pred = np.power(10., z)
    assert np.isfinite(pred).all() and (pred > 0).all()
    expected = obs.mean(axis=1)
    error = pred - expected
    denom = expected.sum()
    severe = pred < .5 * expected
    results = {
        "run_logRMSE": np.sqrt(np.mean((z[:, None] - np.log10(obs)) ** 2)),
        "run_WAPE": np.abs(pred[:, None] - obs).sum() / obs.sum(),
        "mean_WAPE": np.abs(error).sum() / denom,
        "shortfall": np.maximum(-error, 0).sum() / denom,
        "excess": np.maximum(error, 0).sum() / denom,
        "severe_fraction": severe.mean(),
        "leader_severe_fraction": severe[frame.Leader.to_numpy()].mean(),
    }
    assert np.isclose(results["mean_WAPE"], results["shortfall"] + results["excess"])
    assert results["run_WAPE"] + 1.e-12 >= results["mean_WAPE"]
    return results


def compare(data, out):
    tests = pd.read_csv(out / "test_folds.csv")
    schedule = pd.read_csv(out / "training_cases.csv")
    jobs = schedule.drop(columns="CaseID").drop_duplicates().set_index("Job")
    assert jobs.index.is_unique
    assert len(jobs) == 1600 and jobs.index.tolist() == list(range(1, 1601))
    assert not schedule.duplicated(["Job", "CaseID"]).any()
    assert schedule.groupby("Job").size().eq(jobs.Budget).all()
    assert not jobs.duplicated(["Part", "Fold", "Budget", "Draw", "Arm"]).any()
    assert jobs.groupby(["Part", "Fold", "Budget", "Draw"]).FitSeed.nunique().eq(1).all()
    assert tests.groupby("Part").ConditionID.nunique().eq(47).all()
    assert tests.groupby(["Part", "GroupID"]).Fold.nunique().eq(1).all()
    ref, damage = reference(data, tests)
    scores = []
    for part in range(1, 21):
        block = jobs[jobs.Part.eq(part)]
        assert len(block) == 80
        path = out / f"predictions_{block.index.min():04d}.csv"
        pred = pd.read_csv(path)
        df = pred.merge(block, left_on="Job", right_index=True, validate="m:1")
        df = df.merge(tests, on=["Part", "Fold", "ConditionID"], validate="m:1")
        df = df.merge(ref, on=KEY, validate="m:1")
        assert len(df) == len(pred) == 47 * 63 * 16 and df.Job.nunique() == 80
        for key, frame in df.groupby(PAIR + ["Arm"]):
            assert frame.Fold.nunique() == 5 and frame.Job.nunique() == 5
            scores.append(dict(zip(PAIR + ["Arm"], key), **score(frame, damage)))
    long = pd.DataFrame(scores).melt(id_vars=PAIR + ["Arm"], var_name="Metric", value_name="Score")
    pairs = long.pivot(index=PAIR + ["Metric"], columns="Arm", values="Score").reset_index()
    pairs["Delta"] = pairs.Coverage - pairs.Replication
    assert len(pairs) == 160 * 2 * 7 and pairs.notna().all().all()
    pairs.to_csv(out / "gp_pairs.csv", index=False)
    rows = []
    for key, group in pairs.groupby(["Budget", "Target", "Metric"]):
        assert len(group) == 80 and group.groupby("Part").size().eq(4).all()
        delta = group.Delta
        rows.append(dict(
            zip(["Budget", "Target", "Metric"], key),
            Coverage=group.Coverage.mean(), Replication=group.Replication.mean(),
            Delta=delta.mean(), MedianDelta=delta.median(),
            DeltaQ025=delta.quantile(.025), DeltaQ975=delta.quantile(.975),
            LowerCount=(delta < 0).sum(), EqualCount=(delta == 0).sum(),
            LowerParts=(group.groupby("Part").Delta.mean() < 0).sum(),
        ))
    pd.DataFrame(rows).to_csv(out / "gp_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.data, args.out)
