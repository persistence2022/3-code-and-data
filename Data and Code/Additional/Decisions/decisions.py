"""Regime contributions, leading-channel errors and member weighting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CHANNEL = ["ConditionID", "Target", "LocationID"]
PAIR = ["Budget", "Target", "Part", "Draw"]
ARM = PAIR + ["Arm"]
THRESHOLDS = [1 / 3, .40, .45, .50, .55, .60, 2 / 3, .75]


def write(df, out, name):
    df.to_csv(out / name, index=False, lineterminator="\n")


def by_arm(values):
    return values.unstack("Arm")[["Coverage", "Replication"]]


def contrast(values):
    v = by_arm(values)
    return v.Coverage - v.Replication


def schedule(path):
    jobs = pd.read_csv(path).drop(columns="CaseID").drop_duplicates()
    assert jobs.Job.is_unique
    return jobs.rename(columns={"Rep": "Draw"})


def reference(data):
    cols = CHANNEL + ["DLC", "WindSpeed", "Damage", "Seed"]
    rows = pd.read_csv(data / "Derived/Spectra/AnalysisRows.csv", usecols=cols)
    rows = rows.loc[rows.DLC != "DLC64"]
    conditions = rows[["ConditionID", "DLC", "WindSpeed"]].drop_duplicates()
    prod = conditions.DLC.eq("DLC12")
    fault = conditions.DLC.isin(["DLC24A", "DLC24B", "DLC24C"])
    high = conditions.WindSpeed.eq(20)
    groups = {
        "all": conditions.ConditionID,
        "production": conditions.ConditionID[prod],
        "fault": conditions.ConditionID[fault],
        "fault20": conditions.ConditionID[fault & high],
        "fault_other": conditions.ConditionID[fault & ~high],
    }
    assert conditions.ConditionID.is_unique
    assert [len(c) for c in groups.values()] == [47, 27, 20, 4, 16]
    obs = rows.pivot(index=CHANNEL, columns="Seed", values="Damage")
    assert obs.shape == (47 * 63, 6) and (obs > 0).all().all()
    return groups, obs


def original_scores(data):
    folder = data / "Results/Validation"
    scores = pd.read_csv(folder / "group_scores.csv")
    jobs = schedule(folder / "group_schedule.csv")
    table = scores.merge(jobs, on="Job", validate="m:1")
    assert len(table) == len(scores) and table.groupby(ARM).size().eq(47).all()
    return table


def repeated_scores(data, obs):
    folder = data / "Additional/GP/Output"
    jobs = schedule(folder / "training_cases.csv")
    folds = pd.read_csv(folder / "test_folds.csv")
    mean = obs.mean(axis=1)
    ref = mean.rename("Damage").reset_index()
    ref["Leader"] = ref.Damage.eq(ref.groupby(["ConditionID", "Target"]).Damage.transform("max"))
    ref["Row"] = np.arange(len(ref))
    assert ref.Leader.sum() == 47 * 2
    scores, leaders = [], []
    for path in sorted(folder.glob("predictions_*.csv")):
        pred = pd.read_csv(path)
        frame = pred.merge(jobs, on="Job", validate="m:1")
        frame = frame.merge(folds, on=["Part", "Fold", "ConditionID"], validate="m:1")
        frame = frame.merge(ref, on=CHANNEL, validate="m:1")
        assert len(pred) == len(frame) == 47 * 63 * 16
        assert not frame.duplicated(ARM + ["Row"]).any()
        estimate = 10.0 ** frame.PredLogDamage.to_numpy()
        diff = estimate[:, None] - obs.to_numpy()[frame.Row.to_numpy()]
        frame["Run"] = np.abs(diff).mean(axis=1)
        frame["Over"] = diff.clip(min=0).mean(axis=1)
        frame["Under"] = (-diff).clip(min=0).mean(axis=1)
        frame["Mean"] = np.abs(estimate - frame.Damage)
        cols = ["Damage", "Run", "Over", "Under", "Mean"]
        scores.append(frame.groupby(ARM + ["ConditionID"], as_index=False)[cols].sum())
        lead = frame.loc[frame.Leader, ARM + ["ConditionID", "Damage"]].copy()
        lead["Estimate"] = estimate[frame.Leader.to_numpy()]
        leaders.append(lead)
    scores = pd.concat(scores, ignore_index=True)
    leaders = pd.concat(leaders, ignore_index=True)
    for df in [scores, leaders]:
        assert len(df) == 320 * 2 * 47
        assert not df.duplicated(ARM + ["ConditionID"]).any()
        assert df.groupby(ARM).size().eq(47).all()
    return scores, leaders


def regime_scores(data, out, groups, scores):
    base = original_scores(data)
    base_den = base.groupby(ARM).Damage.sum()
    totals = scores.groupby(ARM).Damage.sum()
    summary, partitions = [], []
    for label, ids in groups.items():
        # Each regime contributes to the same 47-condition WAPE denominator.
        sae = base.loc[base.ConditionID.isin(ids)].groupby(ARM).SAE.sum()
        fixed = contrast(sae / base_den).groupby(level=PAIR[:3]).mean().unstack("Part")
        sub = scores.loc[scores.ConditionID.isin(ids)].groupby(ARM)
        sums = sub[["Damage", "Run", "Over", "Under", "Mean"]].sum()
        deltas = pd.DataFrame({k: contrast(sums[k] / totals) for k in ["Run", "Over", "Under"]})
        deltas["Weight"] = by_arm(sums.Damage / totals).Coverage
        # WAPE for arithmetic means uses the damage denominator of the regime.
        deltas["Mean"] = contrast(sums.Mean / sums.Damage)
        np.testing.assert_allclose(deltas.Run, deltas.Over + deltas.Under, atol=1e-12, rtol=0)
        if label == "all":
            full = deltas
        for (budget, target), z in deltas.groupby(level=PAIR[:2]):
            by_part = z.groupby(level="Part").Run.mean()
            assert len(z) == 80 and len(by_part) == 20
            g1, g2 = fixed.loc[(budget, target), [1, 2]]
            summary.append([
                budget, target, label, g1, g2, z.Run.mean(), z.Run.median(),
                (z.Run > 0).sum(), (by_part > 0).sum(), z.Over.mean(), z.Under.mean(),
                z.Weight.mean(), z.Mean.mean(), z.Mean.median(), (z.Mean < 0).sum()
            ])
            partitions.extend([budget, target, label, i, v] for i, v in by_part.items())
    columns = [
        "Budget", "Load", "Group", "G1", "G2", "Run_delta_contribution",
        "Median_pair", "Positive_pairs", "Positive_parts", "Over", "Under", "Weight",
        "Within_group_mean_WAPE_delta", "Within_group_median_delta", "Within_group_pairs_better"
    ]
    write(pd.DataFrame(summary, columns=columns), out, "groups.csv")
    columns = ["Budget", "Load", "Group", "Partition", "Run_delta_contribution"]
    write(pd.DataFrame(partitions, columns=columns), out, "partition_means.csv")
    return full[["Run", "Mean"]]


def leader_scores(out, leaders, full):
    leaders["Loss"] = (leaders.Damage - leaders.Estimate).clip(lower=0)
    totals = leaders.groupby(ARM)[["Damage", "Loss"]].sum()
    pairs = full.rename(columns={"Run": "Delta_run_WAPE", "Mean": "Delta_mean_WAPE"})
    pairs = pairs.join(by_arm(totals.Loss).add_prefix("Shortfall_"))
    loss_delta = contrast(totals.Loss)
    rows = []
    for t in THRESHOLDS:
        leaders["Hit"] = leaders.Estimate < t * leaders.Damage
        leaders["Mass"] = leaders.Damage * leaders.Hit
        num = leaders.groupby(ARM)[["Hit", "Mass"]].sum()
        suffix = {1 / 3: "1of3", 2 / 3: "2of3"}.get(t, f"{int(round(100 * t))}pct")
        pairs = pairs.join(by_arm(num.Hit).add_prefix("Count_").add_suffix("_" + suffix))
        metrics = {"count": num.Hit / 47, "weighted_by_dam": num.Mass / totals.Damage}
        if t == .50:
            metrics["all_shortfall"] = totals.Loss / totals.Damage
        for outcome, value in metrics.items():
            table = by_arm(value)
            table["Delta"] = table.Coverage - table.Replication
            table["LowerWAPE"] = full.Mean < 0
            table["LargerLoss"] = loss_delta > 0
            for (budget, target), z in table.groupby(level=PAIR[:2]):
                selected = z[z.LowerWAPE]
                delta = selected.Delta
                rows.append([
                    budget, target, outcome, t if outcome != "all_shortfall" else np.nan,
                    len(selected), (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum(),
                    ((delta > 0) & selected.LargerLoss).sum(), z.Coverage.mean(),
                    z.Replication.mean(), z.Delta.median(), delta.mean(), z.Delta.mean()
                ])
    columns = [
        "Budget", "Target", "Outcome", "Threshold", "WAPE_improved", "More", "Equal", "Fewer",
        "More_and_larger_leader_shortfall", "Avg_coverage", "Avg_replication",
        "Median_diff", "Conditional_mean_diff", "Mean_diff"
    ]
    write(pd.DataFrame(rows, columns=columns), out, "sensitivity.csv")
    write(pairs.reset_index(), out, "pair_scores.csv")


def family_scores(data, out):
    table = pd.read_csv(data / "Results/Validation/moment_predictions_Source17.csv")
    table = table.loc[table.Target == "Mz"].copy()
    table["Family"] = table.LocationID.str.split("|", regex=False).str[1]
    table["Damage"] = 10.0 ** table.LogDamage
    for name in ["R3", "R35"]:
        table[name] = (10.0 ** table[name] - table.Damage).abs()
    totals = table.groupby(["SourceGroup", "Family"])[["Damage", "R3", "R35"]].sum().unstack()
    assert totals.Damage.columns.tolist() == ["Brace", "Horizontal", "Tower"]
    assert len(totals) == 17
    denominator = totals.Damage.to_numpy()
    a, b = totals.R3.to_numpy(), totals.R35.to_numpy()
    once = np.ones(17)
    draws = np.random.default_rng(429736).multinomial(17, [1 / 17] * 17, size=100000)

    def wape(errors, counts, weights):
        numer, denom = counts @ errors, counts @ denominator
        if weights is None:
            return numer.sum(axis=-1) / denom.sum(axis=-1)
        return (numer / denom) @ weights

    rows = []
    for label, weights in [("equal", [1 / 3] * 3), ("half_brace", [.5, .25, .25]), ("pooled", None)]:
        u, v = wape(a, once, weights), wape(b, once, weights)
        interval = np.quantile(wape(b - a, draws, weights), [.025, .975])
        rows.append([label, u, v, v - u, *interval])
    columns = ["Weights", "R3", "R35", "Delta", "P025", "P975"]
    write(pd.DataFrame(rows, columns=columns), out, "family_weights.csv")
    torsion = pd.read_csv(data / "Additional/Mechanics/paired_torsion.csv")
    cols = ["CB_c", "TC_c", "CB_DB_c", "TC_DB_c"]
    assert len(torsion) == 2352 and torsion[cols].notna().all().all()
    torsion[cols].corr().to_csv(out / "correlations.csv", lineterminator="\n")


def main():
    here = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here.parents[2])
    parser.add_argument("--out", type=Path, default=here.parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, obs = reference(args.data)
    scores, leaders = repeated_scores(args.data, obs)
    full = regime_scores(args.data, args.out, groups, scores)
    leader_scores(args.out, leaders, full)
    family_scores(args.data, args.out)


if __name__ == "__main__":
    main()
