from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]).resolve()
assert OUT != ROOT and ROOT not in OUT.parents
OUT.mkdir(exist_ok=True, parents=True)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(rows, name, keys):
    t = pd.DataFrame(rows, columns=keys.split())
    assert not t.isna().any().any()
    t.to_csv(OUT / (name + ".csv"), index=False, float_format="%.15g")


def common_share(values):
    power = np.mean(values ** 2)
    common = values.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(np.mean(common ** 2) + np.mean((values - common) ** 2),
                               power, atol=1e-14, rtol=0)
    return np.mean(common ** 2) / power


pred = read(ROOT / "Results/Shape/Predictions.csv")
pred = pred[(pred.OracleDiagnostic == 0) & (pred.Method == "LowRankGP")]
base = read(ROOT / "Derived/Spectra/AnalysisRows.csv")
keys = ["ConditionID", "CaseID", "Target", "LocationID"]
src = read(ROOT / "Results/SourceGroups/SourceGroups.csv").set_index("ConditionID")
archive = base.set_index(keys).Damage
assert archive.index.is_unique
ref = read(OUT / "conditional_ranking.csv").set_index(["component", "partition", "model"])
comp = read(OUT / "condition_components.csv").set_index(["component", "partition", "condition"])
rows, summary, sensitivity = [], [], []
for (component, part), frame in pred.groupby(["Target", "PartitionLabel"]):
    k, n = {"My": (5, 42), "Mz": (3, 21)}[component]
    assert len(frame) == 336 * n and frame.ConditionID.nunique() == 56
    y = archive.loc[pd.MultiIndex.from_frame(frame[keys])].to_numpy()
    np.testing.assert_allclose(np.log10(y), frame.LogDamage, rtol=0, atol=1e-12)
    errors, groups, factors, matched, correct, offsets, residuals = [], [], [], [], [], [], []
    for condition, x in frame.groupby("ConditionID"):
        def panel(value):
            return x.pivot(index="CaseID", columns="LocationID", values=value).sort_index(axis=1)
        measured = panel("LogDamage")
        estimate = panel("PredLogDamage").to_numpy()
        assert measured.shape == (6, n) and x.OuterFold.nunique() == 1
        assert np.max(np.ptp(estimate, axis=0)) < 1e-10
        calc = measured.to_numpy()
        a, b = calc.mean(axis=0), estimate.mean(axis=0)
        true_order = np.argsort(-a, kind="stable")
        predicted = np.argsort(-b, kind="stable")
        actual = np.argsort(-calc, axis=1, kind="stable")
        first = true_order[0]
        lead = measured.columns[first]
        rank_ok = int(first == predicted[0])
        count = int(np.sum((np.sort(actual[:, :k], axis=1) == np.sort(predicted[:k])).all(axis=1)))
        e = b - a
        shift = e.mean()
        diff = e[first]
        profile = diff - shift
        ratio = 10.0 ** diff
        factor = 10.0 ** abs(diff)
        group = int(src.loc[condition, "SourceGroup"])
        np.testing.assert_allclose(shift, comp.loc[(component, part, condition), "mean_shift"], rtol=0, atol=2e-12)
        np.testing.assert_allclose(10.0 ** b[first] / 10.0 ** a[first], ratio, rtol=1e-13)
        rows.append([component, part, condition, group, x.OuterFold.iloc[0], k, lead,
                     measured.columns[predicted[0]], int(np.sum(actual[:, 0] == first)), rank_ok,
                     count, 10.0 ** a[first], 10.0 ** b[first], ratio, factor, int(factor > 2),
                     diff, shift, profile])
        groups.append(group)
        errors.append(e)
        factors.append(factor)
        matched.append(count)
        correct.append(rank_ok)
        offsets.append(shift)
        residuals.append(profile)
    values = np.array(errors)
    groups = np.array(groups)
    factors = np.array(factors)
    matched = np.array(matched)
    share = common_share(values)
    old = ref.loc[(component, part, "LowRankGP")]
    assert old.exact == matched.sum()
    np.testing.assert_allclose(share, old.six_mean_common_share, rtol=0, atol=2e-12)
    assert len(np.unique(groups)) == 17
    omissions = []
    for group in np.unique(groups):
        frac = common_share(values[groups != group])
        omissions.append(frac)
        sensitivity.append([component, part, group, int(np.sum(groups != group)), frac])
    large = factors > 2
    limit = np.log10(2)
    off = np.abs(offsets) > limit
    profile = np.abs(residuals) > limit
    summary.append([component, part, k, len(factors), sum(correct), matched.sum(), (matched == 6).sum(),
                    np.median(factors), factors.max(), large.sum(), (large & (matched == 6)).sum(),
                    (large & off).sum(), (large & profile).sum(), share, min(omissions), max(omissions)])
    print(component, part, "conditions outside the factor-of-two band", int(large.sum()), flush=True)

save(rows, "leading_conditions", "component partition condition source fold k calculated_leader predicted_leader "
     "runs_with_same_leader correct_leader exact_sets calculated_mean predicted_mean ratio factor "
     "outside_band log_ratio common_shift profile_error")
save(summary, "leading_summary", "component partition k conditions correct_leaders exact_sets all_six_exact "
     "median_factor maximum_factor outside_band outside_all_six outside_shift_alone outside_profile_alone "
     "common_fraction omission_min omission_max")
save(sensitivity, "common_omissions", "component partition omitted_source conditions common_fraction")
