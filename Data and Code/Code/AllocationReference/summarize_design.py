from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Results"
SHARED = ROOT / "Code" / "Allocation" / "shared"
MODELS = ["IndependentLocationGP", "LowRankGP", "StateInterpolation"]
ARMS = ["Coverage", "Replication"]
LOADS = {"My": (42, 5), "Mz": (21, 3)}
KEY = ["Target", "Partition", "Budget", "Repetition", "Arm", "Method"]
NUM = ["MSE", "Absolute", "Damage", "AbsoluteRate", "DamageRate", "Recall", "Regret"]


def read(file, **kwargs):
    return pd.read_csv(file, float_precision="round_trip", **kwargs)


def ranking(d, pred, k):
    leaders = np.argsort(-d, axis=1, kind="stable")
    selected = np.argsort(-pred, axis=1, kind="stable")[:, :k]
    recall = (leaders[:, :k, None] == selected[:, None, :]).sum((1, 2)) / k
    regret = 1 - d[np.arange(len(d)), selected[:, 0]] / d.max(axis=1)
    return leaders, selected, recall, regret


def member_rankings(out):
    v = read(ROOT / "Derived/Spectra/AnalysisRows.csv")
    cases, scores = [], []
    for target, (n, k) in LOADS.items():
        u = v.loc[v.Target == target].sort_values(["CaseID", "LocationID"])
        d = u.Damage.to_numpy().reshape(336, n)
        labels = u.LocationID.unique()
        ids = u.CaseID.unique()
        assert np.array_equal(u.LocationID.to_numpy().reshape(336, n), np.tile(labels, (336, 1)))
        leaders = np.argsort(-d, axis=1, kind="stable")
        s = np.take_along_axis(d, leaders, axis=1)
        for i, case in enumerate(ids):
            ordered = labels[leaders[i, :k]]
            gap = (s[i, k-1] - s[i, k]) / s[i, k-1]
            cases.append([target, case, ordered[0], ";".join(sorted(ordered)), k,
                          d[i].max(), gap])
        for part in ("Partition1", "Partition2", "Partition3"):
            g = read(ROOT / "Derived/ShapeInputs" / part / "OutputAblationSplitManifest.csv")
            t = g[(g.Target == target) & (g.InnerFold == 0)]
            assert t.loc[t.Role == "Test", "CaseID"].nunique() == 336
            for fold, f in t.groupby("OuterFold"):
                train = f[f.Role == "Train"]
                test = f[f.Role == "Test"]
                assert not set(train.ConditionID) & set(test.ConditionID)
                tr, te = np.isin(ids, train.CaseID), np.isin(ids, test.CaseID)
                assert (tr ^ te).all() and tr.sum() == len(train)
                fixed = np.broadcast_to(d[tr].mean(axis=0), d[te].shape)
                _, selected, recall, regret = ranking(d[te], fixed, k)
                for i, case in enumerate(ids[te]):
                    scores.append([part, target, fold, case, labels[selected[i, 0]], recall[i], regret[i]])
    a = pd.DataFrame(cases, columns=["Target", "CaseID", "TrueTop1Location", "TrueTopKSet",
                                     "TopK", "MaximumDamage", "TopKBoundaryRelativeGap"])
    b = pd.DataFrame(scores, columns=["PartitionLabel", "Target", "OuterFold", "CaseID",
                                      "SelectedTop1Location", "TopKRecall", "Top1Regret"])
    a.to_csv(out / "ChannelRanks.csv", index=False)
    b.to_csv(out / "TrainingRanks.csv", index=False)
    return a, b


def calculate_conditions(task):
    file, truth = task
    pid = re.fullmatch(r"P(\d+)_F(\d+)_B(\d+)_R(\d+)_(My|Mz)_(Coverage|Replication)", file.parent.name)
    part, fold, budget, rep = map(int, pid.groups()[:4])
    target, arm = pid.groups()[4:]
    n, k = LOADS[target]
    z = read(file, usecols=["CaseID", "LocationID", "ConditionID", "Damage", "LogDamage",
                            "Duration", "PredLogDamage", "Method"])
    z = z.sort_values(["Method", "CaseID", "LocationID"])
    d = z.Damage.to_numpy().reshape(3, -1, n)
    m = z.LogDamage.to_numpy().reshape(d.shape)
    pred = z.PredLogDamage.to_numpy().reshape(d.shape)
    duration = z.Duration.to_numpy().reshape(d.shape)
    amount = np.abs(10.**pred - d)
    count = d.shape[1]
    assert count % 6 == 0 and sorted(z.Method.unique()) == MODELS
    q = z.iloc[:n*count]
    cases = q.CaseID.unique()
    assert len(cases) == count
    assert np.array_equal(z.CaseID.to_numpy(), np.tile(np.repeat(cases, n), 3))
    assert np.array_equal(z.LocationID.to_numpy(), np.tile(q.LocationID.unique(), 3*count))
    assert np.array_equal(d[0], d[1]) and np.array_equal(d[0], d[2])
    ref, cond = truth[target, part, fold]
    assert set(cases) == set(ref.index)
    assert np.max(abs(d[0] / ref.loc[cases].to_numpy() - 1)) < 1e-11
    assert np.max(abs(m - np.log10(d))) < 1e-11
    assert np.all(duration > 0) and np.isfinite(pred).all()
    _, _, recall, regret = ranking(d.reshape(-1, n), pred.reshape(-1, n), k)
    values = np.column_stack([x.mean(axis=2).ravel() for x in
                              [(m-pred)**2, amount, d, amount/duration, d/duration]] + [recall, regret])
    frame = pd.DataFrame(values, columns=NUM)
    frame["Method"] = np.repeat(MODELS, count)
    frame["ConditionID"] = np.tile(cond.loc[cases].to_numpy(), 3)
    group = frame.groupby(["Method", "ConditionID"])
    assert np.all(group.size() == 6)
    result = group.mean().reset_index()
    for col, val in zip(KEY, [target, part, budget, rep, arm]):
        result[col] = val
    return result


def responses(design):
    a = read(ROOT / "Derived/Spectra/AnalysisRows.csv")
    tests = read(ROOT / "Derived/AllocationReference" / design / "OuterAssignments.csv")
    key = {}
    for target in LOADS:
        u = a[a.Target == target]
        v = u.pivot(index="CaseID", columns="LocationID", values="Damage").sort_index(axis=1)
        for (part, fold), block in tests.groupby(["Partition", "OuterFold"]):
            key[target, part, fold] = (v.loc[block.CaseID], block.set_index("CaseID").ConditionID)
    return key


def resampling(z, weight):

    squared, absolute, damage, absolute_rate, damage_rate = np.moveaxis(z[..., :5], -1, 0)
    loss = np.stack([squared @ weight / weight.sum(axis=0),
                     (absolute @ weight) / (damage @ weight),
                     (absolute_rate @ weight) / (damage_rate @ weight)], axis=-1)
    gain = 1 - loss[0] / loss[1]
    return gain.mean(axis=0)


def design_statistics(folder, out, design, workers):
    from_disk = folder is None
    base = RESULTS / "AllocationReference" / design / "Units" if from_disk else folder / design
    paths = sorted(base.glob("P*/Predictions.csv.gz" if from_disk else "P*/Predictions.csv"))
    assert len(paths) == 1200, (base, len(paths))
    truth = responses(design)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        t = pd.concat(pool.map(calculate_conditions, ((p, truth) for p in paths)), ignore_index=True)
    cases = read(SHARED / "Bootstrap_Conditions.csv")
    assert len(t) == 40320 and not t.duplicated(KEY + ["ConditionID"]).any()
    keep = t.set_index(KEY + ["ConditionID"]).sort_index()
    t = t.merge(cases, on="ConditionID", validate="many_to_one")
    t.to_csv(out / (design + "_Conditions.csv"), index=False)
    pieces = []
    for tag in ["All"] + sorted(cases.DLC.unique()):
        block = t if tag == "All" else t[t.DLC == tag]
        f = block.groupby(KEY)[NUM].mean().reset_index()
        f["Scope"] = tag
        f["LogRMSE"] = np.sqrt(f.MSE)
        f["WAPE"] = f.Absolute / f.Damage
        f["RateWAPE"] = f.AbsoluteRate / f.DamageRate
        pieces.append(f)
    metrics = pd.concat(pieces, ignore_index=True)
    metrics.to_csv(out / (design + "_Errors.csv"), index=False)
    arms = [x for x in KEY if x != "Arm"] + ["Scope"]
    wide = metrics.pivot(index=arms, columns="Arm", values=["LogRMSE", "WAPE", "Recall", "Regret"])
    gap = wide.xs("Coverage", level=1, axis=1) - wide.xs("Replication", level=1, axis=1)
    gap.reset_index().to_csv(out / (design + "_PairedDifferences.csv"), index=False)
    gains, shares = [], []
    for p in read(SHARED / "Bootstrap_Groups.csv").itertuples(index=False):
        target, part, budget = p.Target, int(p.Partition), int(p.Budget)
        order = list(cases.ConditionID)
        repeats = 20 if budget == 72 else 10
        w = np.loadtxt(SHARED / f"Bootstrap_Weights_G{p.Group:02d}.csv", delimiter=",")
        assert w.shape == (56, 2500) and np.all(w.sum(0) == 56)
        for d in cases.DLC.unique():
            same = cases.DLC.to_numpy() == d
            assert np.all(w[same].sum(0) == same.sum())
        w = np.column_stack((np.ones(len(cases)), w))
        grid = pd.MultiIndex.from_tuples([(target, part, budget, rep, arm, MODELS[0], case)
                                          for arm in ARMS for rep in range(1, repeats+1) for case in order])
        z = keep.loc[grid, NUM].to_numpy().reshape(2, repeats, 56, len(NUM))
        assert np.allclose(z[0, :, :, 2], z[1, :, :, 2], rtol=1e-13, atol=0)
        boot = resampling(z, w)
        for v, scale in enumerate(["Damage", "DamageRate"], 1):
            delta = boot[:, 0] - boot[:, v]
            row = [design, target, part, budget, scale]
            for seq in [boot[:, 0], boot[:, v], delta]:
                row += [seq[0], *np.quantile(seq[1:], [.025, .975], method="hazen")]
            gains.append(row)
        total = z[0, :, :, 2].sum(axis=1)
        diff = z[0] - z[1]
        for d in sorted(cases.DLC.unique()):
            same = cases.DLC.to_numpy() == d
            contrib = diff[:, same, 0].sum(axis=1).mean() / len(order)
            wpart = (diff[:, same, 1].sum(axis=1) / total).mean()
            shares.append([design, target, part, budget, d,
                           (z[0, :, same, 2].sum(axis=0) / total).mean(), contrib, wpart,
                           contrib / diff[:, :, 0].mean(), wpart / (diff[:, :, 1].sum(axis=1)/total).mean()])
    labels = ["Source", "Target", "Partition", "Budget"]
    g = pd.DataFrame(gains, columns=labels + ["Scale", "LogMSEGain", "LogMSEGainLo", "LogMSEGainHi",
                                              "WAPEGain", "WAPEGainLo", "WAPEGainHi",
                                              "LogMSEMinusWAPE", "Lower", "Upper"])
    s = pd.DataFrame(shares, columns=labels + ["DLC", "DamageShare", "DeltaMSEContributionCovMinusRep",
                                               "DeltaWAPEContributionCovMinusRep",
                                               "MSESignedShareOfMeanReduction", "WAPESignedShareOfMeanReduction"])
    g.to_csv(out / (design + "_Gains.csv"), index=False)
    s.to_csv(out / (design + "_Contributions.csv"), index=False)
    print(f"{design}: {len(paths):,} sets of held-out predictions. "
          f"{len(t):,} condition means, {len(g):,} gain comparisons.", flush=True)


def common_distances():
    source = ROOT / "Derived" / "AllocationReference" / "CommonAnchor"
    ids = ["Partition", "OuterFold", "ConditionID", "WindSpeed", "InflowAngle", "DLC"]
    conditions = read(source / "OuterAssignments.csv")[ids].drop_duplicates()
    draws = read(source / "PurchasedCaseSchedules.csv")
    assert len(conditions) == 112 and not conditions.duplicated(["Partition", "ConditionID"]).any()
    loc = ["WindSpeed", "InflowAngle"]
    design_keys = ["Partition", "OuterFold", "Budget", "Repetition"]
    pool = {}
    for (part, fold), test in conditions.groupby(["Partition", "OuterFold"]):
        train = conditions[(conditions.Partition == part) & (conditions.OuterFold != fold)]
        limits = train.groupby("DLC")[loc]
        scale = (limits.max() - limits.min()).loc[test.DLC]
        pool[part, fold] = (test, scale.where(scale > 0, 1.0))
    rows = []
    for (part, fold, budget, rep), g in draws.groupby(design_keys):
        test, scale = pool[part, fold]
        assert set(test.ConditionID).isdisjoint(g.ConditionID)
        h = g.drop_duplicates(["Arm", "ConditionID"])
        wide = set(h.loc[h.Arm == "Coverage", "ConditionID"])
        narrow = set(h.loc[h.Arm == "Replication", "ConditionID"])
        assert len(wide) == 36 and len(narrow) == 18 and narrow.issubset(wide)
        delta = (test[loc].to_numpy()[:, None, :] - h[loc].to_numpy()[None, :, :]) / scale.to_numpy()[:, None, :]
        distances = np.linalg.norm(delta, axis=2)
        distances[test.DLC.to_numpy()[:, None] != h.DLC.to_numpy()[None, :]] = np.inf
        near = [distances[:, h.Arm.to_numpy() == arm].min(axis=1) for arm in ARMS]
        assert np.isfinite(near).all() and np.all(near[0] <= near[1])
        for case, a, b in zip(test.itertuples(index=False), *near):
            rows.append([part, fold, budget, rep, case.ConditionID, case.WindSpeed,
                         case.InflowAngle, case.DLC, a, b])
    return pd.DataFrame(rows, columns=design_keys + ["ConditionID", "WindSpeed", "InflowAngle",
                                                   "DLC", "NearCoverage", "NearReplication"])


def condition_influence(out):
    x = read(out / "CommonAnchor_Conditions.csv")
    x = x[x.Method == MODELS[0]]
    index = ["Target", "Partition", "Budget", "Repetition", "DLC", "ConditionID"]
    z = x.pivot(index=index, columns="Arm", values="MSE").reset_index()
    geometry = common_distances()
    assert len(geometry) == 3360
    z = z.merge(geometry, on=index[1:], how="left", validate="many_to_one")
    assert len(z) == 6720 and z.notna().all().all()
    z["DistanceChange"] = z.NearCoverage - z.NearReplication
    z["MSEChange"] = z.Coverage - z.Replication
    areas = ["Target", "Partition", "Budget", "Repetition", "DLC"]
    group = z.groupby(areas)
    for arm in ARMS:
        total = group[arm].transform("sum")
        count = group[arm].transform("size")
        z["All" + arm] = np.sqrt(total / count)
        z["Other" + arm] = np.sqrt((total - z[arm]) / (count - 1))
    z["AllDifference"] = z.AllCoverage - z.AllReplication
    z["OtherDifference"] = z.OtherCoverage - z.OtherReplication
    z["ChangeInDifference"] = z.AllDifference - z.OtherDifference
    z["SignedContribution"] = z.MSEChange / count
    idx = ["DLC", "WindSpeed", "InflowAngle", "ConditionID", "Target", "Partition", "Budget"]
    keep = ["NearCoverage", "NearReplication", "DistanceChange", "Coverage", "Replication",
            "MSEChange", "SignedContribution", "AllDifference", "OtherDifference", "ChangeInDifference"]
    g = z.groupby(idx)
    values = g[keep].mean()
    values.insert(0, "AllocationPairs", g.size())
    d = values.reset_index()
    assert len(d) == 448 and np.all(d.AllocationPairs == np.where(d.Budget == 72, 20, 10))
    d.to_csv(out / "ConditionInfluence.csv", index=False)


def summarize(folder, out, workers):
    out = out.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("Use a new output directory outside Data and Code.")
    out.mkdir(parents=True, exist_ok=False)
    member_rankings(out)
    for design in ["CommonAnchor", "Original"]:
        design_statistics(folder, out, design, workers)
    condition_influence(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    summarize(args.predictions, args.output, args.workers)
