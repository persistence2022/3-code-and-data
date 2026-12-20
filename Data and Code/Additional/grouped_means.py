"""Repeat the grouped allocation comparison with local predictors.

Usage: python grouped_means.py --out NEW_DIRECTORY [--data "Data and Code"]
Python 3.12, NumPy and pandas. Only the output folder is written.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


QUOTAS = {"DLC12": 16, "DLC24A": 4, "DLC24B": 4, "DLC24C": 6, "DLC64": 6}
ARMS = ("Coverage", "Replication")
METHODS = ("G", "M", "A")
METRICS = ("run_logRMSE", "run_WAPE", "mean_WAPE", "shortfall", "excess")
SEED = 20261220
DRAWS = 200


def inputs(data):
    obs = pd.read_csv(data / "Derived/Spectra/AnalysisRows.csv")
    sg = pd.read_csv(data / "Results/SourceGroups/SourceGroups.csv")
    env = obs[["ConditionID", "DLC", "WindSpeed", "InflowAngle", "Duration"]].drop_duplicates()
    env = env.merge(sg[["ConditionID", "SourceGroup"]], validate="1:1").sort_values("ConditionID")
    env = env.reset_index(drop=True)
    ix = pd.MultiIndex.from_product([env.ConditionID, range(1, 7)], names=["ConditionID", "Seed"])
    cases = obs[["ConditionID", "Seed", "CaseID"]].drop_duplicates().set_index(["ConditionID", "Seed"])
    pos = {name: i for i, name in enumerate(cases.reindex(ix).CaseID)}
    x = obs.pivot(index=["ConditionID", "Seed"], columns=["Target", "LocationID"], values="Damage")
    x = x.reindex(ix)
    comp = x.columns.get_level_values("Target").to_numpy()
    assert len(obs) == 21168 and len(env) == 56 and len(pos) == 336
    assert (comp == "My").sum() == 42 and (comp == "Mz").sum() == 21
    y = x.to_numpy().reshape(56, 6, 63)
    assert np.isfinite(y).all() and (y > 0).all()
    hist = pd.read_csv(data / "Derived/HistoryIndex.csv")
    suffix = hist[hist.CaseID.isin(pos)].merge(env[["ConditionID", "SourceGroup"]], validate="m:1")
    assert len(suffix) == 336 and suffix.SourceSuffix.nunique() == 102
    assert suffix.groupby("SourceSuffix").SourceGroup.nunique().max() == 1
    val = data / "Results/Validation"
    folds = pd.read_csv(val / "group_folds.csv")
    folds["i"] = pd.Index(env.ConditionID).get_indexer(folds.ConditionID)
    assert (folds.i >= 0).all()
    assert (folds.GroupID.to_numpy() == env.SourceGroup.to_numpy()[folds.i]).all()
    assert folds.groupby(["Part", "GroupID"]).Fold.nunique().max() == 1
    tests = {(p, f): z.i.to_numpy() for (p, f), z in folds.groupby(["Part", "Fold"])}
    for p in (1, 2):
        alltest = np.concatenate([tests[p, f] for f in range(1, 6)])
        assert np.array_equal(np.sort(alltest), np.flatnonzero(env.DLC != "DLC64"))
    schedule = pd.read_csv(val / "group_schedule.csv")
    original = {}
    for key, frame in schedule.groupby(["Part", "Budget", "Rep", "Fold", "Arm"]):
        ii = np.array([pos[c] for c in frame.CaseID])
        assert len(np.unique(ii)) == len(ii) == key[1]
        original[key] = (ii // 6, ii % 6)
    assert len(original) == 600
    return env, y, comp, tests, original


def geometry(env, test):
    dlc = env.DLC.to_numpy()
    speed = env.WindSpeed.to_numpy()
    p = env[["WindSpeed", "InflowAngle"]].to_numpy(float)
    available = ~np.isin(np.arange(len(env)), test)
    dist = np.full((len(test), len(env)), np.inf)
    pools = {}
    for name in QUOTAS:
        pool = np.flatnonzero(available & (dlc == name))
        pools[name] = pool
        loc = np.flatnonzero(dlc[test] == name)
        scale = np.ptp(p[pool], axis=0)
        scale[scale == 0] = 1
        dx = (p[test[loc], None] - p[None, pool]) / scale
        dist[np.ix_(loc, pool)] = np.sum(dx ** 2, axis=-1)
        assert not np.intersect1d(speed[pool], speed[test[loc]]).size
    assert np.min(dist) > 0
    return dist, pools


def local_weights(d2):
    limit = np.partition(d2, 2, axis=1)[:, 2:3]
    equal = np.isclose(d2, limit, rtol=1e-12, atol=0)
    near = (d2 < limit) & ~equal
    seats = np.minimum(3, np.isfinite(d2).sum(axis=1, keepdims=True))
    frac = (seats - near.sum(axis=1, keepdims=True)) / equal.sum(axis=1, keepdims=True)
    w = (near + equal * frac) / d2
    return w / w.sum(axis=1, keepdims=True)


def redraw(rng, pools, speed, budget):
    order = rng.permutation(6)
    choices = {}
    for name, n in QUOTAS.items():
        pool = pools[name]
        if name == "DLC64":
            low = rng.permutation(pool[speed[pool] == 2])[:2]
            other = rng.permutation(pool[speed[pool] != 2])[:n-2]
            choices[name] = np.r_[low, other]
        else:
            choices[name] = rng.permutation(pool)[:n]
    arms = []
    for div in (1, 2):
        c = np.concatenate([choices[name][:n // div] for name, n in QUOTAS.items()])
        r = budget // len(c)
        arms.append((np.repeat(c, r), np.tile(order[:r], len(c))))
    return arms


def predict(y, d2, cases, budget, div):
    c, r = cases
    n = 36 // div
    nr = budget // n
    ind = np.lexsort((r, c))
    ci = c[ind].reshape(n, nr)
    assert (ci == ci[:, :1]).all() and len(np.unique(ci)) == n
    train = y[c[ind], r[ind]].reshape(n, nr, 63)
    w = local_weights(d2[:, ci[:, 0]])
    mean_d = train.mean(axis=1)
    g = 10 ** (w @ np.log10(train).mean(axis=1))
    m = 10 ** (w @ np.log10(mean_d))
    a = w @ mean_d
    assert (g <= (1 + 1e-12)*m).all() and (m <= (1 + 1e-12)*a).all()
    return np.stack([g, m, a])


def score(pred, truth):
    ref = truth.mean(axis=1)
    residual = (pred[:, :, None, :] - truth[None, :, :, :])
    log_error = np.log10(pred[:, :, None, :]) - np.log10(truth[None, :, :, :])
    rmse = np.sqrt(np.mean(log_error ** 2, axis=(1, 2, 3)))
    wape = np.abs(residual).sum(axis=(1, 2, 3)) / truth.sum()
    delta = pred - ref
    short = np.maximum(-delta, 0).sum(axis=(1, 2)) / ref.sum()
    excess = np.maximum(delta, 0).sum(axis=(1, 2)) / ref.sum()
    return np.stack([rmse, wape, short + excess, short, excess], axis=1)


def run(data, out):
    env, y, comp, tests, original = inputs(data)
    grid = {key: geometry(env, test) for key, test in tests.items()}
    speed = env.WindSpeed.to_numpy()
    names = env.DLC.to_numpy()
    groups = env.SourceGroup.to_numpy()
    duration = env.Duration.to_numpy()
    score_index = np.flatnonzero(names != "DLC64")
    rng = np.random.default_rng(SEED)
    records = []
    for cohort in ("Archived", "Redrawn"):
        for p in (1, 2):
            for budget in (72, 108):
                count = (20 if budget == 72 else 10) if cohort == "Archived" else DRAWS
                for draw in range(1, count+1):
                    prediction = np.full((2, 3, 56, 63), np.nan)
                    for fold in range(1, 6):
                        test = tests[p, fold]
                        d2, pools = grid[p, fold]
                        if cohort == "Archived":
                            arms = [original[p, budget, draw, fold, arm] for arm in ARMS]
                        else:
                            arms = redraw(rng, pools, speed, budget)
                        broad, deep = [a[0] for a in arms]
                        assert set(deep) < set(broad)
                        assert duration[deep].sum() == duration[broad].sum()
                        assert set(deep[speed[deep] == 2]) == set(broad[speed[broad] == 2])
                        assert len(set(deep[speed[deep] == 2])) == 2
                        assert not set(groups[broad]).intersection(groups[test])
                        for ai, cases in enumerate(arms):
                            train = cases[0]
                            for name, q in QUOTAS.items():
                                assert np.sum(names[train] == name) == q * budget // 36
                            prediction[ai][:, test] = predict(y, d2, cases, budget, ai+1)
                    for component in ("My", "Mz"):
                        truth = y[score_index][:, :, comp == component]
                        scores = []
                        for block in prediction:
                            pred = block[:, score_index][:, :, comp == component]
                            assert np.isfinite(pred).all()
                            scores.append(score(pred, truth))
                        for j, model in enumerate(METHODS):
                            for k, metric in enumerate(METRICS):
                                cov, rep = scores[0][j,k], scores[1][j,k]
                                records.append((cohort,p,budget,component,model,metric,draw,cov,rep,cov-rep))
    keys = ["Schedule","Partition","Budget","Component","Model","Metric"]
    raw = pd.DataFrame(records, columns=keys+["Draw","Coverage","Replication","Delta"])
    summary = raw.groupby(keys, sort=False).agg(
        Pairs=("Draw","size"), Coverage=("Coverage","mean"), Replication=("Replication","mean"),
        Delta=("Delta","mean"), LowerCount=("Delta",lambda x: (x<0).sum()),
        DeltaQ025=("Delta",lambda x: x.quantile(.025)), DeltaQ975=("Delta",lambda x: x.quantile(.975))
    ).reset_index()
    assert len(summary) == 240
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "grouped_means.csv", index=False, float_format="%.12g")
    print(summary[summary.Metric == "mean_WAPE"].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)

