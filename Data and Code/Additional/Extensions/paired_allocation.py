import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
MODELS = ("GP", "G", "M", "A")
ARMS = ("Coverage", "Replication")
BUDGETS = (72, 108)
QUOTA = {"DLC12": 16, "DLC24A": 4, "DLC24B": 4, "DLC24C": 6, "DLC64": 6}
GROUP = ["Budget", "Target", "Model"]
SUPPORT = ["ConditionID", "DLC", "WindSpeed", "InflowAngle", "Duration"]
PAIR = ["Part", "Draw"]
CHANNEL = ["Target", "LocationID"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_inputs(root):
    def read(path):
        return pd.read_csv(root/path)

    gp = "Additional/GP/Output/"
    obs = read("Derived/Spectra/AnalysisRows.csv")
    sources = read("Derived/HistoryIndex.csv")[["CaseID", "SourceSuffix"]].dropna()
    sched = read(gp + "training_cases.csv")
    held = read(gp + "test_folds.csv")
    check = read(gp + "gp_pairs.csv")
    pred = pd.concat([read(gp + f"predictions_{start:04d}.csv")
                      for start in range(1, 1601, 80)], ignore_index=True)
    return obs, sources, sched, held, check, pred


def prepare(obs, sources, sched, held):
    meta = obs[["CaseID", "Seed", *SUPPORT]].drop_duplicates().merge(
        sources, how="left", validate="1:1", on="CaseID")
    require(len(meta) == 336 and meta.SourceSuffix.nunique() == 102
            and meta.SourceSuffix.notna().all(), "Invalid source rows")
    env = meta[SUPPORT].drop_duplicates().set_index("ConditionID").sort_index()
    key = pd.MultiIndex.from_product([env.index, range(1, 7)], names=["ConditionID", "Seed"])
    damage = obs.pivot(index=["ConditionID", "Seed"], columns=CHANNEL,
                       values="Damage").reindex(key).sort_index(axis=1)
    require(env.index.is_unique and len(env) == 56 and len(obs) == 21168
            and damage.shape == (336, 63) and (damage.to_numpy() > 0).all(),
            "Invalid damage array")
    values = damage.to_numpy().reshape(56, 6, 63)
    groups = held[["ConditionID", "GroupID"]].drop_duplicates().set_index(
        "ConditionID").sort_index().GroupID
    require(groups.index.equals(env.index[env.DLC != "DLC64"]) and groups.nunique() == 14
            and len(held) == 940 and held.groupby("Part").ConditionID.nunique().eq(47).all()
            and held.groupby(["Part", "GroupID"]).Fold.nunique().eq(1).all()
            and held.groupby("Part").Fold.nunique().eq(5).all(), "Invalid test folds")
    jobs = sched.drop(columns="CaseID").drop_duplicates().set_index("Job")
    require(jobs.index.is_unique and len(jobs) == 1600
            and not jobs.duplicated(["Part", "Fold", "Budget", "Draw", "Arm"]).any()
            and not sched.duplicated(["Job", "CaseID"]).any(), "Invalid training jobs")
    tr = sched.merge(meta, on="CaseID", how="left", validate="m:1")
    te = held.merge(meta, on="ConditionID")
    require(len(te) == 20 * 47 * 6 and tr.SourceSuffix.notna().all(),
            "Missing training or test identities")
    for keys in [["SourceSuffix"], ["DLC", "WindSpeed"]]:
        require(tr.merge(te, on=["Part", "Fold", *keys]).empty, "Test overlap " + str(keys))
    tr["Ix"] = env.index.get_indexer(tr.ConditionID)
    sizes = tr.groupby("Job").size().reindex(jobs.index)
    times = tr.groupby("Job").Duration.sum().reindex(jobs.index)
    require(sizes.eq(jobs.Budget).all() and times.eq(jobs.Budget / 72 * 30480).all(),
            "Simulation counts or durations differ from protocol")
    for dlc, number in QUOTA.items():
        n = tr[tr.DLC == dlc].groupby("Job").size().reindex(jobs.index)
        require(n.eq(jobs.Budget * number / 36).all(), "DLC quota " + dlc)
    return env, groups, values, damage.columns, jobs, tr


def weights(test_x, pool_x, selected_x):
    scale = np.ptp(pool_x, axis=0)
    scale[scale == 0] = 1
    d2 = (((test_x[:, None] - selected_x[None]) / scale) ** 2).sum(axis=2)
    require(np.all(d2 > 0), "Zero distance in grouped test")
    k = min(3, len(selected_x))
    bound = np.sort(d2, axis=1)[:, k - 1:k]
    boundary = np.isclose(d2, bound, rtol=1e-12, atol=0)
    near = (d2 < bound) & ~boundary
    share = (k - near.sum(axis=1, keepdims=True)) / boundary.sum(axis=1, keepdims=True)
    raw = (near + boundary * share) / d2
    return raw / raw.sum(axis=1, keepdims=True)


def interpolate(env, groups, damage, jobs, tr, held):
    out = np.full((3, 2, 2, 80, 47, 63), np.nan)
    x = env[["WindSpeed", "InflowAngle"]].to_numpy(float)
    dlc = env.DLC.to_numpy()
    test = {(p, f): env.index.get_indexer(block.ConditionID)
            for (p, f), block in held.groupby(["Part", "Fold"])}
    trials = {}
    for job, block in tr.groupby("Job"):
        row = jobs.loc[job]
        p, f, b, n = (int(row[c]) for c in ("Part", "Fold", "Budget", "Draw"))
        a = ARMS.index(row.Arm)
        i = 4 * (p - 1) + n - 1
        ti = test[p, f]
        pool = np.ones(len(env), dtype=bool)
        pool[ti] = False
        selected = block.Ix.unique()
        seeds = np.sort(block.Seed.unique())
        count = (36, 18)[a]
        require(len(selected) == count and len(seeds) * count == b
                and len(block) == b and pool[selected].all(), "Invalid selected cases")
        trials.setdefault((p, f, b, n), {})[a] = set(selected), set(seeds)
        train = damage[selected[:, None], seeds[None] - 1, :]
        mean = train.mean(axis=1)
        response = np.column_stack([np.log10(train).mean(axis=1), np.log10(mean), mean])
        for kind in np.unique(dlc[ti]):
            who = ti[dlc[ti] == kind]
            at = groups.index.get_indexer(env.index[who])
            active = dlc[selected] == kind
            w = weights(x[who], x[pool & (dlc == kind)], x[selected[active]])
            result = (w @ response[active]).reshape(len(who), 3, 63).transpose(1, 0, 2)
            result[:2] = 10 ** result[:2]
            out[:, BUDGETS.index(b), a, i][:, at] = result
    low = set(np.flatnonzero(x[:, 0] == 2))
    for trial in trials.values():
        (cov, cs), (rep, rs) = trial[0], trial[1]
        require(rep < cov and cs < rs and (cov & low) == (rep & low)
                and len(rep & low) == 2, "Invalid nesting or low-speed match")
    require(len(trials) == 800 and np.all(np.isfinite(out)) and (out > 0).all()
            and (out[0] <= out[1] * (1 + 1e-12)).all()
            and (out[1] <= out[2] * (1 + 1e-12)).all(), "Invalid interpolation")
    return out


def gp_predictions(jobs, held, pred, channels, groups):
    frames = pred.merge(jobs, left_on="Job", right_index=True, validate="m:1")
    frames = frames.merge(held, on=["Part", "Fold", "ConditionID"], validate="m:1")
    require(len(frames) == len(pred) == 947520, "Incomplete GP files")
    index = pd.MultiIndex.from_product([BUDGETS, ARMS, range(1, 21), range(1, 5),
                                       groups.index],
                                      names=["Budget", "Arm", *PAIR, "ConditionID"])
    log_pred = frames.pivot(index=list(index.names), columns=CHANNEL,
                            values="PredLogDamage").reindex(index=index, columns=channels)
    out = 10 ** log_pred.to_numpy().reshape(2, 2, 80, 47, 63)
    require(np.isfinite(out).all() and (out > 0).all(), "Missing GP predictions")
    return out


def pair_metrics(pred, y, test):
    ref = y.mean(axis=1)
    leader = ref.argmax(axis=1)
    ix = np.arange(len(test))
    truth = ref[ix, leader]
    estimate = pred[:, :, ix, leader]
    mae = abs(pred - ref).sum(axis=(2, 3)) / ref.sum()
    short = np.maximum(truth - estimate, 0).sum(axis=2) / truth.sum()
    hit = estimate < 0.5 * truth
    counts = hit.sum(axis=2)
    weighted = (hit * truth).sum(axis=2) / truth.sum()
    run = abs(pred[..., None, :] - y).mean(axis=3).sum(axis=3) / ref.sum()
    fault20 = (test.DLC.ne("DLC12") & test.WindSpeed.eq(20)).to_numpy()
    require(fault20.sum() == 4 and len(test) == 47, "Invalid conditions")
    fault = run[:, :, fault20].sum(axis=2)
    draws = pd.DataFrame({"Part": np.repeat(np.arange(1, 21), 4),
                          "Draw": np.tile(np.arange(1, 5), 20)})
    for label, value in [("MeanWAPE", mae), ("SevereN", counts), ("LeaderShortfall", short),
                         ("SevereMass", weighted), ("RunWAPE", run.sum(axis=2)),
                         ("Fault20Contribution", fault)]:
        draws[label + "_C"] = value[0]
        draws[label + "_R"] = value[1]
        draws[label + "_Delta"] = value[0] - value[1]
    win = mae[0] < mae[1]
    rise = counts[0] > counts[1]
    severe = hit.mean(axis=(1, 2))
    d = mae[0] - mae[1]
    extra = fault[0] - fault[1]
    result = dict(MeanWAPE_C=mae[0].mean(), MeanWAPE_R=mae[1].mean(),
                  MeanWAPE_Delta=d.mean(), MedianDelta=np.median(d),
                  ImprovedPairs=win.sum(), Pairs=len(win),
                  SeverePct_C=severe[0] * 100, SeverePct_R=severe[1] * 100,
                  MoreSevereAmongImproved=(win & rise).sum(),
                  MoreSevereAndShortfallAmongImproved=(win & rise & (short[0] > short[1])).sum(),
                  LeaderShortfall_C=short[0].mean(), LeaderShortfall_R=short[1].mean(),
                  SevereMass_C=weighted[0].mean(), SevereMass_R=weighted[1].mean(),
                  RunWAPE_Delta=(run[0].sum(axis=1) - run[1].sum(axis=1)).mean(),
                  Fault20_Delta=extra.mean(), Fault20_PositivePairs=(extra > 0).sum(),
                  Fault20_PositivePartitions=(extra.reshape(20, 4).mean(axis=1) > 0).sum())
    result.update(LowerMeanNoRiseOthers=(win & ~rise & (short[0] <= short[1])).sum(),
                  AllThreeLower=(win & (counts[0] < counts[1]) & (short[0] < short[1])).sum(),
                  ImprovedPartitions=(d.reshape(20, 4).mean(axis=1) < 0).sum())
    mean_delta = (abs(pred[0]-ref)-abs(pred[1]-ref)).sum(axis=-1)/ref.sum()
    short_delta = (np.maximum(truth-estimate[0], 0)-np.maximum(truth-estimate[1], 0))/truth.sum()
    cases = []
    for j in range(len(test)):
        delta = run[0, :, j] - run[1, :, j]
        delta = np.where(np.abs(delta) <= 1e-14, 0., delta)
        cases.append(dict(ConditionID=test.index[j], SourceGroup=test.GroupID.iloc[j],
                          Fault20=fault20[j], ReferenceShare=ref[j].sum()/ref.sum(),
                          MeanRunContribution=delta.mean(), MedianRunContribution=np.median(delta),
                          RunIncreasePairs=(delta > 0).sum(),
                          RunIncreasePartitions=(delta.reshape(20, 4).mean(axis=1) > 0).sum(),
                          MeanContributionForArithmeticMean=mean_delta[:, j].mean(),
                          SevereN_C=hit[0, :, j].sum(), SevereN_R=hit[1, :, j].sum(),
                          ExtraSevereCountAll80=hit[0, :, j].sum()-hit[1, :, j].sum(),
                          NormalizedShortfallChange=short_delta[:, j].mean()))
    return draws, result, cases, hit


def gp_influence(pred, y, hit, groups, test):
    ref = y.mean(axis=1)
    err = abs(pred-ref).sum(axis=3)
    leader = ref.argmax(axis=1)
    ix = np.arange(len(test))
    truth = ref[ix, leader]
    deficit = np.maximum(truth-pred[:, :, ix, leader], 0.)
    for group in sorted(groups.unique()):
        drop = groups.eq(group).to_numpy()
        sub = test[drop]
        counts = hit[:, :, ~drop].sum(axis=2)
        mae = err[:, :, ~drop].sum(axis=2) / ref[~drop].sum()
        win = mae[0] < mae[1]
        short = deficit[:, :, ~drop].sum(axis=2)/truth[~drop].sum()
        no_rise = (counts[0] <= counts[1]) & (short[0] <= short[1])
        lower = (counts[0] < counts[1]) & (short[0] < short[1])
        yield dict(OmittedGroup=group, DLC="/".join(sorted(sub.DLC.unique())),
                   WindSpeed=sub.WindSpeed.iloc[0], OmittedN=drop.sum(),
                   OmittedDamageShare=ref[drop].sum() / ref.sum(),
                   OmittedSevereN_C=hit[0, :, drop].sum(),
                   OmittedSevereN_R=hit[1, :, drop].sum(),
                   FullSevereN_C=hit[0].sum(), FullSevereN_R=hit[1].sum(),
                   RemainingMeanWAPE_Delta=(mae[0] - mae[1]).mean(),
                   RemainingImprovedPairs=win.sum(),
                   RemainingMoreSevereAmongImproved=(win & (counts[0] > counts[1])).sum(),
                   RemainingSeverePct_C=hit[0, :, ~drop].mean() * 100,
                   RemainingSeverePct_R=hit[1, :, ~drop].mean() * 100,
                   RemainingLowerMeanNoRiseOthers=(win & no_rise).sum(),
                   RemainingAllThreeLower=(win & lower).sum())


def family_wape(root, obs):
    pred = pd.read_csv(root/"Results/Validation/moment_predictions_Source17.csv")
    keys = ["CaseID", "LocationID"]
    frame = pred[pred.Target == "Mz"].merge(obs.loc[obs.Target == "Mz", keys+["Damage", "Member"]],
                                            on=keys, validate="1:1")
    require(len(frame) == len(obs[obs.Target == "Mz"]) and
            np.allclose(np.log10(frame.Damage), frame.LogDamage), "Invalid torsion data")
    rows = []
    for model in ("R3", "R5", "R35", "R3H", "R5H", "R35H", "RD", "RD5"):
        error = abs(10**frame[model]-frame.Damage)
        family = error.groupby(frame.Member).sum() / frame.groupby("Member").Damage.sum()
        rows.append(dict(Model=model, Pooled=error.sum()/frame.Damage.sum(), Equal=family.mean(),
                         **family.to_dict()))
    return rows


def check_gp(draws, check):
    gp = draws[draws.Model == "GP"]
    errors = {}
    for paper, label, scale in [("mean_WAPE", "MeanWAPE", 1), ("run_WAPE", "RunWAPE", 1),
                                ("leader_severe_fraction", "SevereN", 47)]:
        z = gp.merge(check[check.Metric == paper], on=["Budget", "Target", *PAIR],
                     validate="1:1")
        require(len(z) == 320, "GP reference mismatch")
        discrepancies = [np.abs(z[label + "_" + arm[0]] / scale - z[arm]).max()
                         for arm in ARMS]
        errors[paper] = float(max(discrepancies))
    require(max(errors.values()) < 1e-10, "GP scores disagree with archived pairs")
    return errors


def main():
    parser = argparse.ArgumentParser(description="Matched allocation and damage prediction")
    parser.add_argument("--data", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    root, out = args.data.resolve(), args.out.resolve()
    obs, source, sched, held, check, pred = read_inputs(root)
    env, groups, values, channels, jobs, tr = prepare(obs, source, sched, held)
    gp = gp_predictions(jobs, held, pred, channels, groups)
    locals_ = interpolate(env, groups, values, jobs, tr, held)
    test = env.loc[groups.index].join(groups)
    observed = values[env.index.get_indexer(groups.index)]
    summary, pairs, contributions, influence = [], [], [], []
    for target in ("My", "Mz"):
        use = channels.get_level_values("Target") == target
        truth = observed[:, :, use]
        for k, budget in enumerate(BUDGETS):
            for model, estimates in zip(MODELS, (gp[k], *locals_[:, k])):
                p = estimates[..., use]
                draws, result, cases, hit = pair_metrics(p, truth, test)
                row = dict(Budget=budget, Target=target, Model=model)
                summary.append({**row, **result})
                pairs.append(draws.assign(**row))
                contributions.extend({**row, **item} for item in cases)
                if model == "GP":
                    influence.extend({**row, **item} for item in
                                     gp_influence(p, truth, hit, groups, test))
    pairs = pd.concat(pairs, ignore_index=True)
    check_gp(pairs, check)
    out.mkdir(parents=True, exist_ok=True)
    pairs = pairs[GROUP + [c for c in pairs if c not in GROUP]]
    for name, rows in [("paired_summary", summary), ("paired_draws", pairs),
                       ("condition_contributions", contributions), ("gp_group_influence", influence),
                       ("family_wape", family_wape(root, obs))]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), encoding="utf-8-sig",
                                 index=False, float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
