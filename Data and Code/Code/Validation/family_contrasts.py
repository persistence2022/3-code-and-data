from pathlib import Path
import os
import sys
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]).resolve()
assert OUT != ROOT and ROOT not in OUT.parents
OUT.mkdir(exist_ok=True, parents=True)
FAMILIES = ["DB", "CB", "TC"]
MODELS = ["R3H", "R35H", "RD5", "R35", "R5", "R3"]
REPS = 100000
SEEDS = {"P1": 429733, "P2": 429734, "Speed": 429735, "Source17": 429736}


def load(file):
    return pd.read_csv(file, float_precision="round_trip")


def sample_units(frame, split):
    key = {"Speed": "WindSpeed", "Source17": "SourceGroup"}.get(split, "ConditionID")
    labels, row = np.unique(frame[key].to_numpy(), return_inverse=True)
    assert len(labels) == {"Speed": 12, "Source17": 17}.get(split, 56)
    blocks = np.zeros(len(labels), dtype=int)
    if key == "ConditionID":
        strata = frame[[key, "DLC"]].drop_duplicates().set_index(key)
        assert strata.index.is_unique
        blocks = strata.loc[labels, "DLC"].to_numpy()
    draws = np.zeros((REPS, len(labels)), dtype=np.int16)
    rng = np.random.default_rng(SEEDS[split])
    for block in np.unique(blocks):
        ix = np.flatnonzero(blocks == block)
        draws[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=REPS)
    assert (draws.sum(1) == len(labels)).all()
    return key, labels, row, draws


def aggregate(frame, row, n):
    family = pd.Categorical(frame.FamilyCode, categories=FAMILIES).codes
    assert family.min() == 0
    logd = frame.LogDamage.to_numpy()[:, None]
    d = frame.Damage.to_numpy()[:, None]
    np.testing.assert_allclose(logd, np.log10(d), rtol=0, atol=3e-13)
    z = frame[MODELS].to_numpy()
    cells = np.c_[np.ones(len(z)), d, np.abs(10.0 ** z - d), (z - logd) ** 2]
    cube = np.zeros((n, len(FAMILIES), cells.shape[1]))
    np.add.at(cube, (row, family), cells)
    assert (cube[:, :, 1] > 0).all()
    assert (np.ptp(cube[:, :, 0], axis=1) == 0).all()
    return cube


def losses(total):
    counts, d = total[..., 0:1], total[..., 1:2]
    wape = total[..., 2:2 + len(MODELS)] / d
    rmse = np.sqrt(total[..., 2 + len(MODELS):] / counts)
    return wape, rmse


def bounds(values):
    return np.quantile(values, [0.025, 0.975], method="linear")


def save(rows, name, columns):
    out = pd.DataFrame(rows, columns=columns.split())
    assert not out.isna().any().any()
    out.to_csv(OUT / (name + ".csv"), index=False, float_format="%.15g")


channels = load(ROOT / "Derived/ResponseChannels.csv")
lookup = ["Target", "LocationID"]
base = load(ROOT / "Derived/Spectra/AnalysisRows.csv")
match = lookup + ["CaseID", "ConditionID"]
base = base[match + ["Damage", "DLC", "WindSpeed"]].merge(
    channels[lookup + ["FamilyCode"]], on=lookup, validate="many_to_one")
base = base.merge(load(ROOT / "Results/SourceGroups/SourceGroups.csv")[["ConditionID", "SourceGroup"]],
                  on="ConditionID", validate="many_to_one")
ref = load(OUT / "moment_refits.csv").set_index(["validation", "component", "model"])
reported = load(OUT / "moment_contrasts.csv").set_index(["validation", "component", "model", "versus", "loss"])
parts, contrasts, sensitivity, omissions, effects = [], [], [], [], []
for split in SEEDS:
    val = load(OUT / ("moment_predictions_" + split + ".csv"))
    x = val.merge(base, on=match + ["SourceGroup"], validate="one_to_one")
    assert len(x) == len(val) == len(base) == 21168
    for target, g in x.groupby("Target"):
        assert len(g) == {"My": 14112, "Mz": 7056}[target]
        unit, units, idx, freq = sample_units(g, split)
        cells = aggregate(g, idx, len(units))
        totals = cells.sum(0)
        overall = totals.sum(0)
        fw, fl = losses(totals)
        pw, pl = losses(overall)
        for j, name in enumerate(MODELS):
            saved = ref.loc[(split, target, name)]
            np.testing.assert_allclose([pw[j], pl[j]], [saved.WAPE, saved.logRMSE], rtol=0, atol=2e-11)
        weight = totals[:, 1] / overall[1]
        change = fw[:, 1] - fw[:, 0]
        c_w = weight * change
        c_l = (totals[:, 3 + len(MODELS)] - totals[:, 2 + len(MODELS)]) / (overall[0] * (pl[0] + pl[1]))
        np.testing.assert_allclose([c_w.sum(), c_l.sum()], [pw[1] - pw[0], pl[1] - pl[0]], rtol=0, atol=2e-13)
        for j, family in enumerate(FAMILIES):
            parts.append([split, target, family, int(totals[j, 0]), totals[j, 1], weight[j],
                          fw[j, 0], fw[j, 1], change[j], c_w[j], fl[j, 0], fl[j, 1], c_l[j]])
        boot = freq @ cells.sum(axis=1)
        bw, bl = losses(boot)
        den = freq @ cells[:, :, 1]
        num = freq @ (cells[:, :, 3] - cells[:, :, 2])
        by_family = num / den
        paired = by_family.mean(axis=1)
        pooled = num.sum(axis=1) / den.sum(axis=1)
        np.testing.assert_allclose(pooled, bw[:, 1] - bw[:, 0], atol=2e-13, rtol=0)
        for model, base_model, loss, delta, draws in [
                ("R35H", "R3H", "WAPE", c_w.sum(), pooled),
                ("R35H", "R3H", "logRMSE", pl[1] - pl[0], bl[:, 1] - bl[:, 0]),
                ("R35", "R5", "WAPE", pw[3] - pw[4], bw[:, 3] - bw[:, 4]),
                ("R35", "R5", "logRMSE", pl[3] - pl[4], bl[:, 3] - bl[:, 4])]:
            existing = reported.loc[(split, target, model, base_model, loss)]
            np.testing.assert_allclose([delta, *bounds(draws)], [existing.change, existing.p025, existing.p975],
                                       atol=2e-11, rtol=0)
        gap = paired - pooled
        sensitivity.append([split, target, unit, len(units), REPS, pw[0], pw[1], c_w.sum(), *bounds(pooled),
                            fw[:, 0].mean(), fw[:, 1].mean(), change.mean(), *bounds(paired),
                            change.mean() - c_w.sum(), *bounds(gap)])
        if c_w.sum() * change.mean() < 0:
            t = c_w.sum() / (c_w.sum() - change.mean())
            wt = (1 - t) * weight + t / 3
            assert 0 < t < 1 and abs(wt @ change) < 1e-13
            effects.append([split, target, t, *wt])
        for i, j in [(3, 2), (3, 4), (3, 5)]:
            for loss, levels, samples in [("WAPE", pw, bw), ("logRMSE", pl, bl)]:
                contrasts.append([split, target, MODELS[i], MODELS[j], loss, unit, len(units), REPS,
                                  levels[i], levels[j], levels[i] - levels[j], *bounds(samples[:, i] - samples[:, j])])
        src, loc = np.unique(g.SourceGroup.to_numpy(), return_inverse=True)
        assert len(src) == 17
        leaves = aggregate(g, loc, len(src))
        remain = totals[None, :, :] - leaves
        assert (remain[:, :, 1] > 0).all()
        wp, lp = losses(remain.sum(axis=1))
        ew = losses(remain)[0].mean(axis=1)
        for i, block in enumerate(src):
            speed = g.loc[g.SourceGroup == block, "WindSpeed"].unique()
            assert len(speed) == 1
            omissions.append([split, target, block, speed[0], wp[i, 1] - wp[i, 0], ew[i, 1] - ew[i, 0],
                              lp[i, 3] - lp[i, 2], wp[i, 3] - wp[i, 2], lp[i, 3] - lp[i, 4], wp[i, 3] - wp[i, 4]])
        print(split, target, "paired weight rules and reference models", flush=True)

save(parts, "family_components", "validation component family entries damage weight WAPE_R3H WAPE_R35H "
     "within_change pooled_contribution logRMSE_R3H logRMSE_R35H logRMSE_contribution")
save(sensitivity, "family_weighting", "validation component unit blocks draws pooled_R3H pooled_R35H "
     "pooled_change pooled_lower pooled_upper equal_R3H equal_R35H equal_change equal_lower equal_upper "
     "interaction interaction_lower interaction_upper")
save(effects, "family_crossover", "validation component fraction_equal DB_weight CB_weight TC_weight")
save(contrasts, "moment_benchmarks", "validation component model versus metric unit blocks draws "
     "score reference difference lower upper")
save(omissions, "moment_omissions", "validation component omitted_source speed_mps pooled_change equal_change "
     "R35_RD5_logRMSE R35_RD5_WAPE R35_R5_logRMSE R35_R5_WAPE")
