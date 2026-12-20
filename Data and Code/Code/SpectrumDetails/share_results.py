import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_cycles import sampled_weights

DATA = Path(__file__).resolve().parents[2]
MODELS = ["RD", "RDUpper05", "RDShare", "R3", "R35", "R3Share"]
CONTRASTS = [("RDShare", "RD"), ("RDShare", "RDUpper05"), ("RDShare", "R3"),
             ("R3Share", "RDShare"), ("R3Share", "R3"), ("R3Share", "R35")]
KEYS = ["Target", "LocationID", "CaseID"]


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def residualize(z, groups, training):
    mean = (groups[training].T / groups[training].sum(0)[:, None]) @ z[training]
    return z - groups @ mean


def solve(block, coeffs, fold):
    levels = pd.get_dummies(block.DLC).to_numpy(float)
    fit = block.OuterFold.to_numpy() != fold
    x = block[["log3", "log5", "share"]].to_numpy()
    rate = block.LogRate.to_numpy()
    z = residualize(x, levels, fit)
    y = residualize(rate, levels, fit)
    max_error = 0.
    for name, features, fixed in zip(MODELS,
                                     ([], [], [2], [0], [0, 1], [0, 2]),
                                     ([0], [0, 2], [0], [], [], [])):
        b = np.zeros(3)
        b[fixed] = 1
        if features:
            b[features] = np.linalg.lstsq(z[fit][:, features], (y - z @ b)[fit], rcond=None)[0]
        baseline = rate - residualize(rate, levels, fit)
        pred = baseline[~fit] + z[~fit] @ b + np.log10(block.Duration.to_numpy()[~fit])
        error = np.max(np.abs(pred - block[name].to_numpy()[~fit]))
        assert error < 1e-8
        saved = coeffs.loc[name, ["SlopeJ3", "SlopeJ5", "SlopeShare"]].to_numpy(float)
        assert np.max(np.abs(b - saved)) < 1e-8
        intercepts = coeffs.loc[name, ["DLC12", "DLC24A", "DLC24B", "DLC24C", "DLC64"]].to_numpy(float)
        assert np.max(np.abs((x[~fit] @ saved + levels[~fit] @ intercepts +
                             np.log10(block.Duration.to_numpy()[~fit])) - pred)) < 1e-8
        max_error = max(error, max_error)
    return max_error


def verify(folder, p, coefficients):
    raw = read(DATA / "Derived/Spectra/AnalysisRows.csv")
    c = read(folder / "CycleContributions.csv").rename(columns={"LoadComponent": "Target"})
    keys = ["Target", "StationIndex", "CaseID"]
    r = raw.merge(c[keys + ["Upper05"]], on=keys, validate="many_to_one")
    z = p.merge(r[KEYS + ["Upper05", "P3", "LogRate", "MomentRate3", "MomentRate5", "Duration"]],
                on=KEYS, validate="many_to_one")
    z["log3"] = np.log10(z.MomentRate3)
    z["log5"] = np.log10(z.MomentRate5)
    z["share"] = np.log10(z.Upper05 / z.P3)
    assert len(z) == len(p) == 63504
    model_key = ["Partition", "Target", "LocationID", "OuterFold", "Model"]
    indexed = coefficients.set_index(model_key).sort_index()
    assert indexed.index.is_unique
    assert len(indexed) == 8316
    maximum = 0.
    for key, part in z.groupby(["Partition", "Target", "LocationID"]):
        assert len(part) == 336
        for k in sorted(part.OuterFold.unique()):
            maximum = max(maximum, solve(part, indexed.loc[key + (k,)], k))
    print(f"Share models: {len(indexed):,} independent fits. "
          f"Maximum absolute error across {len(p)*len(MODELS):,} predictions {maximum:.12g}.")


def summarize(folder):
    p = read(folder / "SharePredictions.csv")
    c = read(folder / "ShareCoefficients.csv")
    assert not p.duplicated(["Partition"] + KEYS).any()
    verify(folder, p, c)
    scores, contrasts, slopes = [], [], []
    for i, part in enumerate(["P1", "P2", "Speed"]):
        for target in ["My", "Mz"]:
            z = p[(p.Partition == part) & (p.Target == target)].copy()
            speed = part == "Speed"
            key = "WindSpeed" if speed else "ConditionID"
            assert z.groupby(key).OuterFold.nunique().max() == 1
            b = z.groupby(key, sort=True).agg(DLC=("DLC", "first"), count=("Damage", "size"),
                                              total=("Damage", "sum"))
            w = sampled_weights(b, 2000, 53291 + i, speed)
            for metric in ["logRMSE", "WAPE"]:
                loss = {}
                for model in MODELS:
                    if metric == "logRMSE":
                        err = (z[model] - z.LogDamage)**2
                        v = np.sqrt(w @ err.groupby(z[key]).sum().to_numpy() / (w @ b["count"].to_numpy()))
                    else:
                        err = np.abs(10.**z[model] - z.Damage)
                        v = w @ err.groupby(z[key]).sum().to_numpy() / (w @ b.total.to_numpy())
                    loss[model] = v
                    scores.append([part, target, metric, model, v[0]])
                for a, ref in CONTRASTS:
                    diff = loss[a] - loss[ref]
                    low, high = np.quantile(diff[1:], [.025, .975])
                    contrasts.append([part, target, metric, a, ref, diff[0], low, high])
            for model in ("RDShare", "R3Share"):
                u = c[(c.Partition == part) & (c.Target == target) & (c.Model == model)]
                for variable in (["SlopeShare"] if model == "RDShare" else ["SlopeJ3", "SlopeShare"]):
                    values = u[variable].to_numpy()
                    q = np.quantile(values, [.25, .5, .75], method="hazen")
                    slopes.append([part, target, model, variable, len(u), *q, (values > 0).sum()])
    pd.DataFrame(scores, columns=["Partition", "Target", "Metric", "Model", "Error"]).to_csv(
        folder / "ShareErrors.csv", index=False)
    pd.DataFrame(contrasts, columns=["Partition", "Target", "Metric", "Model", "Reference",
                                   "Difference", "Lower", "Upper"]).to_csv(
        folder / "ShareContrasts.csv", index=False)
    pd.DataFrame(slopes, columns=["Partition", "Target", "Model", "Coefficient", "Fits", "Q1",
                                 "Median", "Q3", "Positive"]).to_csv(folder / "ShareSlopes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
