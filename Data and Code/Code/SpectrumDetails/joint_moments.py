from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from summarize_cycles import sampled_weights

ROOT = Path(__file__).resolve().parents[2] / "Derived" / "Spectra"
KEY = ["CaseID", "Target", "LocationID"]
MODEL = {"R3Share": [0, 2], "R35": [0, 1], "R35H": [0, 1, 2]}


def read(name):
    return pd.read_csv(name, float_precision="round_trip")


def ranges():
    data = np.fromfile(ROOT / "Cycles_Count_Range_float64le.bin", dtype="<f8").reshape(-1, 2)
    ind = read(ROOT / "Independent_CycleBinary_Index.csv")
    result = []
    for v in ind.itertuples(index=False):
        i = v.OffsetPairs
        n, r = data[i:i + v.NumberPairs].T
        assert np.all((n == 1) | (n == .5)) and np.all(r >= 0)
        q = n * r**3
        weighted = np.sqrt((q @ (r*r)) / q.sum())
        top = np.argsort(-r)
        take = np.minimum(n[top], np.maximum(0., .05*n.sum() - np.r_[0., n[top].cumsum()[:-1]]))
        share = (take @ r[top]**3) / q.sum()
        result.append([v.CaseID, v.LoadComponent, v.StationIndex, weighted, share])
    assert len(result) == 4704
    return pd.DataFrame(result, columns=["CaseID", "Target", "StationIndex", "Rw", "H"])


def refit(folder):
    a = read(ROOT / "AnalysisRows.csv").merge(
        ranges(), validate="many_to_one", on=["CaseID", "Target", "StationIndex"])
    assert len(a) == 21168
    dr = abs(a.Rw / np.sqrt(a.MomentRate5 / a.MomentRate3) - 1).max()
    assert dr < 1e-11 and a.H.between(0., 1.).all()
    u = read(folder / "SharePredictions.csv")
    frame = read(folder / "JointPredictions.csv")
    c = read(folder / "JointCoefficients.csv")
    coef = c.set_index(["Partition", "Target", "LocationID", "OuterFold"]).sort_index()
    assert coef.index.is_unique and len(coef) == 1386
    t = u.merge(frame, on=KEY + ["Partition", "OuterFold"], validate="one_to_one")
    t = t.merge(a[KEY + ["H", "Duration", "MomentRate3", "MomentRate5", "LogRate"]],
                on=KEY, validate="many_to_one")
    assert len(t) == 63504 and not t.duplicated(KEY + ["Partition"]).any()
    maximum = 0.
    for split, z in t.groupby(["Partition", "Target", "LocationID"]):
        g = pd.get_dummies(z.DLC).to_numpy(float)
        x = np.log10(z[["MomentRate3", "MomentRate5", "H"]].to_numpy())
        y = z.LogRate.to_numpy()
        for fold in z.OuterFold.unique():
            tr = z.OuterFold.to_numpy() != fold
            w = g[tr].T / g[tr].sum(0)[:, None]
            xx = x - g @ (w @ x[tr])
            yy = y - g @ (w @ y[tr])
            for model, cols in MODEL.items():
                b, _, rank, _ = np.linalg.lstsq(xx[tr][:, cols], yy[tr], rcond=None)
                assert rank == len(cols)
                pred = (xx[~tr][:, cols] @ b + g[~tr] @ (w @ y[tr])
                        + np.log10(z.Duration.to_numpy()[~tr]))
                maximum = max(maximum, abs(pred - z[model].to_numpy()[~tr]).max())
                if model == "R35H":
                    d = coef.loc[split + (fold,)]
                    slopes = [b[0] + b[1], 2*b[1], b[2]]
                    assert np.max(abs(slopes - d[["SlopeJ3", "SlopeWeightedRange",
                                                   "SlopeShare"]].to_numpy(float))) < 1e-8
    assert maximum < 1e-8
    print(f"Weighted ranges: max relative difference {dr:.12g}. "
          f"Three regressions: max absolute difference over {len(t)*3:,} predictions {maximum:.12g}.")
    return t, c


def contrast(folder):
    t, c = refit(folder)
    rows = []
    for i, split in enumerate(["P1", "P2", "Speed"]):
        for target in ["My", "Mz"]:
            z = t[(t.Partition == split) & (t.Target == target)]
            f = c[(c.Partition == split) & (c.Target == target)]
            key = "WindSpeed" if split == "Speed" else "ConditionID"
            assert z.groupby(key).OuterFold.nunique().max() == 1
            g = z.groupby(key, sort=True).agg(DLC=("DLC", "first"), n=("Damage", "size"),
                                              damage=("Damage", "sum"))
            w = sampled_weights(g, 100000, 429733+i, key == "WindSpeed")
            for metric in ["logRMSE", "WAPE"]:
                loss = {}
                for name in MODEL:
                    if metric == "logRMSE":
                        err = (z[name] - z.LogDamage)**2
                        loss[name] = np.sqrt(w @ err.groupby(z[key]).sum().to_numpy() /
                                             (w @ g.n.to_numpy()))
                    else:
                        err = abs(10.**z[name] - z.Damage)
                        loss[name] = w @ err.groupby(z[key]).sum().to_numpy() / (w @ g.damage.to_numpy())
                for ref, slope in [("R3Share", "SlopeWeightedRange"), ("R35", "SlopeShare")]:
                    diff = loss["R35H"] - loss[ref]
                    lo, hi = np.quantile(diff[1:], [.025, .975])
                    rows.append([split, target, metric, ref, loss[ref][0], loss["R35H"][0], diff[0],
                                 lo, hi, slope, len(f), f[slope].median(), (f[slope] > 0).sum()])
    cols = ["Partition", "Target", "Metric", "Reference", "ReferenceError", "JointError",
            "Difference", "Lower", "Upper", "AddedSlope", "Fits", "MedianSlope", "PositiveSlopes"]
    pd.DataFrame(rows, columns=cols).to_csv(folder / "JointEffects.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    contrast(parser.parse_args().folder)
