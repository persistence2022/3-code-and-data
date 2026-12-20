from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def analyze(package, root):
    def read(path):
        return pd.read_csv(path, float_precision="round_trip")
    p = read(root / "PredictedLogDamage.csv")
    z = read(root / "CycleContributions.csv").rename(columns={"LoadComponent": "Target"})
    raw = read(package / "Derived/Spectra/AnalysisRows.csv")
    index = ["Target", "StationIndex", "CaseID"]
    data = raw.merge(z[index + ["Upper05"]], on=index, validate="many_to_one")
    data["log_share"] = np.log10(data["Upper05"] / data["P3"])
    keys = ["Target", "LocationID", "CaseID"]
    p = p.merge(data[keys + ["log_share"]], on=keys, validate="many_to_one")
    out = []
    for (part, component), block in p.groupby(["Partition", "Target"]):
        change = np.zeros(len(block))
        block = block.reset_index(drop=True)
        for fold in sorted(block.OuterFold.unique()):
            test = block.OuterFold == fold
            grp = ["LocationID", "DLC"]
            training_mean = block[~test].groupby(grp).log_share.mean()
            positions = pd.MultiIndex.from_frame(block.loc[test, grp])
            change[test] = block.log_share[test] - training_mean.reindex(positions).to_numpy()
        residual = block.RD.to_numpy() - block.LogDamage.to_numpy()
        updated = block.RDUpper05.to_numpy() - block.LogDamage.to_numpy()
        base = np.mean(residual ** 2)
        square = np.mean(change ** 2)
        cross = 2 * np.mean(residual * change)
        contrast = np.mean(updated ** 2) - base
        assert np.max(np.abs(updated - residual - change)) < 1e-10
        assert abs(contrast - (square + cross)) < 1e-10
        out.append([part, component, len(block), base, square, cross, contrast])
    pd.DataFrame(out, columns=["Partition", "Target", "Responses", "FullMSE", "SquaredShift",
                               "TwiceErrorShiftProduct", "ChangeInMSE"]).to_csv(
        root / "OffsetEffects.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    analyze(Path(__file__).resolve().parents[2], args.root)
