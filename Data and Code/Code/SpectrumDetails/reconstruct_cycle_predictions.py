import argparse
from pathlib import Path
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2]
PENALTIES = np.array([1e-6, 1e-4, 1e-2, 1, 100])
SPECTRUM_KEYS = ["CaseID", "LoadComponent", "StationIndex"]
KEYS = ["Target", "LocationID", "CaseID"]
MODELS = {
    "C1": None, "C3": "P3", "Upper01": "Upper01", "Rest99": "Rest99",
    "Upper05": "Upper05", "Rest95": "Rest95", "Upper10": "Upper10", "Rest90": "Rest90",
    "L2": "P3", "L2Upper05": "Upper05", "L2Rest95": "Rest95",
    "RD": "P3", "RDUpper05": "Upper05", "RDRest95": "Rest95"
}


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def contributions(folder):
    src = DATA / "Derived/Spectra"
    index = read(src / "Independent_CycleBinary_Index.csv")
    spectra = read(src / "SpectrumDescriptors.csv")
    history = index.merge(spectra[SPECTRUM_KEYS + ["EquivalentCycles", "PeakToPeak", "P3"]],
                          on=SPECTRUM_KEYS, validate="one_to_one")
    reference = read(folder / "CycleContributions.csv")
    pairs = np.memmap(src / "Cycles_Count_Range_float64le.bin", dtype="<f8", mode="r").reshape(-1, 2)
    values = []
    for record in history.itertuples():
        block = pairs[record.OffsetPairs:record.OffsetPairs + record.NumberPairs]
        n, v = block[block[:, 1].argsort()].T
        assert n.sum() == record.EquivalentCycles
        d3 = n * (v / record.PeakToPeak) ** 3
        retained = np.interp(n.sum() * np.array([.99, .95, .90]), np.r_[0, n.cumsum()],
                             np.r_[0, d3.cumsum()]) / n.sum()
        full = d3.sum() / n.sum()
        values.append(np.vstack([full - retained, retained]).T.ravel())
    assert len(values) == 4704 and reference[SPECTRUM_KEYS].equals(history[SPECTRUM_KEYS])
    original = reference.iloc[:, 3:].to_numpy()
    delta = np.max(np.abs(np.array(values) - original) / original)
    assert delta < 2e-10
    reference.iloc[:, 3:] = np.array(values)
    rows = read(src / "AnalysisRows.csv")
    rows = rows.merge(reference.rename(columns={"LoadComponent": "Target"}),
                      on=["Target", "CaseID", "StationIndex"], validate="many_to_one")
    assert len(rows) == 21168
    print(f"Partial moments: {np.size(values):,}. Maximum relative difference {delta:.12g}.")
    return rows


def design(x, train, linear):
    if linear:
        return x
    z = (x - x[train].mean(0)) / x[train].std(axis=0, ddof=1)
    a, b = z[:, 0], z[:, 1]
    return np.column_stack([a, b, a*a, a*b, b*b, a**3, a*a*b, a*b*b, b**3, z[:, 2:]])


def predict(x, y, dlc, train, test, linear, grid):
    z = design(x, train, linear)
    z = z / z[train].std(axis=0, ddof=1)
    mean = dlc[train].T / dlc[train].sum(0)[:, None]
    inputs = z[train] - dlc[train] @ (mean @ z[train])
    output = y[train] - dlc[train] @ (mean @ y[train])
    held_out = z[test] - dlc[test] @ (mean @ z[train])
    u, s, vt = np.linalg.svd(inputs, full_matrices=False)
    projected = (u.T @ output) * s
    offset = (dlc[test] @ (mean @ y[train]))[:, None]
    return offset + (held_out @ vt.T) @ (projected[:, None] / (s[:, None]**2 + train.sum() * grid[None, :]))


def estimate(rows, reference):
    assert len(rows) == 336
    dlc = pd.get_dummies(rows.DLC).to_numpy(float)
    y = rows.LogRate.to_numpy()
    inner = rows.inner.to_numpy()
    train = inner != 0
    test = ~train
    for model, shape in MODELS.items():
        descriptor = shape if shape == "P3" else str(shape) + "_input"
        cols = ["PeakToPeak", "CycleRate"] + ([descriptor] if shape else [])
        x = np.log10(rows[cols].to_numpy(float))
        if model.startswith("RD"):
            rate = x[:, 0] * 3 + x[:, 1] + x[:, 2]
            offset = dlc[train].T @ (y-rate)[train] / dlc[train].sum(0)
            estimate_log = rate[test] + dlc[test] @ offset
        else:
            linear = model.startswith("L2")
            loss = np.zeros(len(PENALTIES))
            for group in (1, 2, 3):
                valid = inner == group
                pred = predict(x, y, dlc, train & ~valid, valid, linear, PENALTIES)
                loss += ((pred - y[valid, None])**2).sum(0) / train.sum()
            chosen = PENALTIES[[np.argmin(loss)]]
            assert reference.loc[model, "Lambda"] == chosen[0]
            estimate_log = predict(x, y, dlc, train, test, linear, chosen)[:, 0]
        prediction = estimate_log + np.log10(rows.Duration.to_numpy()[test])
        difference = np.max(np.abs(prediction - rows[model].to_numpy()[test]))
        assert difference < 1e-7
        yield int(test.sum()), difference, int(not model.startswith("RD"))


def reconstruct(folder):
    raw = read(folder / "PredictedLogDamage.csv")
    folds = read(folder / "Folds.csv")
    penalties = read(folder / "RidgePenalties.csv")
    calculated = contributions(folder)
    predictions = selected = 0
    largest = 0.
    for split in ["P1", "P2", "Speed"]:
        sample = raw[raw.Partition == split].merge(calculated, on=KEYS, validate="one_to_one",
                                                   suffixes=("", "_input"))
        assert np.max(np.abs(sample.LogDamage - sample.LogDamage_input)) < 1e-12
        for fold in sorted(sample.OuterFold.unique()):
            inner = folds[(folds.Partition == split) & (folds.OuterFold == fold)]
            sample["inner"] = sample[["Target", "ConditionID"]].merge(
                inner, on=["Target", "ConditionID"], validate="many_to_one").InnerFold.to_numpy()
            assert np.all((sample.inner == 0) == (sample.OuterFold == fold))
            assert sample.groupby("ConditionID").inner.nunique().max() == 1
            if split == "Speed":
                assert sample.groupby("WindSpeed").inner.nunique().max() == 1
            chosen = penalties[(penalties.Partition == split) & (penalties.OuterFold == fold)]
            chosen = chosen.set_index(["Target", "LocationID", "Model"]).sort_index()
            for key, block in sample.groupby(["Target", "LocationID"]):
                for n, error, count in estimate(block, chosen.loc[key]):
                    predictions += n
                    selected += count
                    largest = max(largest, error)
    assert predictions == 889056 and selected == len(penalties) == 15246
    print(f"Predictions: {predictions:,}. Penalties: {selected:,}. Maximum absolute difference {largest:.12g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=DATA / "Results/CycleContributions")
    reconstruct(parser.parse_args().folder)
