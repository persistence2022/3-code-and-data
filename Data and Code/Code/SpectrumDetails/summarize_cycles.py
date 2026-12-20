import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["C1", "C3", "Upper01", "Rest99", "Upper05", "Rest95", "Upper10", "Rest90"]
PAIRS = [(a, b) for a, b in zip(MODELS[2::2], MODELS[3::2])]
PAIRS += [(a, b) for a in MODELS[2:] for b in ("C3", "C1")]
PAIRS += [("C3", "C1")]


for prefix in ["L2", "RD"]:
    upper, rest = prefix + "Upper05", prefix + "Rest95"
    MODELS += [prefix, upper, rest]
    PAIRS += [(upper, rest), (upper, prefix), (prefix, "C3"), (upper, "Upper05")]


def sampled_weights(groups, count, seed, speed):
    rng = np.random.default_rng(seed)
    draws = np.zeros((count, len(groups)))
    labels = np.zeros(len(groups)) if speed else groups["DLC"].to_numpy()
    for label in np.unique(labels):
        cols = np.flatnonzero(labels == label)
        draws[:, cols] = rng.multinomial(len(cols), np.ones(len(cols)) / len(cols), count)
    assert np.all(draws.sum(axis=1) == len(groups))
    return np.vstack([np.ones(len(groups)), draws])


def summarize(root):
    raw = pd.read_csv(root / "PredictedLogDamage.csv")
    assert len(raw) == 21168 * 3
    assert not raw.duplicated(["Partition", "Target", "CaseID", "LocationID"]).any()
    assert np.max(np.abs(np.log10(raw.Damage) - raw.LogDamage)) < 1e-11
    assert np.isfinite(raw[MODELS].to_numpy()).all()
    scores, effects, fractions, speed_stats = [], [], [], []
    for h, part in enumerate(["P1", "P2", "Speed"]):
        for target, locations in [("My", 42), ("Mz", 21)]:
            t = raw[(raw.Target == target) & (raw.Partition == part)].copy()
            use_speed = part == "Speed"
            assert len(t) == 336 * locations and t.ConditionID.nunique() == 56
            key = "WindSpeed" if use_speed else "ConditionID"
            assert t.groupby(key).OuterFold.nunique().max() == 1
            unit = t.groupby(key, sort=True).agg(DLC=("DLC", "first"), count=("Damage", "size"),
                                                  total=("Damage", "sum"))
            weights = sampled_weights(unit, 2000, 53291 + h, use_speed)
            rms, wape = {}, {}
            for m in MODELS:
                t["sse"] = (t[m] - t.LogDamage) ** 2
                t["ae"] = np.abs(10.0 ** t[m] - t.Damage)
                q = t.groupby(key, sort=True)[["sse", "ae"]].sum()
                assert unit.index.equals(q.index)
                rms[m] = np.sqrt((weights @ q.sse.to_numpy()) / (weights @ unit["count"].to_numpy()))
                wape[m] = (weights @ q.ae.to_numpy()) / (weights @ unit.total.to_numpy())
                scores.append([part, target, m, rms[m][0], wape[m][0], len(unit)])
                if use_speed:
                    for k in q.index:
                        speed_stats.append([target, k, m, unit.loc[k, "count"],
                                            np.sqrt(q.loc[k, "sse"] / unit.loc[k, "count"]),
                                            q.loc[k, "sse"] / q.sse.sum(), q.loc[k, "ae"] / unit.loc[k, "total"],
                                            q.loc[k, "ae"] / q.ae.sum()])
            for name, metric in [("logRMSE", rms), ("WAPE", wape)]:
                for first, ref in PAIRS:
                    delta = metric[first] - metric[ref]
                    lo, hi = np.quantile(delta[1:], [.025, .975])
                    effects.append([part, target, name, first, ref, delta[0], lo, hi])
            for first in MODELS[2:8]:
                den = rms["C1"] ** 2 - rms["C3"] ** 2
                if np.min(den) > 0:
                    share = (rms["C1"] ** 2 - rms[first] ** 2) / den
                    lo, hi = np.quantile(share[1:], [.025, .975])
                    fractions.append([part, target, first, share[0], lo, hi])
    pd.DataFrame(speed_stats, columns=["Target", "WindSpeed", "Model", "Responses", "logRMSE",
                                       "SquaredErrorShare", "WAPE", "AbsoluteErrorShare"]).to_csv(
        root / "WithheldSpeeds.csv", index=False)
    pd.DataFrame(scores, columns=["Partition", "Target", "Model", "logRMSE", "WAPE", "Clusters"]).to_csv(
        root / "Errors.csv", index=False)
    pd.DataFrame(effects, columns=["Partition", "Target", "Metric", "Model", "Reference",
                                  "Difference", "Lower", "Upper"]).to_csv(root / "Contrasts.csv", index=False)
    pd.DataFrame(fractions, columns=["Partition", "Target", "Model", "RelativeMSEGain", "Lower",
                                    "Upper"]).to_csv(root / "RelativeGains.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
