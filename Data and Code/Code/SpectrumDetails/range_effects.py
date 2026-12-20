from pathlib import Path
import argparse
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2]
SPECTRA = DATA / "Derived" / "Spectra"
GRID = np.array([1e-6, 1e-4, 1e-2, 1., 100.])
BASIS = {
    "L1": ["x", "y"],
    "L2": ["x", "y", "s"],
    "Q": ["x", "y", "xx", "xy", "yy"],
    "C2": ["x", "y", "s", "xx", "xy", "xs", "yy", "ys", "ss"],
    "C1": ["x", "y", "xx", "xy", "yy", "xxx", "xxy", "xyy", "yyy"],
    "C3": ["x", "y", "xx", "xy", "yy", "xxx", "xxy", "xyy", "yyy", "s"]
}
KEY = ["Target", "LocationID", "CaseID"]
def read(path):
    return pd.read_csv(path, float_precision="round_trip")

def polynomial(z, name):
    columns = dict(zip("xys", z.T))
    return np.column_stack([np.prod([columns[k] for k in t], axis=0)
                            for t in BASIS[name]])

def predict(features, groups, y, train, test, name, grid, slope=False):
    x = features[train]
    mean = x.mean(0)
    scale = x.std(0, ddof=1)
    scale[scale < 1e-12] = 1.
    def terms(values):
        return polynomial((values-mean)/scale, name)
    a = terms(x)
    sd = a.std(0, ddof=1)
    sd[sd < 1e-12] = 1.
    one = groups[train]
    freq = one.sum(0)
    assert np.all(freq > 0)
    centers = (one.T @ a) / freq[:, None]
    means = (one.T @ y[train]) / freq
    u, s, vh = np.linalg.svd((a - one @ centers) / sd, full_matrices=False)
    c = (u.T @ (y[train] - one @ means)) * s
    w = vh.T @ (c[:, None] / (s[:, None]**2 + train.sum()*grid)) / sd[:, None]
    def fitted(values):
        return ((terms(values) - groups[test] @ centers) @ w +
                (groups[test] @ means)[:, None])
    z = features[test]
    val = fitted(z)
    if not slope:
        return val
    delta = np.zeros_like(z)
    delta[:, 0] = 1e-5
    deriv = (fitted(z+delta) - fitted(z-delta)) / (2e-5)
    exact = np.imag(fitted(z+1e-22j*delta))/(1e-27)
    assert np.max(np.abs(exact-deriv)) < 2e-6
    edge = z.copy()
    edge[:, 0] = np.maximum(z[:, 0], x[:, 0].min())
    return val[:, 0], exact[:, 0], (val-fitted(edge))[:, 0]

def summarize(folder, controls):
    p = read(folder / "RangePredictions.csv")
    f = read(folder / "RangeFits.csv")
    x = read(SPECTRA / "AnalysisRows.csv")
    assert not p.duplicated(KEY + ["Model"]).any()
    assert len(p) in (4032, 127008) and len(f)*28 == len(p)
    q = read(controls / "PredictedLogDamage.csv").query("Partition=='Speed'")
    recorded = read(controls / "Folds.csv").query("Partition=='Speed'")
    diff = np.zeros(6)
    h = p.merge(q[KEY + ["L2", "C1", "C3"]], on=KEY, validate="many_to_one")
    for name in ["L2", "C1", "C3"]:
        g = h[h.Model == name]
        diff[0] = max(diff[0], (g.PredLogDamage - g[name]).abs().max())
    p = p.merge(x[KEY + ["CycleRate", "PeakToPeak", "Duration", "P3", "LogRate", "DLC", "Damage"]],
                on=KEY, validate="many_to_one")
    assert np.max(abs(np.log10(p.Damage) - p.LogDamage)) < 1e-12
    reg = f.set_index(["Target", "LocationID", "Model", "WindSpeed"])
    assert reg.index.is_unique
    schedule = {}
    for (load, fold), s in recorded.groupby(["Target", "OuterFold"]):
        b = s.groupby("WindSpeed").InnerFold
        assert b.nunique().max() == 1 and b.ngroups == 12
        speed = s[s.InnerFold == 0].WindSpeed.unique()
        assert len(speed) == 1
        schedule[load, speed[0]] = b.first().to_dict()
    n = 0
    for (target, channel, name), z in p.groupby(["Target", "LocationID", "Model"]):
        assert len(z) == 336
        g = pd.get_dummies(z.DLC, dtype=float).to_numpy()
        y = z.LogRate.to_numpy()
        a = np.log10(z[["PeakToPeak", "CycleRate", "P3"]].to_numpy())
        assert np.max(abs(a[:, 0]-z.LogRange.to_numpy()))<1e-12
        for speed in range(2, 25, 2):
            block = z.WindSpeed.map(schedule[target, speed]).to_numpy()
            train = block > 0
            held = ~train
            assert np.all(held == (z.WindSpeed.to_numpy() == speed))
            loss = np.zeros_like(GRID)
            for j in [1, 2, 3]:
                test = block == j
                fit = train & ~test
                r = predict(a, g, y, fit, test, name, GRID)
                loss += ((r-y[test, None])**2).sum(0)
            loss /= train.sum()
            row = reg.loc[(target, channel, name, speed)]
            penalty = GRID[np.argmin(loss)]
            assert penalty == row.Lambda and train.sum() == row.Training
            assert np.max(abs(a[train, 0].min()-z.TrainMin.to_numpy()[held])) < 1e-12
            pred, deriv, extension = predict(a, g, y, train, held, name, np.array([penalty]), True)
            obs = z[held]
            d = [diff[0], abs(loss.min()-row.InnerMSE),
                 np.max(abs(pred+np.log10(obs.Duration)-obs.PredLogDamage)),
                 np.max(abs(deriv-obs.Slope)), np.max(abs(extension-obs.Extension)),
                 np.max(abs(pred-y[held]-(obs.PredLogDamage-obs.LogDamage)))]
            diff = np.maximum(diff, d)
            n += 1
    print(f"Reconstructed {n:,} range fits, {len(p):,} test rows. "
          f"Maximum differences for controls, validation loss, prediction, derivative, extension and residual: {diff}")
    assert n == len(f) and np.max(diff) < 2e-7
    p["Squared"] = (p.PredLogDamage-p.LogDamage)**2
    p["Absolute"] = abs(10.**p.PredLogDamage-p.Damage)
    assert np.all(np.isfinite(p[["Squared", "Absolute", "Slope", "Extension"]]))
    stats = []
    ext = []
    for (target, name), z in p.groupby(["Target", "Model"]):
        low = z.WindSpeed == 2
        assert (z.loc[low, "LogRange"] < z.loc[low, "TrainMin"]).all()
        for description, part in [("All", z), ("2", z[low]), ("4 to 24", z[~low])]:
            k = part.loc[part.Absolute.idxmax()]
            a, b, c = np.quantile(part.Slope, [0.25, 0.5, 0.75], method="hazen")
            wape = part.Absolute.sum()/part.Damage.sum()
            frac = part.Damage.sum()/z.Damage.sum()
            ratio = part.Absolute.sum()/z.Absolute.sum()
            assert abs(ratio - frac*wape/(z.Absolute.sum()/z.Damage.sum())) < 1e-12
            stats.append([target, name, description, len(part), (part.Slope < 0).sum(),
                          a, b, c, np.sqrt(part.Squared.mean()), wape, frac,
                          part.Squared.sum()/z.Squared.sum(), ratio, k.Absolute/part.Absolute.sum()])
        for speed, u in z.groupby("WindSpeed"):
            ex = u[u.LogRange < u.TrainMin]
            ext.append([target, name, speed, len(u), len(ex),
                        (ex.Slope < 0).sum(), (ex.Extension > 0).sum(),
                        (ex.Extension > 0).where(ex.Slope < 0, False).sum(),
                        ex.Extension.median() if len(ex) else np.nan,
                        np.sqrt(u.Squared.mean()), u.Absolute.sum()/u.Damage.sum()])
    pd.DataFrame(stats, columns=["Target","Model","Speeds","Responses","NegativeSlopes",
        "Q1","Median","Q3","logRMSE","WAPE","DamageShare","SquaredErrorShare",
        "AbsoluteErrorShare","LargestAbsoluteErrorShare"]).to_csv(folder/"RangeSummary.csv", index=False)
    pd.DataFrame(ext, columns=["Target","Model","WindSpeed","Responses","BelowRange",
        "NegativeSlopeBelow","PositiveExtensionBelow","BothBelow","MedianExtensionBelow",
        "logRMSE","WAPE"]).to_csv(folder/"RangeBySpeed.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    summarize(args.output, args.controls)
