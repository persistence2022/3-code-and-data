from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def save(frame, name):
    frame.to_csv(out / (name + ".csv"), index=False, float_format="%.15g")

def load_pairs():
    rows = pd.read_csv(data / "Derived/Spectra/AnalysisRows.csv", float_precision="round_trip")
    a = rows.loc[rows.Target == "Mz"].copy()
    groups = pd.read_csv(data / "Results/SourceGroups/SourceGroups.csv")[["ConditionID", "SourceGroup"]]
    a = a.merge(groups, on="ConditionID", validate="m:1", how="left")
    assert len(a) == 7056 and a.SourceGroup.notna().all()
    assert (a[["Damage", "MomentRate3", "MomentRate5"]] > 0).all().all()
    assert a.CaseID.nunique() == 336 and a.ConditionID.nunique() == 56
    assert a.SourceGroup.nunique() == 17 and a.StationIndex.nunique() == 7
    a["Family"] = a.Member.map({"Brace":"DB", "Horizontal":"CB", "Tower":"TC"})
    keys = ["CaseID", "StationIndex"]
    assert not a.duplicated(keys + ["Family"]).any()
    fields = ["CaseID", "ConditionID", "SourceGroup", "DLC", "WindSpeed", "InflowAngle", "StationIndex", "Height"]
    q = a[fields + ["MomentRate3", "MomentRate5", "Duration"]].drop_duplicates()
    assert len(q) == 2352 and not q.duplicated(keys).any()
    q["X"] = np.log10(q.MomentRate5 / q.MomentRate3)
    q["L3"] = np.log10(q.MomentRate3)
    a["Y"] = np.log10(a.Damage)
    y = a.pivot(index=keys, columns="Family", values="Y").reset_index()
    q = q.merge(y, on=keys, validate="1:1").sort_values(["SourceGroup", "ConditionID", "StationIndex", "CaseID"]).reset_index(drop=True)
    assert q[["DB", "CB", "TC"]].notna().all().all()
    cells = q.groupby(["ConditionID", "StationIndex"])
    assert cells.ngroups == 392 and (cells.size() == 6).all()
    assert (cells.SourceGroup.nunique() == 1).all() and (cells.Duration.nunique() == 1).all()
    for col in ["X", "DB", "CB", "TC", "L3"]:
        q[col + "_c"] = q[col] - cells[col].transform("mean")
    for pair in pairs:
        left, right = pair.split("_")
        q[pair + "_c"] = q[left + "_c"] - q[right + "_c"]
    np.testing.assert_allclose(q.CB_DB_c + q.TC_CB_c, q.TC_DB_c, atol=1e-13, rtol=0)
    save(q[fields+["X", "DB", "CB", "TC", "X_c", "DB_c", "CB_c", "TC_c", "CB_DB_c", "TC_DB_c", "TC_CB_c", "L3_c"]], "paired_torsion")
    return a, q

def estimate(q, pair, scope, level, boot):
    x = q.X_c.to_numpy()
    y = q[pair + "_c"].to_numpy()
    assert x@x > 0 and y@y > 0
    beta = (x@y)/(x@x)
    corr = (x@y)/np.sqrt((x@x)*(y@y))
    row = dict(Pair=pair, Scope=scope, Level=level, N=len(x), Slope=beta, Lower=np.nan, Upper=np.nan, Correlation=corr, SD_X=x.std(ddof=1), SD_Y=y.std(ddof=1), MinOmit=np.nan, MaxOmit=np.nan)
    if scope == "All":
        parts = pd.DataFrame(dict(g=q.SourceGroup.to_numpy(), xx=x*x, xy=x*y)).groupby("g",sort=True).sum()
        assert len(parts) == 17 and (parts.xx > 0).all()
        bs = (boot@parts.xy.to_numpy())/(boot@parts.xx.to_numpy())
        omission = (parts.xy.sum()-parts.xy)/(parts.xx.sum()-parts.xx)
        row["Lower"], row["Upper"] = np.quantile(bs, [.025, .975])
        row["MinOmit"], row["MaxOmit"] = omission.min(), omission.max()
    return row

def coefficients(q):
    boot = np.random.default_rng(429736).multinomial(17, np.full(17,1/17), size=100000)
    results = []
    for pair in pairs:
        results.append(estimate(q, pair, "All", "All", boot))
        for scope, column in [("Station", "StationIndex"), ("DLC", "DLC"), ("SourceGroup", "SourceGroup")]:
            for name, block in q.groupby(column, sort=True):
                results.append(estimate(block, pair, scope, name, boot))
    slopes = pd.DataFrame(results)
    save(slopes, "slope_summary")

def errors(a):
    keys = ["LocationID", "CaseID"]
    p = pd.read_csv(data / "Results/Validation/moment_predictions_Source17.csv", float_precision="round_trip")
    p = p.loc[p.Target == "Mz"]
    assert len(p) == len(a)
    p = p.merge(a[keys + ["SourceGroup", "Family", "Damage", "Y"]], on=keys+["SourceGroup"], validate="1:1")
    assert len(p) == 7056 and (p.OuterFold == p.SourceGroup).all()
    np.testing.assert_allclose(p.LogDamage, p.Y, atol=1e-12, rtol=0)
    scores = []
    for name, b in p.groupby("Family", sort=True):
        for model in ["RD", "RD5", "R3", "R5", "R35", "R3H", "R5H", "R35H"]:
            err = b[model]-b.Y
            wape = np.abs(10**b[model]-b.Damage).sum()/b.Damage.sum()
            scores.append(dict(Family=name, Model=model, N=len(b), logRMSE=np.sqrt(np.mean(err**2)), WAPE=wape))
    save(pd.DataFrame(scores), "family_scores")

def main():
    a, q = load_pairs()
    coefficients(q)
    errors(a)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data, out = args.data, args.out
    out.mkdir(exist_ok=True, parents=True)
    pairs = ["CB_DB", "TC_DB", "TC_CB"]
    main()
