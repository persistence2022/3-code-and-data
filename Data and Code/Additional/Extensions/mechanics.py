import argparse
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GOAL = .95
TOL = 1e-10
FILES = ("DLC12(2).mat", "DLC24(2).mat", "DLC64(2).mat")
COLUMNS = {6*h+j for h in range(1, 8) for j in (3, 4)}


def require(condition, info):
    if not condition:
        raise ValueError(info)


def mat_tables(path, history):
    names = []
    with path.open("rb") as f:
        hdr = f.read(128)
        require(hdr.startswith(b"MATLAB 5.0") and hdr[-2:] == b"IM", path)
        while True:
            ty, nb = struct.unpack("<II", f.read(8))
            require(ty == 15, path)
            if nb > 10000:
                break
            s = zlib.decompress(f.read(nb))
            name = s[32:32+struct.unpack_from("<I", s, 28)[0]].decode("ascii")
            names.append(name)
        expect = history.loc[history.SourceFile == path.name]
        require(len(names) == len(set(names)) == len(expect) and set(names) == set(expect.index), path)
        obj, data = zlib.decompressobj(), b""
        for name in names:
            row = history.loc[name]
            size = int(row.NumSamples)
            target = 55*(size*8+56)+120000
            while len(data) < target and nb:
                buf = f.read(min(2000000, nb))
                require(buf, "Truncated MAT")
                nb -= len(buf)
                data += obj.decompress(buf)
            prefix = struct.pack("<12I", 14, 8*size+48, 6, 8, 6, 0, 5, 8, size, 1, 1, 0)
            j = data.index(prefix)
            columns = []
            for column in range(1, 56):
                tag, length = struct.unpack_from("<II", data, j)
                require(tag == 14, (name, column))
                if column in COLUMNS or column == 1:
                    require(data[j:j+48] == prefix, (name, column, "matrix header"))
                    require(struct.unpack_from("<II", data, j+48) == (9, size*8), (name, column))
                    values = np.frombuffer(data, "<d", size, j+56)
                    require(np.all(np.isfinite(values)), (name, column))
                    if column == 1:
                        require(abs(values[-1]-values[0]-float(row.Duration_s)) < 1e-6, (name, "time"))
                    else:
                        columns.append(values)
                j += 8+length
            data = data[j:]
            yield row.CaseID, columns
        require(nb == 0 and obj.eof, "Incomplete compressed object")


def rain(v):
    x = v[np.r_[True, np.diff(v) != 0]]
    p = x[np.r_[True, np.diff(np.sign(np.diff(x))) != 0, True]]
    stack, cycles = [], []
    for val in p.tolist():
        stack.append(val)
        while len(stack) > 2:
            a, b, c = stack[-3:]
            previous = abs(a-b)
            if abs(c-b) < previous:
                break
            if len(stack) == 3:
                cycles.append((.5, previous, (a+b)*.5))
                del stack[:1]
            else:
                cycles.append((1., previous, (a+b)*.5))
                del stack[-3:-1]
    for a, b in zip(stack, stack[1:]):
        if a != b:
            cycles.append((.5, abs(a-b), (a+b)*.5))
    return np.array(cycles)


def cutoff(n, law):
    c = np.cumsum(n*law)
    j = np.searchsorted(c, GOAL*c[-1])
    k = n.copy()
    k[j+1:] = 0.
    k[j] -= (c[j]-GOAL*c[-1])/law[j]
    require(-TOL < k[j] <= n[j]+TOL and abs(k@law/(n@law)-GOAL) < TOL, "invalid split")
    k[j] = np.clip(k[j], 0., n[j])
    return k, j


def damage(x):
    return np.minimum(x**3, x**5)


def top_count(n, number):
    return np.clip(number-(n.cumsum()-n), 0, n)


def frozen(n, r, selected, edge, y):
    total = n@y
    h = selected@y/total
    whole = np.where(selected > 0, n, 0.)@y/total
    mask = r == r[edge]
    tied = int(mask.sum() > 1)
    low = high = h
    if tied:
        above = r > r[edge]
        left = selected[mask].sum()
        base = n[above]@y[above]
        w, v = n[mask], y[mask]
        order = np.argsort(v, kind="stable")
        low, high = [(base+top_count(w[o], left)@v[o])/total for o in (order, order[::-1])]
        require(low-TOL <= h <= high+TOL, "tie envelope")
    return h, whole, low, high, tied


def fixed_cap(n, r, eff, k2, j2):
    x = 2*eff/eff.max()
    y = damage(x)
    h, whole, lo, hi, tied = frozen(n, r, k2, j2, y)
    order = np.argsort(-x, kind="stable")
    w, v = n[order], y[order]
    best = top_count(w, k2.sum())@v/(w@v)
    require(best >= h-TOL, "sorting cannot worsen captured share")
    kg, _ = cutoff(w, v)
    replay = kg@v/(w@v)
    return dict(fD2_raw=k2.sum()/n.sum(), fD2_new=kg.sum()/n.sum(),
                H_frozen=h, H_roundup=whole, H_tiemin=lo, H_tiemax=hi, boundary_tie=tied,
                H_reorder_same_count=best, H_new=replay)


def summarize(table, keys, values, out):
    rows = []
    for group, frame in table.groupby(keys, sort=True):
        for col in values:
            g = frame[col]
            line = dict(zip(keys, group))
            line.update(metric=col, spectra=len(g), below95=int((g < .95-TOL).sum()),
                        below94=int((g < .94-TOL).sum()), minimum=g.min(),
                        p01=g.quantile(.01), p05=g.quantile(.05), median=g.median(),
                        p95=g.quantile(.95), maximum=g.max())
            if col == "H_frozen":
                line.update(num_boundary_tie=int(frame.boundary_tie.sum()),
                            num_sensitive=int((frame.H_tiemax-frame.H_tiemin > TOL).sum()),
                            num_changed_pass=int(((frame.H_tiemin < .95-TOL) &
                                                  (frame.H_tiemax >= .95-TOL)).sum()),
                            median_fD2_raw=frame.fD2_raw.median(),
                            median_fD2_new=frame.fD2_new.median(),
                            median_diff_fD2=(frame.fD2_new-frame.fD2_raw).median())
            if col != "H_new":
                line.update(worst_case=frame.loc[g.idxmin(), "case"],
                            worst_station=frame.loc[g.idxmin(), "station"])
            rows.append(line)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.16g")


def two_cycle(out):
    v = np.array([.75, -.195, .195, -.25, .75])
    cycles = rain(v)
    n, r, m = cycles[np.argsort(-cycles[:, 1], kind="stable")].T
    require(np.allclose([n.sum(), n[r == 1].sum()], [2., 1.]), "Unexpected cycle counts")
    require(np.allclose(r, [1, 1, .39]) and np.allclose(m, [.25, .25, 0]), "Turning points")
    upper = 80/21
    rho = .05

    def corrected(a):
        return a*r/(1-np.maximum(0., rho*a*m))

    rows = []
    for a in (upper, .75*upper):
        paths = [("fixed_effective_shape", corrected(upper)*(a/upper)),
                 ("nominal_and_mean", corrected(a))]
        for mode, x in paths:
            d = damage(x)
            require(min(x) > 1, "Expected upper branch")
            share = (n[r == 1] @ d[r == 1]) / (n @ d)
            need, _ = cutoff(n, d)
            rows.append([mode, a, x[0], x[-1], share, need.sum()/n.sum()])
    frame = pd.DataFrame(rows, columns=["path", "nominal_scale", "effective_large",
                                         "effective_small", "share_one_large_cycle",
                                         "required_fraction"])
    frame.to_csv(out/"two_cycle.csv", index=False, float_format="%.16g")


def scale_path(key, cycles):
    n, raw_range, m = cycles.T
    peak = raw_range.max()
    r = raw_range/peak
    for rho in (.05, -.05):
        q = np.maximum(0., rho*m/peak)
        for cap in (2., 4.):
            a = cap/np.max(r+cap*q)
            require(np.max(a*q) < 1., "Singular mean correction")
            x = a*r/(1-a*q)
            require(abs(x.max()-cap) < TOL, "Effective maximum")
            order = np.argsort(-x, kind="stable")
            k0, j0 = cutoff(n[order], damage(x[order]))
            kfull = k0.copy()
            kfull[j0] = n[order[j0]]
            y = .75*a*r/(1-.75*a*q)
            d = damage(y)
            fraction = (k0 @ d[order])/(n @ d)
            full = (kfull @ d[order])/(n @ d)
            lower_order = np.argsort(-y, kind="stable")
            k1, _ = cutoff(n[lower_order], d[lower_order])
            yield [*key, rho, cap, np.max(a*q), k0.sum()/n.sum(), k1.sum()/n.sum(),
                   fraction, full]


def save_paths(rows, out, details):
    frame = pd.DataFrame(rows, columns=["case", "station", "component", "rho", "cap",
                                         "max_tensile_ratio", "f_upper", "f_lower",
                                         "share_frozen", "share_rounded"])
    require(len(frame) == 4704*4, "Incomplete load paths")
    frame["below95"] = frame.share_frozen < GOAL-TOL
    frame["below94"] = frame.share_frozen < .94-TOL
    frame["more_cycles"] = frame.f_lower > frame.f_upper+TOL
    frame["rounded_below95"] = frame.share_rounded < GOAL-TOL
    grouped = frame.groupby(["component", "rho", "cap"])
    tab = grouped.agg(spectra=("case", "size"), below95=("below95", "sum"),
                      below94=("below94", "sum"), more_cycles=("more_cycles", "sum"),
                      rounded_below95=("rounded_below95", "sum"),
                      minimum=("share_frozen", "min"), median=("share_frozen", "median"),
                      bmax=("max_tensile_ratio", "max"))
    tab.to_csv(out/"scale_path_summary.csv", float_format="%.16g")
    if details:
        frame.to_csv(out/"scale_path.csv", index=False, float_format="%.16g")


def retention(base, out):
    require(base.groupby(["case", "component"]).station.nunique().eq(7).all(), "Stations")
    peaks = pd.DataFrame()
    rows = []
    for weight in ("f3", "fD2"):
        by_run = base.groupby(["case", "component"])[weight].max().unstack()
        require(by_run.shape == (336, 2) and by_run.notna().all().all(), "Run coverage")
        both = by_run.max(axis=1)
        for target in ("My", "Mz"):
            z = base.loc[base.component == target, weight]
            v = by_run[target]
            peaks[weight + "_" + target] = v
            rows.append([target, weight, z.median(), z.mean(), z.quantile(.9), z.max(),
                         (z <= .05).sum(), (z <= .10).sum(), (v <= .05).sum(),
                         (v <= .10).sum(), v.median(), v.quantile(.9),
                         (both <= .05).sum(), (both <= .10).sum(), both.median(),
                         both.quantile(.9)])
        peaks[weight + "_Both"] = both
    cols = ["Target", "Weight", "Median", "Mean", "P90", "Maximum", "Passes5PerSpectrum",
            "Passes10PerSpectrum", "Passes5All7", "Passes10All7", "MedianMax7", "P90Max7",
            "Passes5All14", "Passes10All14", "MedianMax14", "P90Max14"]
    pd.DataFrame(rows, columns=cols).to_csv(out/"retention.csv", index=False, float_format="%.16g")
    peaks.to_csv(out/"largest_fraction_by_run.csv", index_label="CaseID", float_format="%.16g")


def run(data, out, details):
    require(data.is_dir(), data)
    out.mkdir(parents=True, exist_ok=True)
    two_cycle(out)
    paths = []
    hv = data/"Derived/HistoryIndex.csv"
    iv = data/"Derived/Spectra/Independent_CycleBinary_Index.csv"
    cv = data/"Derived/Spectra/Cycles_Count_Range_float64le.bin"
    rv = data/"Additional/Retention/retention_by_spectrum.csv"
    history = pd.read_csv(hv).set_index("CaseName")
    idx = pd.read_csv(iv)
    raw = np.fromfile(cv, dtype="<f8").reshape(-1, 2)
    match = {(w.CaseID, w.StationIndex, w.LoadComponent):w for w in idx.itertuples()}
    ref = pd.read_csv(rv)
    cuts = {(w.CaseID, w.Station, w.Target):w for w in ref[ref.goal == GOAL].itertuples()}
    require(match.keys() == cuts.keys() and len(match) == 4704, "Spectrum indexes")
    require(len(raw) == idx.NumberPairs.sum() == 4345689, "Cycle count")
    require(np.array_equal(idx.OffsetPairs.to_numpy(), idx.NumberPairs.cumsum()-idx.NumberPairs), "Offsets")
    seen = set()
    baseline, bounded, unbounded = [], [], []
    pairs = 0
    max_diff = 0.
    for filename in FILES:
        for caseid, cols in mat_tables(data/"Raw"/filename, history):
            for j, v in enumerate(cols):
                comp, station = ("Mz" if j % 2 else "My"), 1+j//2
                key = caseid, station, comp
                require(key not in seen, key)
                seen.add(key)
                w = match[key]
                cycles = rain(v)
                q = raw[w.OffsetPairs:w.OffsetPairs+w.NumberPairs]
                require(np.array_equal(cycles[:, :2], q), key)
                paths.extend(scale_path(key, cycles))
                pairs += len(q)
                n, r, m = cycles[np.argsort(-cycles[:, 1], kind="stable")].T
                peak, mabs, N = r.max(), np.abs(m).max(), n.sum()
                require(r.min() > 0 and mabs > 0, key)
                r, u = r/peak, m/mabs
                k3, j3 = cutoff(n, r**3)
                k2, j2 = cutoff(n, damage(2*r))
                fg = k3.sum()/N
                f2 = k2.sum()/N
                refrow = cuts[key]
                require(N == refrow.count, key)
                max_diff = max(max_diff, abs(fg-refrow.f3), abs(f2-refrow.fD_2))
                require(max_diff < TOL, key)
                meta = dict(case=caseid, station=station, component=comp, N=N)
                baseline.append(dict(**meta, f3=fg, fD2=f2, peak=peak, max_abs_mean=mabs))
                for b in (.1, -.1, .2, -.2):
                    ratio = np.maximum(0., b*u)
                    eff = r/(1-ratio)
                    result = fixed_cap(n, r, eff, k2, j2)
                    bounded.append(dict(**meta, mode="prescribed_b", parameter=b,
                                        max_tensile_ratio=ratio.max(), **result))
                    order = np.argsort(-eff, kind="stable")
                    fg3 = cutoff(n[order], eff[order]**3)[0].sum()/N
                    for a in (1.6, 2., 4., 8., 16.):
                        y = damage(a*eff)
                        h, whole, low, high, tied = frozen(n, r, k3, j3, y)
                        unbounded.append(dict(**meta, b=b, a=a, f3_raw=fg, f3_new=fg3,
                                              H_frozen3=h, H_roundup3=whole, H_tiemin3=low,
                                              H_tiemax3=high, boundary_tie3=tied))
                for rho in (.05, -.05):
                    scaled = np.maximum(0., rho*m/peak)
                    a_star = 2/np.max(r+2*scaled)
                    ratio = a_star*scaled
                    require(ratio.max() < 1, "Goodman singularity")
                    x = a_star*r/(1-ratio)
                    require(abs(x.max()-2) < TOL, "coupled cap")
                    result = fixed_cap(n, r, x, k2, j2)
                    bounded.append(dict(**meta, mode="coupled_rho", parameter=rho,
                                        max_tensile_ratio=ratio.max(), **result))
    require(seen == match.keys() and pairs == len(raw), "Archive coverage")
    base, cap, scale = map(pd.DataFrame, (baseline, bounded, unbounded))
    require(len(cap) == 4704*6 and len(scale) == 4704*20, "Scenario coverage")
    require(np.abs(cap.H_new-GOAL).max() < TOL, "Recalculated prefix")
    retention(base, out)
    save_paths(paths, out, details)
    if details:
        for df, name in ((base, "baseline"), (cap, "fixed_peak"), (scale, "frozen_f3")):
            df.to_csv(out/(name+"_spectra.csv"), index=False, float_format="%.16g")
    summarize(cap, ["mode", "parameter", "component"],
              ["H_frozen", "H_roundup", "H_tiemin", "H_tiemax", "H_reorder_same_count", "H_new"],
              out/"fixed_peak_summary.csv")
    summarize(scale, ["b", "a", "component"],
              ["H_frozen3", "H_roundup3", "H_tiemin3", "H_tiemax3"], out/"frozen_f3_summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Rainflow retention under proportional and coupled loading")
    p.add_argument("--data", type=Path, default=HERE.parents[1])
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--details", action="store_true")
    args = p.parse_args()
    run(args.data.resolve(), args.out.resolve(), args.details)
