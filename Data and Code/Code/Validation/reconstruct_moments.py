from pathlib import Path
import os
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'Results'
NAMES = ['R3', 'R5', 'R35', 'R3H', 'R5H', 'R35H', 'RD', 'RD5']
FEATURES = [[0], [1], [0, 1], [0, 2], [1, 2], [0, 1, 2], [0], [1]]
FOLDS = {'P1': 5, 'P2': 5, 'Speed': 12, 'Source17': 17}


def read_table(path):
    return pd.read_csv(path, float_precision='round_trip')


def input_rows():
    records = read_table(ROOT / 'Derived/Spectra/AnalysisRows.csv')
    cuts = read_table(DATA / 'CycleContributions/CycleContributions.csv')
    groups = read_table(DATA / 'SourceGroups/SourceGroups.csv')
    x = records.merge(cuts.rename(columns={'LoadComponent': 'Target'}),
                      on=['CaseID', 'StationIndex', 'Target'], validate='many_to_one')
    x = x.merge(groups, on='ConditionID', validate='many_to_one')
    assert len(x) == 21168
    np.testing.assert_allclose(x.Upper05 + x.Rest95, x.P3, rtol=1.e-10, atol=0)
    for order in [3, 5]:
        rate = x.CycleRate * x.PeakToPeak ** order * x[f'P{order}']
        np.testing.assert_allclose(rate, x[f'MomentRate{order}'], rtol=1.e-10, atol=0)
        x[f'log{order}'] = np.log10(rate)
    x['logshare'] = np.log10(x.Upper05 / (x.Upper05 + x.Rest95))
    x['observed'] = np.log10(x.Damage.values / x.Duration.values)
    return x


def slope(x, y, model):
    if model in ('RD', 'RD5'):
        return np.ones(1)
    if x.shape[1] == 1:
        a = x[:, 0]
        return np.array([(y @ a) / (a @ a)])
    q, r = np.linalg.qr(x, mode='reduced')
    return np.linalg.solve(r, q.T @ y)


def fit_channel(group):
    x = group[['log3', 'log5', 'logshare']].to_numpy()
    y = group.observed.to_numpy()
    folds = group.OuterFold.to_numpy()
    dlc = pd.get_dummies(group.DLC, dtype=float).to_numpy()
    estimates = np.full((len(group), len(NAMES)), np.nan)
    for fold in np.unique(folds):
        train = folds != fold
        test = ~train
        c = dlc[train]
        sizes = c.sum(axis=0)
        assert sizes.min() > 0
        xm = (c.T @ x[train]) / sizes[:, None]
        ym = (c.T @ y[train]) / sizes
        x0 = x[train] - c @ xm
        y0 = y[train] - c @ ym
        tx = x[test] - dlc[test] @ xm
        ty = dlc[test] @ ym
        for i, cols in enumerate(FEATURES):
            beta = slope(x0[:, cols], y0, NAMES[i])
            estimates[test, i] = ty + tx[:, cols] @ beta
    estimates += np.log10(group.Duration.values[:, None])
    assert np.isfinite(estimates).all()
    return estimates


def centered_correlations(records, split):
    rows = []
    for (target, station), channels in records.groupby(['Target', 'StationIndex']):
        assert len(channels) == 336 * (6 if target == 'My' else 3)
        spectra = channels[['CaseID', 'DLC', 'OuterFold', 'log3', 'log5']].drop_duplicates()
        assert len(spectra) == spectra.CaseID.nunique() == 336
        for fold in sorted(spectra.OuterFold.unique()):
            tr = spectra.loc[spectra.OuterFold != fold]
            predictors = ['log3', 'log5']
            centered = tr[predictors] - tr.groupby('DLC')[predictors].transform('mean')
            rho = np.corrcoef(centered.to_numpy().T)[0, 1]
            assert np.isfinite(rho) and abs(rho) < 1
            rows.append([split, target, station, fold, len(tr), rho])
    assert len(rows) == 14 * FOLDS[split]
    return rows


def reconstruct(directory, export=False):
    x = input_rows()
    discrepancies, correlations = [], []
    for split, count in FOLDS.items():
        supplied = read_table(directory / f'moment_predictions_{split}.csv')
        keys = ['Target', 'CaseID', 'LocationID', 'ConditionID', 'SourceGroup']
        p = x.merge(supplied, on=keys, suffixes=('', '_fit'), validate='one_to_one')
        assert len(p) == len(x) and p.OuterFold.nunique() == count
        assert p.groupby('ConditionID').OuterFold.nunique().max() == 1
        if split in ('Source17', 'Speed'):
            assert p.groupby('SourceGroup').OuterFold.nunique().max() == 1
        if split == 'Speed':
            assert p.groupby('WindSpeed').OuterFold.nunique().max() == 1
        correlations.extend(centered_correlations(p, split))
        for (component, location), group in p.groupby(['Target', 'LocationID'], sort=False):
            assert len(group) == 336
            diffs = np.abs(fit_channel(group) - group[NAMES].to_numpy())
            for i, model in enumerate(NAMES):
                discrepancies.append([split, component, location, model, count,
                                      len(group), diffs[:, i].max()])
    columns = ['Validation', 'Component', 'Location', 'Model', 'Fits',
               'Predictions', 'MaximumAbsoluteDifference']
    table = pd.DataFrame(discrepancies, columns=columns)
    assert table.Fits.sum() == 19656 and table.Predictions.sum() == 677376
    largest = table.MaximumAbsoluteDifference.max()
    assert largest < 1.e-10
    if export:
        assert directory != ROOT and ROOT not in directory.parents
        cc = pd.DataFrame(correlations, columns=['validation', 'component', 'station', 'fold',
                                                 'training_runs', 'correlation'])
        assert len(cc) == 546
        cc.to_csv(directory / 'moment_training.csv', index=False, float_format='%.15g')
    print(f'{table.Fits.sum():,} fits and {table.Predictions.sum():,} predictions. '
          f'Maximum discrepancy {largest:.12g} decades.')


if __name__ == '__main__':
    path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DATA / 'Validation'
    reconstruct(path, export=path != ROOT and ROOT not in path.parents)
