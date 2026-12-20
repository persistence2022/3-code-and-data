from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def identify_groups(root):
    t = pd.read_csv(root / 'Derived/HistoryIndex.csv')
    t = t[t.SourceSuffix.notna()].copy()
    t['Speed'] = t.ConditionID.str.rsplit('|u', n=1).str[1].astype(int)
    sets = t.groupby('ConditionID').SourceSuffix.apply(lambda s: tuple(sorted(s.astype(int))))
    groups = sorted(sets.unique())
    if (len(t) != 336 or len(sets) != 56 or len(groups) != 17 or
            len(set().union(*groups)) != 102 or any(len(set(x)) != 6 for x in groups) or
            t.groupby('SourceSuffix').Speed.nunique().max() != 1):
        raise ValueError('Check the source suffixes and wind speeds.')
    out = t[['ConditionID', 'Speed']].drop_duplicates()
    out['SourceGroup'] = out.ConditionID.map(sets).map({v: i + 1 for i, v in enumerate(groups)})
    out['SourceSuffixes'] = out.ConditionID.map(sets).map(lambda g: ' '.join(str(x) for x in g))
    return out.sort_values(['SourceGroup', 'ConditionID'])


def condition_scores(root, groups):
    base = root / 'Results/Allocation/condition_metrics'
    cols = ['Target', 'Partition', 'Budget', 'Method', 'Repetition', 'Arm', 'ConditionID',
            'N', 'SSE', 'SAE', 'Damage']
    data = pd.concat([pd.read_csv(p, usecols=cols, float_precision='round_trip')
                      for p in sorted(base.glob('*.csv'))], ignore_index=True)
    if (len(data) != 67200 or data.duplicated(cols[:7]).any() or
            not data.groupby(cols[:6]).ConditionID.nunique().eq(56).all() or
            not (data.N == data.Target.map({'My': 252, 'Mz': 126})).all()):
        raise ValueError('Incomplete paired condition scores.')
    return data.merge(groups[['ConditionID', 'SourceGroup']], on='ConditionID', validate='many_to_one')


def score(data, omit):
    keys = ['Target', 'Partition', 'Budget', 'Method']
    retained = data.loc[data.SourceGroup != omit]
    pooled = retained.groupby(keys + ['Repetition', 'Arm'])[['N', 'SSE', 'SAE', 'Damage']].sum()
    pooled['LogRMSE'] = np.sqrt(pooled.SSE / pooled.N)
    pooled['WAPE'] = pooled.SAE / pooled.Damage
    errors = pooled[['LogRMSE', 'WAPE']]
    dif = errors.xs('Coverage', level='Arm') - errors.xs('Replication', level='Arm')
    if dif.isna().any().any():
        raise ValueError('Unpaired design errors.')
    result = dif.groupby(level=keys).mean().reset_index()
    result['OmittedGroup'] = omit
    result['ConditionsScored'] = retained.ConditionID.nunique()
    result['AllocationPairs'] = np.where(result.Budget == 72, 20, 10)
    return result


def assess(root, dest):
    groups = identify_groups(root)
    data = condition_scores(root, groups)
    all_scores = score(data, 0)
    keys = ['Target', 'Partition', 'Budget', 'Method']
    source = pd.read_csv(root / 'Results/Allocation/Paired_Summary.csv', float_precision='round_trip')
    source = source.loc[(source.Scale == 'Damage') & (source.Scope == 'ArchiveCase')]
    ref = source.pivot(index=keys, columns='Metric', values='MeanDelta')
    for metric in ('LogRMSE', 'WAPE'):
        difference = all_scores.set_index(keys)[metric] - ref[metric]
        if len(difference) != 40 or not (difference.abs() < 1e-11).all():
            raise ValueError(f'Pooled paired comparison differs for {metric}.')
    scores = pd.concat([score(data, x) for x in sorted(groups.SourceGroup.unique())], ignore_index=True)
    if len(scores) != 680 or not np.isfinite(scores[['LogRMSE', 'WAPE']].values).all():
        raise ValueError('Incomplete source-group sensitivity results.')
    summary = all_scores.rename(columns={'LogRMSE': 'AllLogRMSE', 'WAPE': 'AllWAPE'}).drop(columns=['OmittedGroup', 'ConditionsScored'])
    for metric in ('LogRMSE', 'WAPE'):
        t = scores.groupby(keys)[metric].agg(['min', 'max', lambda x: int((x < 0).sum())])
        t.columns = [metric + p for p in ('Min', 'Max', 'CoverageWins')]
        summary = summary.merge(t.reset_index(), on=keys, validate='one_to_one')
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError('Use an output directory outside the data package.')
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in [('SourceGroups', groups), ('OmissionScores', scores), ('PairedMeans', summary)]:
        table.to_csv(dest / (name + '.csv'), index=False, lineterminator='\n', float_format='%.17g')
    print(f'Scored {len(scores)} paired comparisons after omitting one source group at a time.')
    for metric in ('LogRMSE', 'WAPE'):
        print(metric, (scores[metric] < 0).sum(), scores[metric].min(), scores[metric].max())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Omit each group of conditions sharing the same six realization suffixes from the score.')
    p.add_argument('--package', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assess(args.package, args.output)
