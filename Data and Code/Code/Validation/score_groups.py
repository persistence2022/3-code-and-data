import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, factorial
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARMS = ['Coverage', 'Replication']
METRICS = ['logRMSE', 'WAPE']


def load(path):
    return pd.read_csv(path, float_precision='round_trip')


@lru_cache(None)
def bootstrap_counts(n):
    counts = np.array([np.bincount(x, minlength=n) for x in
                       combinations_with_replacement(range(n), n)], dtype=np.int64)
    assert len(counts) == comb(2*n-1, n) and np.all(counts.sum(1) == n)
    facts = np.array([factorial(i) for i in range(n+1)], dtype=np.int64)
    freq = factorial(n) // facts[counts].prod(axis=1)
    assert freq.sum() == n**n and np.all(freq > 0)
    assert np.array_equal(freq @ counts, np.full(n, n**n))
    return counts.astype(np.float64), freq


def percentiles(x, freq):
    v = x.ravel()
    assert v.size == freq.size and np.all(np.isfinite(v))
    order = np.argsort(v)
    cumul = np.cumsum(freq[order], dtype=np.int64)
    idx = np.searchsorted(cumul, (cumul[-1] * np.array([1, 39]) + 39) // 40, side='left')
    return v[order[idx]]


def differences(raw):
    sse, n, sae, damage = np.moveaxis(raw, -1, 0)
    rms = np.sqrt(sse.sum(-1) / n.sum(-1))
    wape = sae.sum(-1) / damage.sum(-1)
    return np.asarray([rms, wape])


def exact_pooled(raw, n_prod):
    a = np.column_stack([raw[0, :, :, 0].T, raw[1, :, :, 0].T,
                         raw[0, 0, :, 1], raw[0, 0, :, 3],
                         (raw[0, :, :, 2]-raw[1, :, :, 2]).mean(0)])
    reps = raw.shape[1]
    p, wp = bootstrap_counts(n_prod)
    f, wf = bootstrap_counts(len(a)-n_prod)
    weights = np.multiply.outer(wp, wf).ravel()
    assert weights.size == 3063060 and int(weights.sum()) == 9**9 * 5**5
    left, right = p @ a[:n_prod], f @ a[n_prod:]
    result = np.empty((6, len(p), len(f)), dtype=np.float64)
    for start in range(0, len(p), 128):
        r = slice(start, start+128)
        prod = left[r, None, :]
        fault = right[None, :, :]
        both = prod + fault
        sample_n = both[..., -3, None]
        damage = both[..., -2]
        rm = sum(np.sqrt(both[..., j:j+reps]/sample_n) for j in (0, reps))
        denominator = sample_n * rm
        for j, layer in enumerate((both, prod, fault)):
            dsse = layer[..., :reps] - layer[..., reps:2*reps]
            term = np.divide(dsse, denominator, out=np.zeros_like(denominator),
                             where=denominator > 0)
            result[2*j, r, :] = term.mean(axis=-1)
            result[2*j+1, r, :] = layer[..., -1]/damage
    assert np.max(abs(result[:2]-result[2:4]-result[4:])) < 1.e-11
    return np.array([percentiles(t, weights) for t in result])


def exact_subset(raw):
    units = raw.shape[2]
    w, mult = bootstrap_counts(units)
    results = []
    for i in (0, 1):
        a = (raw[:, :, :, 2*i] @ w.T) / (raw[:, :, :, 2*i+1] @ w.T)
        if i == 0:
            a = np.sqrt(a)
        results.append(percentiles((a[0]-a[1]).mean(axis=0), mult))
    return results


def read_design(out, design, groups):
    plan = load(out / (design+'_schedule.csv'))
    frames = plan[['Job', 'Part', 'Fold', 'Budget', 'Rep', 'Arm']].drop_duplicates()
    assert len(frames) == frames.Job.nunique()
    d = load(out / (design+'_scores.csv')).merge(frames, on='Job', validate='many_to_one')
    d = d.merge(groups, on='ConditionID', validate='many_to_one')
    fold = load(out / (design+'_folds.csv'))
    d = d.merge(fold[['Part','ConditionID','Fold']], on=['Part','ConditionID'], how='left',
                validate='many_to_one', suffixes=('', 'Test'))
    assert (d.Fold == d.FoldTest).all()
    return d


def save(out, name, data, header):
    df = pd.DataFrame(data, columns=header.split())
    df.to_csv(out / (name+'.csv'), index=False, float_format='%.13g', encoding='utf-8-sig')


def score(out):
    groups = load(ROOT / 'Results/SourceGroups/SourceGroups.csv')
    g = groups[~groups.ConditionID.str.startswith('DLC64')][['ConditionID','SourceGroup']].copy()
    g = g.sort_values('ConditionID').reset_index(drop=True)
    prod = sorted(g.loc[g.ConditionID.str.startswith('DLC12'), 'SourceGroup'].unique())
    faults = sorted(set(g.SourceGroup)-set(prod))
    assert len(prod) == 9 and len(faults) == 5 and len(g) == 47
    group_order = prod+faults
    scope = {'All47': np.ones(len(g), dtype=bool),
             'Normal27': g.ConditionID.str.startswith('DLC12').to_numpy(),
             'Fault20': g.ConditionID.str.startswith('DLC24').to_numpy()}
    for dlc in ['DLC24A','DLC24B','DLC24C']:
        scope[dlc] = g.ConditionID.str.startswith(dlc).to_numpy()
    totals, contributions, omissions, regimes, pairs = [], [], [], [], []
    fixed = {}
    for design in ['archive','group','loo']:
        d = read_design(out, design, g)
        for (part, target, budget), sub in d.groupby(['Part','Target','Budget'], sort=True):
            key = [design, part, target, budget]
            reps = 20 if budget == 72 else 10
            ix = pd.MultiIndex.from_product([ARMS, range(1,reps+1), list(g.ConditionID)])
            detail = sub.set_index(['Arm','Rep','ConditionID'])[['SSE','N','SAE','Damage']]
            assert detail.index.is_unique and len(detail) == len(ix)
            raw = detail.reindex(ix).to_numpy().reshape(2, reps, 47, 4)
            assert np.isfinite(raw).all()
            assert (raw[...,1] == (252 if target == 'My' else 126)).all()
            assert (raw[...,3] > 0).all()
            fixed.setdefault(target, raw[0,0,:,3])
            assert np.allclose(raw[...,3], fixed[target][None,None,:], rtol=1.e-10, atol=0)
            def collect(mask, units):
                return np.stack([raw[:, :, mask & (g.SourceGroup.to_numpy()==u), :].sum(axis=2)
                                 for u in units], axis=2)
            full = collect(scope['All47'], group_order)
            ci = exact_pooled(full, 9)
            metrics = differences(raw)
            denom = raw[0,:,:,1].sum(1) * metrics[0].sum(axis=0)
            actual = raw[0,:,:,3].sum(1)
            dsse, dsae = raw[0,:,:,0]-raw[1,:,:,0], raw[0,:,:,2]-raw[1,:,:,2]
            aggregate = np.zeros((2, reps))
            for r, (regime, mask) in enumerate([('Production', scope['Normal27']),
                                                 ('Fault', scope['Fault20'])]):
                terms = (np.divide(dsse[:,mask].sum(1), denom, out=np.zeros(reps), where=denom>0),
                         dsae[:,mask].sum(1)/actual)
                for k, val in enumerate(terms):
                    aggregate[k] += val
                    regimes.append(key+[regime,METRICS[k],reps,val.mean(),*ci[2+2*r+k]])
                    for ix0, v in enumerate(val,1):
                        pairs.append(key+[ix0,regime,METRICS[k],v])
            np.testing.assert_allclose(aggregate, metrics[:,0]-metrics[:,1], atol=1.e-11, rtol=0)
            for j, row in g.iterrows():
                contributions.append(key+[row.ConditionID,row.SourceGroup,
                                          dsse[:,j].mean()/raw[0,0,:,1].sum(),
                                          dsae[:,j].mean()/actual[0]])
            for unit in group_order:
                use = g.SourceGroup.to_numpy()!=unit
                r = differences(raw[:,:,use,:])
                omissions.append(key+[unit,*(r[:,0]-r[:,1]).mean(1)])
            for name, mask in scope.items():
                if name=='All47':
                    interval = ci[:2]
                else:
                    interval = exact_subset(collect(mask, prod if name=='Normal27' else faults))
                for k, values in enumerate(differences(raw[:,:,mask,:])):
                    delta = values[0]-values[1]
                    totals.append(key+[name,METRICS[k],reps,*values.mean(1),delta.mean(),
                                      *interval[k],int((delta<0).sum())])
            print('Paired distribution:', *key, flush=True)
    assert list(map(len,[totals,contributions,omissions,regimes,pairs])) == [240,940,280,80,1200]
    head = 'design partition component budget '
    save(out,'block_results',totals,head+'scope metric pairs coverage replication delta p025 p975 lower_count')
    save(out,'block_contributions',contributions,head+'condition group delta_logMSE_contribution delta_WAPE_contribution')
    save(out,'block_omissions',omissions,head+'omitted delta_logRMSE delta_WAPE')
    save(out,'regime_contributions',regimes,head+'regime metric pairs contribution p025 p975')
    save(out,'regime_pairs',pairs,head+'pair regime metric contribution')


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    assert ROOT != out and ROOT not in out.parents
    score(out)
