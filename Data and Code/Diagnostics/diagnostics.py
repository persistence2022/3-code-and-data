from pathlib import Path
import sys
import numpy as np
import pandas as pd
import openpyxl

root=Path(__file__).resolve().parent
base=root.parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'Results'
out.mkdir(parents=True,exist_ok=True)
d, v = base/'Derived', base/'Results'/'Validation'
def save(frame, name):
    frame.to_csv(out/(name+'.csv'), index=False, encoding='utf-8-sig',float_format='%.12g')
keys = ['CaseID','Target','LocationID']
a = pd.read_csv(d/'Spectra/AnalysisRows.csv')
mp = pd.read_csv(d/'DamageCellMap.csv')
wb = openpyxl.load_workbook(d/'Damage_Labels.xlsx',data_only=True)
mp['D0'] = [wb[s][c].value for s,c in zip(mp.SourceSheet,mp.SourceCell)]
wb.close()
a = a.merge(mp[keys+['D0']],on=keys,validate='1:1')
assert len(a)==21168 and a.D0.min()>0
maxdev = abs(a.Damage/a.D0-1).max()
print('Cell audit',len(a),maxdev)
assert maxdev<1e-11

raw = np.fromfile(d/'Spectra/Cycles_Count_Range_float64le.bin',dtype='<f8').reshape(-1,2)
idx = pd.read_csv(d/'Spectra/Independent_CycleBinary_Index.csv')
assert idx.NumberPairs.sum()==len(raw)
stats = []
for r in idx.itertuples():
    sub = raw[r.OffsetPairs:r.OffsetPairs+r.NumberPairs]
    n,x = sub[np.argsort(-sub[:,1])].T
    upper = np.minimum(n,np.maximum(0,.05*n.sum()-(n.cumsum()-n)))
    stats.append([r.CaseID,r.LoadComponent,r.StationIndex,n@x**3,n@x**5,(upper@x**3)/(n@x**3)])
spec = pd.DataFrame(stats,columns=['CaseID','Target','StationIndex','sum3','sum5','share'])
assert len(spec)==4704
print('Top 5% median J3 fraction',spec.groupby('Target').share.median().to_dict())
a = a.merge(spec,on=['CaseID','Target','StationIndex'],validate='m:1')
sg = pd.read_csv(base/'Results/SourceGroups/SourceGroups.csv')
a = a.merge(sg[['ConditionID','SourceGroup']],on='ConditionID',validate='m:1')
assert len(a)==21168
for m in [3,5]:
    np.testing.assert_allclose(a['sum'+str(m)]/a.Duration,a['MomentRate'+str(m)],rtol=1e-10,atol=0)
    a['j'+str(m)] = np.log10(a['sum'+str(m)]/a.Duration)
a['h'] = np.log10(a.share)

mods = ['R3','R5','R35','R3H','R5H','R35H','RD','RD5']
features = [[0],[1],[0,1],[0,2],[1,2],[0,1,2],[0],[1]]
q = a[a.Target=='Mz'].sort_values(['LocationID','CaseID']).reset_index(drop=True)
nch, nr = 21,336
def mat(col):
    return q[col].to_numpy().reshape(nch,nr)
for col in ['CaseID','DLC','SourceGroup','Duration']:
    assert (mat(col)==mat(col)[0]).all()
X = np.stack([mat(c) for c in ['j3','j5','h']],axis=2)
D = mat('D0')
dt = np.log10(mat('Duration'))
Y = np.log10(D)-dt
G = mat('SourceGroup')[0]
groups = np.unique(G)
dlc = mat('DLC')[0]
family = mat('Member')[:,0]
fam = ['Brace','Horizontal','Tower']
assert len(groups)==17
def fit(test):
    xx,yy = X.copy(),Y.copy()
    for label in np.unique(dlc):
        rows = (dlc==label)
        train = rows & ~test
        assert train.any()
        xx[:,rows] -= X[:,train].mean(1,keepdims=True)
        yy[:,rows] -= Y[:,train].mean(1,keepdims=True)
    center = (Y-yy+dt)[:,test]
    result = []
    for j,cols in enumerate(features):
        x = xx[:,:,cols]
        if j<6:
            beta = np.stack([np.linalg.lstsq(u[~test],y[~test],rcond=None)[0] for u,y in zip(x,yy)])
            result.append(center+np.einsum('ijk,ik->ij',x[:,test],beta))
        else:
            result.append(center+x[:,test,0])
    return np.array(result)

P = np.zeros((8,nch,nr))
for g in groups:
    P[:,:,G==g] = fit(G==g)
def errors(pred,target):
    err = abs(10**pred-target)
    fw = np.stack([err[:,family==f].sum((1,2))/target[family==f].sum() for f in fam],axis=1)
    return np.column_stack((err.sum((1,2))/target.sum(),fw.mean(axis=1),fw))
def metrics(pred, names, split):
    m = pd.DataFrame(errors(pred,D),columns=['pooled','equal','DB','CB','TC'])
    m['model'] = names
    m['split'] = split
    m['logRMSE'] = np.sqrt(((pred-np.log10(D))**2).mean((1,2)))
    return m
tables=[]
cuts=[]
for split in ['Source17','Speed','P1','P2']:
    supplied = pd.read_csv(v/f'moment_predictions_{split}.csv')
    supplied = q[keys].merge(supplied,on=keys,validate='1:1',how='left')
    pred = supplied[mods].to_numpy().T.reshape(8,nch,nr)
    if split=='Source17':
        print('Max |refit - archived| in log10 D',abs(P-pred).max())
        np.testing.assert_allclose(P,pred,rtol=0,atol=1e-10)
        pred=P
    t=metrics(pred,mods,split)
    tables.append(t)
    b=t.pooled.to_numpy()
    k=(t.equal-t.pooled).to_numpy()
    db=D[family=='Brace'].sum()/D.sum()
    xs={0.,1.}
    for i in range(8):
        for j in range(i):
            if k[i]!=k[j]:
                x = (b[j]-b[i])/(k[i]-k[j])
                if 0<x<1: xs.add(float(x))
    best=None
    for x,y in zip(sorted(xs)[:-1],sorted(xs)[1:]):
        winner=mods[np.argmin(b+k*(x+y)/2)]
        if winner!=best:
            cuts.append([split,x,(1-x)*db+x/3,winner])
            best=winner

selections=[]
picked=np.zeros((3,nch,nr))
import itertools
cache={}
for i,j in itertools.combinations(groups,2):
    hold=(G==i)|(G==j)
    pp=fit(hold)
    for u,w in [(i,j),(j,i)]:
        cache[u,w]=pp[:,:,G[hold]==w]
for g in groups:
    inner=np.full_like(P,np.nan)
    for w in groups:
        if g!=w: inner[:,:,G==w]=cache[g,w]
    val=errors(inner[:,:,G!=g],D[:,G!=g])
    assert np.isfinite(val).all()
    choose=val.argmin(axis=0)
    selections.append([g]+[mods[i] for i in choose])
    te=(G==g)
    for ii in [0,1]:
        picked[ii][:,te]=P[choose[ii]][:,te]
    for j,f in enumerate(fam):
        sel=(family==f)[:,None]&te[None,:]
        picked[2][sel]=P[choose[2+j]][sel]
tables.append(metrics(picked,['nested_pooled','nested_equal','nested_family'],'Source17_nested'))
mt=pd.concat(tables)
print(mt[mt.split.str.startswith('Source17')].round(6).to_string(index=False))
save(mt,'torsion_metrics')
save(pd.DataFrame(selections,columns=['outer_group','pooled','equal','DB','CB','TC']),'inner_choices')
envelope=pd.DataFrame(cuts,columns=['split','xi_start','DB_weight_start','minimum_WAPE_model'])
print(envelope.to_string(index=False))
save(envelope,'model_frontier')
rng=np.random.default_rng(20261219)
ct=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=50000)
ts=np.array([[D[family==f][:,G==g].sum() for f in fam] for g in groups])
ds=ct@ts
bs=[]
models=np.concatenate([P,picked])
for s,u in [(10,9),(10,8),(10,2),(10,0),(2,0),(5,3)]:
    delta=abs(10**models[s]-D)-abs(10**models[u]-D)
    se=np.array([[delta[family==f][:,G==g].sum() for f in fam] for g in groups])
    es=ct@se
    for metric,point,boot in [
        ('equal',(se.sum(0)/ts.sum(0)).mean(),(es/ds).mean(axis=1)),
        ('pooled',se.sum()/ts.sum(),es.sum(1)/ds.sum(1))]:
        bs.append([tables[0].model.tolist()[s] if s<8 else tables[-1].model.tolist()[s-8],
                   tables[0].model.tolist()[u] if u<8 else tables[-1].model.tolist()[u-8],
                   metric,point,*np.quantile(boot,[.025,.975])])
bs=pd.DataFrame(bs,columns=['model','reference','metric','difference','q025','q975'])
print(bs.to_string(index=False))
save(bs,'fixed_prediction_intervals')

allres=[]
hist=pd.read_csv(d/'HistoryIndex.csv')
counts=[]
for scheme in ['archive','group','loo']:
    sch=pd.read_csv(v/(scheme+'_schedule.csv'))
    scores=pd.read_csv(v/(scheme+'_scores.csv'))
    job=sch.drop_duplicates('Job')[['Job','Part','Fold','Budget','Rep','Arm']]
    obs=scores[~scores.ConditionID.str.startswith('DLC64')].merge(job,on='Job',validate='m:1')
    by=['Part','Budget','Rep','Target','Arm']
    assert (obs.groupby(by).ConditionID.nunique()==47).all()
    z=obs.groupby(by)[['SSE','SAE','N','Damage']].sum()
    z['logRMSE']=np.sqrt(z.SSE/z.N)
    z['WAPE']=z.SAE/z.Damage
    z=z[['logRMSE','WAPE']].unstack('Arm')
    r=z.xs('Coverage',axis=1,level=1)-z.xs('Replication',axis=1,level=1)
    joint=(r<0).all(axis=1).unstack('Target').all(axis=1)
    print(scheme,'both metrics, both loads',joint.sum(),len(joint))
    t=r.groupby(['Part','Budget','Target']).mean().reset_index()
    t.insert(0,'scheme',scheme)
    allres.append(t)
    tr=sch.merge(hist[['CaseID','SourceSuffix']],on='CaseID',validate='m:1')
    assert len(tr)==len(sch)
    test=obs[['Job','ConditionID']].drop_duplicates().merge(hist[['ConditionID','SourceSuffix']],on='ConditionID')
    seen=tr[['Job','SourceSuffix']].drop_duplicates().assign(seen=1)
    test=test.merge(seen,how='left',on=['Job','SourceSuffix'],validate='m:1').merge(job,on='Job',validate='m:1')
    test['seen']=test.seen.fillna(0)
    s=test.groupby(['Part','Budget','Arm']).seen.agg(['mean','sum','size']).reset_index()
    s.insert(0,'scheme',scheme)
    counts.append(s)
alloc=pd.concat(allres,ignore_index=True)
save(alloc,'table6_recalculated')
ov=pd.concat(counts,ignore_index=True)
print(ov.to_string(index=False))
save(ov,'suffix_overlap')
ref=pd.read_csv(v/'block_results.csv')
ref=ref[ref.scope=='All47'].rename(columns={'design':'scheme','partition':'Part','component':'Target','budget':'Budget'})
y=alloc.melt(id_vars=['scheme','Part','Budget','Target'],var_name='metric')
y=y.merge(ref,on=['scheme','Part','Budget','Target','metric'],validate='1:1')
assert len(y)==40
np.testing.assert_allclose(y.value,y.delta,atol=1e-10,rtol=0)
print('Table 6 max abs error',abs(y.value-y.delta).max())

p=pd.read_csv(base/'Results/Shape/Predictions.csv')
p=p.loc[p.Method=='LowRankGP'].copy()
p['diff']=p.PredLogDamage-p.LogDamage
spatial=[]
detail=[]
for (target,part),sub in p.groupby(['Target','PartitionLabel']):
    x=sub.groupby(['ConditionID','LocationID']).agg(geo_log=('LogDamage','mean'),arith=('Damage','mean'),pred_log=('PredLogDamage','mean'),diff=('diff','mean')).reset_index()
    x['geo']=10**x.geo_log
    x['pred']=10**x.pred_log
    x['common']=x.groupby('ConditionID')['diff'].transform('mean')
    frac=(x.common**2).sum()/(x['diff']**2).sum()
    lead=x.loc[x.groupby('ConditionID').geo.idxmax()].copy()
    lead['component']=target
    lead['partition']=part
    lead['ratio_geo']=lead.pred/lead.geo
    lead['ratio_arith']=lead.pred/lead.arith
    r=lead.ratio_geo
    spatial.append([target,part,frac,x.geo.sum()/x.arith.sum(),sum(r<.5),sum(r>2),r.min(),r.max(),
                    sum((lead.ratio_geo-1)*(lead.ratio_arith-1)<0)])
    detail.append(lead)
s=pd.DataFrame(spatial,columns=['target','partition','common_MSE_share','sum_geo_over_sum_arith','below_half','above_double','min_ratio','max_ratio','sign_changes'])
print(s.to_string(index=False))
save(s,'spatial_summary')
save(pd.concat(detail),'leader_diagnostic')

z=pd.read_csv(v/'archive_scores.csv').merge(pd.read_csv(v/'archive_schedule.csv').drop_duplicates('Job')[['Part','Job','Budget','Rep','Arm']],on='Job',validate='m:1')
cl=sorted(z.ConditionID.unique())
rg=np.random.default_rng(20261220)
wts=np.zeros((10001,len(cl)))
stratum=np.array([c.split('|')[0] for c in cl])
for code in np.unique(stratum):
    loc=stratum==code
    nn=loc.sum()
    wts[1:,loc]=rg.multinomial(nn,np.ones(nn)/nn,size=10000)
wts[0]=1
def array_weighted(zm,value):
    x=zm.pivot(index='ConditionID',columns='Rep',values=value).loc[cl].to_numpy()
    assert np.isfinite(x).all()
    return wts@x
gap=[]
for (label,part,budget),s in z.groupby(['Target','Part','Budget']):
    y=[]
    for arm in ['Coverage','Replication']:
        sub=s[s.Arm==arm]
        mse=array_weighted(sub,'SSE')/array_weighted(sub,'N')
        wape=array_weighted(sub,'SAE')/array_weighted(sub,'Damage')
        y.append(np.array([mse,np.sqrt(mse),wape]))
    m,r,t=(100*(1-y[0]/y[1])).mean(axis=2)
    gap.append([label,part,budget,m[0],r[0],t[0],m[0]-t[0],r[0]-t[0],*np.quantile(r[1:]-t[1:],[.025,.975])])
df=pd.DataFrame(gap,columns=['Target','Partition','Budget','mse_gain','rmse_gain','wape_gain','mse_gap','rmse_gap','rmse_gap_lo','rmse_gap_hi'])
print(df.round(5).to_string(index=False))
orig=pd.read_csv(base/'Results/RepresentationDetails/CommonAnchorAllocation/PairedSummary.csv')
orig=orig[(orig.Method=='IndependentLocationGP') & (orig.Scope=='ArchiveCase') & (orig.Scale=='Damage')]
comp=df.merge(orig,on=['Target','Partition','Budget'],validate='1:1')
assert len(comp)==8
np.testing.assert_allclose(comp[['mse_gain','rmse_gain','wape_gain']].to_numpy(),100*comp[['LogMSERelativeGain','LogRMSERelativeGain','WAPERelativeGain']].to_numpy(),atol=1e-8,rtol=0)
save(df,'gain_scale_sensitivity')


def deletion_frontiers():
    rows = []
    for g in groups:
        keep = G!=g
        pred = np.full_like(P,np.nan)
        for h0 in groups:
            if h0!=g:
                pred[:,:,G==h0] = cache[g,h0]
        pred = pred[:,:,keep]
        target = D[:,keep]
        assert np.isfinite(pred).all()
        m = errors(pred,target)
        rmse = np.sqrt(((pred-np.log10(target))**2).mean((1,2)))
        db = target[family=='Brace'].sum()/target.sum()
        b = m[:,0]
        k = m[:,1]-b
        cuts = {0.,1.}
        for i,j in itertools.combinations(range(len(mods)),2):
            if k[i]!=k[j]:
                x=(b[i]-b[j])/(k[j]-k[i])
                if 0<x<1:
                    cuts.add(float(x))
        cuts=sorted(cuts)
        winner=None
        for x,y in zip(cuts[:-1],cuts[1:]):
            w=mods[np.argmin(b+k*(x+y)/2)]
            if w!=winner:
                rows.append([g,int(keep.sum()),x,db*(1-x)+x/3,w,mods[b.argmin()],mods[m[:,1].argmin()],mods[rmse.argmin()],b[2]-b[0],m[2,1]-m[0,1],rmse[2]-rmse[7]])
                winner=w
    save(pd.DataFrame(rows,columns=['removed_group','training_and_test_records','xi_start','brace_weight_start','best_at_interval','best_pooled','best_equal','best_logRMSE','pooled_R35_minus_R3','equal_R35_minus_R3','logRMSE_R35_minus_RD5']),'group_deletion')
deletion_frontiers()

rng = np.random.default_rng(429736)
delta = abs(10**P[2]-D)-abs(10**P[0]-D)
se = np.array([[delta[family==f][:,G==g].sum() for f in fam] for g in groups])
totals = np.array([[D[family==f][:,G==g].sum() for f in fam] for g in groups])
counts = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=100000)
denom = counts@totals
num = counts@se
pw = num.sum(1)/denom.sum(1)
ew = (num/denom).mean(1)
c1 = se.sum()/totals.sum()
c2 = (se.sum(0)/totals.sum(0)).mean()
save(pd.DataFrame([[key,estimate,*np.quantile(b,[.025,.975])] for key,estimate,b in [('pooled',c1,pw),('equal',c2,ew),('equal_minus_pooled',c2-c1,ew-pw)]],columns=['metric','R35_minus_R3','q025','q975']),'torsion_weight_contrast')
