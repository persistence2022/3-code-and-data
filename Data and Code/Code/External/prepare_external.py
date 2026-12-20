from pathlib import Path
import json, hashlib, argparse
import numpy as np
import pandas as pd
from scipy.io import savemat

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--raw-root',type=Path,required=True);parser.add_argument('--output-root',type=Path,required=True);parser.add_argument('--reference-root',type=Path,default=HERE);args=parser.parse_args()
O=args.output_root;O.mkdir(parents=True,exist_ok=False);rawroot=args.raw_root;R=args.reference_root;P=json.loads((HERE/'PROTOCOL.json').read_text())
(O/'PROTOCOL.json').write_bytes((HERE/'PROTOCOL.json').read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest={'Sources':{},'RowKey':'Within-condition archive row ordinal'}
assignments=[];envs=[];purchases=[];units=[]
for si,scenario in enumerate(P['scenarios']):
 path=rawroot/f'CASE-{scenario}_test.dat';D=pd.read_csv(path,index_col=0);manifest['Sources'][str(path)]=sha(path)
 cols=P['environment'][scenario];targets=[s+'_[kN-m] ST_DEL' for s in P['targets_order']];groups=list(D.groupby(cols,sort=True));assert len(groups)==50 and all(len(g)==300 for _,g in groups)
 X=np.array([k for k,g in groups]);Y=np.stack([g[targets].to_numpy() for k,g in groups]);I=np.stack([g.index.to_numpy() for k,g in groups]);assert np.all(Y>0) and np.isfinite(Y).all()
 savemat(O/f'{scenario}_archive.mat',{'X':X,'LogY':np.log10(Y),'OriginalRowID':I},do_compression=True)
 for i,x in enumerate(X):envs.append(dict(Scenario=scenario,ConditionID=i+1,**dict(zip(cols,x))))
 for part,seed in enumerate(P['partition_seeds'],1):
  rng=np.random.default_rng(seed+si*100);per=rng.permutation(50);folds=np.empty(50,dtype=int);folds[per]=np.tile(np.arange(1,6),10)
  for i,f in enumerate(folds):assignments.append(dict(Scenario=scenario,Partition=part,ConditionID=i+1,OuterFold=int(f)))
  for fold in range(1,6):
   train=np.flatnonzero(folds!=fold);test=np.flatnonzero(folds==fold)
   for alloc in range(1,11):
    rng=np.random.default_rng(P['allocation_seed_base']+si*100000+part*10000+fold*100+alloc);order=rng.permutation(train);roworders={int(c):rng.permutation(300) for c in order}
    for budget in P['budgets']:
     uid=f'{scenario}_P{part}_F{fold}_B{budget}_A{alloc:02d}';unit=dict(Unit=uid,Scenario=scenario,Partition=part,OuterFold=fold,Budget=budget,Allocation=alloc,TestConditions=(test+1).tolist(),Arms=[])
     for arm,(n,r) in P['arms'][str(budget)].items():
      c=order[:n];rr=np.array([roworders[int(z)][:r] for z in c]);assert len(c)*r==budget
      unit['Arms'].append(dict(Name=arm,Conditions=(c+1).tolist(),Rows=(rr+1).tolist()))
      for z,rows in zip(c,rr):
       for j in rows:purchases.append(dict(Unit=uid,Arm=arm,ConditionID=int(z+1),ArchiveOrdinal=int(j+1),OriginalRowID=int(I[z,j])))
     units.append(unit)
pd.DataFrame(assignments).to_csv(O/'OuterAssignments.csv',index=False);pd.DataFrame(envs).to_csv(O/'ConditionEnvironment.csv',index=False);pd.DataFrame(purchases).to_csv(O/'PurchasedRows.csv',index=False)
(O/'Schedule.json').write_text(json.dumps(units,separators=(',',':')),encoding='utf-8')
from scipy.io import loadmat
from pandas.testing import assert_frame_equal
for scenario in P['scenarios']:
 a=loadmat(O/f'{scenario}_archive.mat');b=loadmat(R/f'{scenario}_archive.mat')
 for name in ['X','LogY','OriginalRowID']:assert np.array_equal(a[name],b[name]),(scenario,name)
for name in ['OuterAssignments.csv','ConditionEnvironment.csv','PurchasedRows.csv']:
 assert_frame_equal(pd.read_csv(O/name),pd.read_csv(R/name),check_exact=True)
assert json.loads((O/'Schedule.json').read_text())==json.loads((R/'Schedule.json').read_text())
manifest.update(Passed=True,Conditions=100,Realizations=30000,PairedUnits=len(units),PurchasedRows=len(purchases),PreparedArraysExact=True,ConditionAssignmentsExact=True,PurchaseSchedulesExact=True)
(O/'Preparation_Check.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in manifest.items() if k!='Sources'}))
