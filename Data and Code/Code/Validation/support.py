from pathlib import Path
import numpy as np,pandas as pd
import sys
G=Path(__file__).resolve().parents[2]
A=Path(sys.argv[1]).resolve()
assert A!=G and G not in A.parents
A.mkdir(exist_ok=True,parents=True)
d=G/'Derived'
s=pd.read_csv(d/'AllocationReference/CommonAnchor/PurchasedCaseSchedules.csv')
f=pd.read_csv(d/'OuterAssignments.csv')
f=f.rename(columns={'Partition':'Part','OuterFold':'Fold'})
s=s.rename(columns={'Partition':'Part','OuterFold':'Fold','Repetition':'Rep'})
src=pd.read_csv(G/'Results/SourceGroups/SourceGroups.csv')
registry=f[['ConditionID','WindSpeed','DLC','InflowAngle']].drop_duplicates().merge(src,on='ConditionID').set_index('ConditionID')
reg=registry.to_dict('index')
data=pd.read_csv(d/'HistoryIndex.csv').dropna(subset=['SourceSuffix']).set_index('CaseID').to_dict('index')
out=[]
for name in ['archive','group','loo']:
    if name=='archive':
        tests=f[f.DLC!='DLC64'][['Part','Fold','ConditionID']].drop_duplicates()
        train=s
    else:
        tests=pd.read_csv(A/f'{name}_folds.csv')
        train=pd.read_csv(A/f'{name}_schedule.csv')
    u={(p,fd):x.ConditionID.to_list() for (p,fd),x in tests.groupby(['Part','Fold'])}
    for (p,fd,b,r,arm),sub in train.groupby(['Part','Fold','Budget','Rep','Arm']):
        ids=list(dict.fromkeys(data[z]['ConditionID'] for z in sub.CaseID))
        if arm=='Coverage':assert len(ids)==36
        else:assert len(ids)==18
        srcset={reg[k]['SourceGroup'] for k in ids}
        inp=[reg[k] for k in ids]
        for cid in u[p,fd]:
            assert cid not in ids
            row=reg[cid]
            z=[j['WindSpeed'] for j in inp if j['DLC']==row['DLC']]
            v=row['WindSpeed']
            other=[j['WindSpeed'] for j in inp if j['DLC']!=row['DLC']]
            out.append([name,p,fd,b,r,arm,cid,row['DLC'],v,int(row['SourceGroup'] in srcset),int(v in z),int(v in other),int(min(z)<=v<=max(z)),min(abs(j-v) for j in z)])
df=pd.DataFrame(out,columns='design part fold budget rep arm condition dlc speed same_ID_group same_DLC_speed other_DLC_speed in_range nearest_m_per_s'.split())
assert df[df.design!='archive'].same_ID_group.sum()==0 and df[df.design!='archive'].same_DLC_speed.sum()==0
assert df[(df.design=='archive')&(df.dlc=='DLC12')].eval('same_ID_group==same_DLC_speed').all()
q=pd.concat([df,df.assign(dlc='All47')])
w=q.groupby(['design','dlc','arm'],as_index=False).agg(n=('condition','size'),group_overlap=('same_ID_group','mean'),same_DLC_speed=('same_DLC_speed','mean'),other_DLC_speed=('other_DLC_speed','mean'),within_training_range=('in_range','mean'),nearest_speed=('nearest_m_per_s','mean'))
w.to_csv(A/'training_support.csv',index=False,float_format='%.13g')
df.to_csv(A/'training_support_details.csv',index=False,float_format='%.13g')
