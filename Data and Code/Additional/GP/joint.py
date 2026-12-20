from pathlib import Path
import pandas as pd
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'Output')
out = parser.parse_args().out
pairs=pd.read_csv(out/'gp_pairs.csv')
rows=[]
for (budget,target),z in pairs.groupby(['Budget','Target']):
    w=z.pivot(index=['Part','Draw'],columns='Metric',values='Delta')
    assert len(w)==80 and w.notna().all().all()
    a=w.mean_WAPE
    b=w.leader_severe_fraction
    assert (a-w.shortfall-w.excess).abs().max()<1e-10
    by_part=a.groupby(level=0).mean()
    assert len(by_part)==20
    single=(a.sum()-a)/79
    group=(by_part.sum()-by_part)/19
    rows.append([budget,target,(a<0).sum(),((a<0)&(w.shortfall>0)).sum(),((a<0)&(b>0)).sum(),
                 ((a<0)&(b==0)).sum(),((a<0)&(b<0)).sum(),a.min(),single.min(),single.max(),group.min(),group.max()])
df=pd.DataFrame(rows,columns=['Budget','Target','LowerWAPE','HigherShortfallAmongLower','HigherLeaderAmongLower',
    'SameLeaderAmongLower','LowerLeaderAmongLower','MinimumDelta','MinOmitPair','MaxOmitPair','MinOmitPartition','MaxOmitPartition'])
df.to_csv(out/'joint_scores.csv',index=False,float_format='%.12g')
