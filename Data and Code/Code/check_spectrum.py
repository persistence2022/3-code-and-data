from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['pilot','formal'],required=True);a=p.parse_args();m=0.;rows=0
for u in sorted((a.output/a.stage.capitalize()).glob('P*_F*')):
 x=pd.read_csv(u/'Predictions.csv');y=pd.read_csv(a.package/'Results/Spectrum'/u.name/'Predictions.csv');keys=['Target','CaseID','LocationID','Model'];z=x.merge(y,on=keys,suffixes=('_new','_saved'),validate='one_to_one');assert len(z)==len(x)==len(y);e=float(abs(z.PredictedLogDamage_new-z.PredictedLogDamage_saved).max());m=max(m,e);rows+=len(z)
assert rows>0 and m<1e-9
q=dict(Passed=True,PredictionRows=rows,MaximumAbsoluteDifference=m);(a.output/'IndependentComparison.json').write_text(json.dumps(q,indent=2));print(json.dumps(q))
