from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
s=pd.read_csv(a.package/'Derived/Spectra/SpectrumDescriptors.csv');rows=[]
for (target,dlc),g in s.groupby(['LoadComponent','DLC'],sort=True):
 for variable in ['PeakToPeak','CycleRate','P3','P5']:
  x=np.log10(g[variable]);q=np.quantile(x,[.25,.5,.75],method='hazen');raw=np.quantile(g[variable],[.25,.5,.75],method='hazen');sd=g.assign(Value=x).groupby(['ConditionID','StationIndex']).Value.std(ddof=1);v=np.quantile(sd,[.25,.5,.75],method='hazen')
  rows.append(dict(LoadComponent=target,DLC=dlc,Variable=variable,Histories=len(g),Groups=len(sd),LogQ25=q[0],LogMedian=q[1],LogQ75=q[2],RawQ25=raw[0],RawMedian=raw[1],RawQ75=raw[2],SampleSD_Q25=v[0],SampleSD_Median=v[1],SampleSD_Q75=v[2]))
pd.DataFrame(rows).to_csv(a.output/'DescriptorDistributions.csv',index=False);print(json.dumps({'Groups':len(rows),'Histories':len(s)}))
