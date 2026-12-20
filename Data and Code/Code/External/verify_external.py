
from pathlib import Path
import json,hashlib,argparse
HERE=Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.linalg import cho_solve
ap=argparse.ArgumentParser();ap.add_argument('--input-root',type=Path,default=HERE);ap.add_argument('--output-root',type=Path,default=HERE);ap.add_argument('--pilot',action='store_true');args=ap.parse_args();I=args.input_root;O=args.output_root
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=json.loads((I/'PROTOCOL.json').read_text(encoding='utf-8'));schedule=json.loads((I/'Schedule.json').read_text(encoding='utf-8'));schedule=schedule[:1] if args.pilot else schedule
archives={s:loadmat(I/f'{s}_archive.mat') for s in P['scenarios']};diagnostics=[];allpred=[];optrows=[];maxpred=0.;maxloss=0.;maxprep=0.;models=0
source=json.loads((I.parents[1]/'Raw/External/Source_Manifest.json').read_text(encoding='utf-8'));sourcechecks={}
for scenario in P['scenarios']:
 name=f'CASE-{scenario}_test.dat';path=I.parents[1]/'Raw/External'/name;expected=next(v['sha256'] for v in source['files'] if v['file']==name);assert sha(path)==expected;sourcechecks[name]=expected
 raw=pd.read_csv(path,index_col=0);groups=list(raw.groupby(P['environment'][scenario],sort=True));assert len(groups)==50 and all(len(g)==300 for _,g in groups)
 env=np.array([k for k,g in groups]);yy=np.stack([g[[t+'_[kN-m] ST_DEL' for t in P['targets_order']]].to_numpy() for k,g in groups]);assert np.array_equal(env,archives[scenario]['X']) and np.array_equal(np.log10(yy),archives[scenario]['LogY'])
folds=pd.read_csv(I/'OuterAssignments.csv')
def evaluate(theta,X,y,V):
 K=np.exp(2*theta[-2])*np.exp(-.5*np.sum((X[:,None,:]-X[None,:,:])**2*np.exp(-2*theta[:-2]),axis=2));C=K+V+(2e-10+np.exp(2*theta[-1]))*np.eye(len(y));L=np.linalg.cholesky(C);u=cho_solve((L,True),np.ones(len(y)));beta=u@y/u.sum();r=y-beta;alpha=cho_solve((L,True),r)
 nll=.5*r@alpha+np.log(np.diag(L)).sum()+.5*len(y)*np.log(2*np.pi);W=cho_solve((L,True),np.eye(len(y)))-np.outer(alpha,alpha)
 grad=np.array([.5*np.sum(W*K*(X[:,j,None]-X[None,:,j])**2*np.exp(-2*theta[j])) for j in range(X.shape[1])]+[np.sum(W*K),np.exp(2*theta[-1])*np.trace(W)])
 return nll,grad,beta,alpha
for unit in schedule:
 folder=O/'Units'/unit['Unit'];gate=json.loads((folder/'Complete.json').read_text(encoding='utf-8'));assert gate['Passed'] and gate['ProtocolSHA256']==sha(I/'PROTOCOL.json')
 fits=json.loads((folder/'Fits.json').read_text(encoding='utf-8'));pred=pd.read_csv(folder/'Predictions.csv');assert len(fits)==18 and len(pred)==180
 D=archives[unit['Scenario']];test=np.array(unit['TestConditions'])-1;assert len(test)==10
 frozen=folds[(folds.Scenario==unit['Scenario'])&(folds.Partition==unit['Partition'])];assert set(test+1)==set(frozen[frozen.OuterFold==unit['OuterFold']].ConditionID)
 arms={a['Name']:a for a in unit['Arms']}
 for f in fits:
  models+=1;arm=arms[f['Arm']];cond=np.array(arm['Conditions'])-1;rr=np.array(arm['Rows'])-1;assert not np.intersect1d(cond,test).size
  assert len(set(cond))==len(cond) and all(len(set(v))==len(v) for v in rr)
  assert np.array_equal(np.array(f['TrainConditions'])-1,cond) and np.array_equal(np.array(f['PurchasedRows'])-1,rr)
  tt=P['targets_order'].index(f['Target']);Y=D['LogY'][cond[:,None],rr,tt];n,r=Y.shape;assert n*r==unit['Budget']
  xm=D['X'][cond].mean(0);xs=D['X'][cond].std(0,ddof=1);X=(D['X'][cond]-xm)/xs;Xt=(D['X'][test]-xm)/xs;ymean=Y.mean(1);ym=ymean.mean();ys=ymean.std(ddof=1);y=(ymean-ym)/ys;v=Y.var(1,ddof=1);a=(r-1)/(r-1+4);v=a*v+(1-a)*v.mean()
  V=np.zeros((n,n)) if f['Method']=='HomoML' else np.diag(v*(1/r-(1/300 if f['Method']=='RepDiagFinite300' else 0))/ys**2)
  m=f['Model'];maxprep=max(maxprep,float(np.max(abs(X-np.array(m['X'])))),float(np.max(abs(y-np.array(m['Y'])))),float(np.max(abs(V-np.array(m['AddedCovariance'])))))
                                                                                  
  mutant=D['LogY'].copy();mutant[test,:,:]+=100;assert np.array_equal(mutant[cond[:,None],rr,tt],Y)
  th=np.array(m['Theta']);nll,gradient,beta,alpha=evaluate(th,X,y,V);K=np.exp(2*th[-2])*np.exp(-.5*np.sum((X[:,None,:]-Xt[None,:,:])**2*np.exp(-2*th[:-2]),axis=2));mu=ym+ys*(beta+K.T@alpha)
  maxpred=max(maxpred,float(np.max(abs(mu-np.array(f['PredictedLogDEL'])))))
  truth=D['LogY'][test,:,tt];SSE=((truth-mu[:,None])**2).sum(1);MSE=(truth.mean(1)-mu)**2;SAE=abs(10**truth-10**mu[:,None]).sum(1);den=(10**truth).sum(1)
  q=pred[(pred.Arm==f['Arm'])&(pred.Target==f['Target'])&(pred.Method==f['Method'])].set_index('ConditionID').loc[test+1]
  for name,value in [('SSE',SSE),('MeanSquaredError',MSE),('SAE',SAE),('SumDEL',den)]:maxloss=max(maxloss,float(np.max(abs(q[name].to_numpy()-value)/np.maximum(1,abs(value)))))
  diagnostics.append(dict(Unit=unit['Unit'],Scenario=unit['Scenario'],Partition=unit['Partition'],OuterFold=unit['OuterFold'],Budget=unit['Budget'],Allocation=unit['Allocation'],Arm=f['Arm'],Target=f['Target'],Method=f['Method'],ExitFlag=m['ExitFlag'],Iterations=m['Optimization']['iterations'],NLL=m['NLL'],IndependentNLL=nll,ProjectedGradientInf=m['ProjectedGradientInf'],KKTStationarityInf=m['KKTStationarityInf'],ActiveBounds=sum(m['ActiveLower'])+sum(m['ActiveUpper']),Seconds=m['ElapsedSeconds']))
  if args.pilot:
   res=minimize(lambda t:evaluate(t,X,y,V)[:2],np.array(m['Start']),jac=True,bounds=list(zip(m['LowerBounds'],m['UpperBounds'])),method='L-BFGS-B',options={'maxiter':500,'maxfun':5000,'ftol':1e-12,'gtol':1e-6});optrows.append(dict(Unit=unit['Unit'],Arm=f['Arm'],Target=f['Target'],Method=f['Method'],MATLAB_NLL=m['NLL'],SciPy_NLL=res.fun,SciPySuccess=bool(res.success),Difference=res.fun-m['NLL']))
 allpred.append(pred)
assert maxprep<1e-9 and maxpred<1e-7 and maxloss<1e-7,(maxprep,maxpred,maxloss)
S=dict(Passed=True,Scope='pilot numerical validation' if args.pilot else 'full frozen external validation',Models=models,PredictionRows=sum(len(x) for x in allpred),MaximumPreprocessingDifference=maxprep,MaximumIndependentPredictionDifference=maxpred,MaximumRelativeLossDifference=maxloss,ConditionHoldoutPassed=True,PurchasedOnlyTrainingPassed=True,TestOutcomeMutationPassed=True,RawArchiveByteHashes=sourcechecks,RawToPreparedExact=True,ProtocolSHA256=sha(I/'PROTOCOL.json'),MATLABSHA256=sha(HERE/'run_external.m'),PythonSHA256=sha(__file__))
name='Pilot' if args.pilot else 'Independent';(O/f'{name}_Verification.json').write_text(json.dumps(S,indent=2),encoding='utf-8');pd.DataFrame(diagnostics).to_csv(O/f'{name}_Fit_Diagnostics.csv',index=False)
if args.pilot:pd.DataFrame(optrows).to_csv(O/'Pilot_Independent_Optimization.csv',index=False)
else:pd.concat(allpred).to_csv(O/'All_Condition_Predictions.csv',index=False)
print(json.dumps(S,indent=2))

