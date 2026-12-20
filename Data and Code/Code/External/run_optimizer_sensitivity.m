function run_optimizer_sensitivity(inputRoot,outputRoot)
root=fileparts(mfilename('fullpath'));addpath(root);maxNumCompThreads(1);
if nargin<1,inputRoot=root;end
if nargin<2,outputRoot=fullfile(root,'OptimizerSensitivity');end
if ~isfolder(outputRoot),mkdir(outputRoot);end
schedule=jsondecode(fileread(fullfile(inputRoot,'Schedule.json')));cfg=struct('MaxIterations',500,'MaxFunctionEvaluations',5000);timer=tic;
for ii=1:numel(schedule)
 u=schedule(ii);folder=fullfile(outputRoot,'Units',u.Unit);if ~isfolder(folder),mkdir(folder);end
 F=jsondecode(fileread(fullfile(inputRoot,'Units',u.Unit,'Fits.json')));T=readtable(fullfile(inputRoot,'Units',u.Unit,'Predictions.csv'),'TextType','string');D=load(fullfile(inputRoot,string(u.Scenario)+'_archive.mat'));diag=table();
 for j=1:numel(F)
  f=F(j);original=f.Model;best=original;p=size(original.X,2);nll=[original.NLL,NaN,NaN];exit=[original.ExitFlag,NaN,NaN];selected=1;
  for k=2:3
   if k==2,cfg.InitialTheta=[repmat(log(.35),p,1);0;log(.03)];else,cfg.InitialTheta=[repmat(log(3),p,1);0;log(.3)];end
   z=ext_gp_core_multistart('fit',original.X,original.Y,original.AddedCovariance,cfg);nll(k)=z.NLL;exit(k)=z.ExitFlag;if z.NLL<best.NLL,best=z;selected=k;end
  end
  assert(best.NLL<=original.NLL+1e-9);pred=ext_gp_core('predict',best,f.TestX);mu=f.YMean+f.YSD*pred.Mean;F(j).Model=best;F(j).PredictedLogDEL=mu;F(j).LatentVariance=f.YSD^2*pred.LatentVariance;
  targets=["TwrBsMyt","TwrBsMxt","TwrBsMzt"];target=find(targets==string(f.Target));truth=D.LogY(f.TestConditions,:,target);ix=T.Arm==string(f.Arm)&T.Target==string(f.Target)&T.Method==string(f.Method);assert(isequal(T.ConditionID(ix),f.TestConditions));T.PredictedLogDEL(ix)=mu;T.SSE(ix)=sum((truth-mu).^2,2);T.MeanSquaredError(ix)=(mean(truth,2)-mu).^2;T.SAE(ix)=sum(abs(10.^truth-10.^mu),2);
  d=table(string(u.Unit),string(f.Arm),string(f.Target),string(f.Method),selected,nll(1),nll(2),nll(3),exit(1),exit(2),exit(3),best.NLL-original.NLL,'VariableNames',{'Unit','Arm','Target','Method','SelectedCandidate','NLLOriginal','NLLStart2','NLLStart3','ExitOriginal','ExitStart2','ExitStart3','NLLDifference'});diag=[diag;d];
 end
 writetable(T,fullfile(folder,'Predictions.csv'));writetable(diag,fullfile(folder,'StartDiagnostics.csv'));writejson(fullfile(folder,'Fits.json'),F);g=jsondecode(fileread(fullfile(inputRoot,'Units',u.Unit,'Complete.json')));g.Sensitivity='Uniform three-candidate minimum training NLL; full original analysis retained';writejson(fullfile(folder,'Complete.json'),g);
 if mod(ii,25)==0,fprintf('Sensitivity %d/400 units, %.1fs\n',ii,toc(timer));end
end
fprintf('Optimizer sensitivity complete %.1fs\n',toc(timer));
end
function writejson(path,S)
fid=fopen(path,'w');assert(fid>0);fprintf(fid,'%s',jsonencode(S));fclose(fid);
end
