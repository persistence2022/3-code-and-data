function run_external(mode,inputRoot,outputRoot)
if nargin<1,mode="all";end
root=fileparts(mfilename('fullpath'));addpath(root);maxNumCompThreads(1);
if nargin<2,inputRoot=root;end
if nargin<3,outputRoot=root;end
addpath(fileparts(root));study_resume_guard(outputRoot,[string(root);fullfile(inputRoot,'Schedule.json');fullfile(inputRoot,'PROTOCOL.json');fullfile(inputRoot,'ONSHORE_archive.mat');fullfile(inputRoot,'OFFSHORE_archive.mat')]);
schedule=jsondecode(fileread(fullfile(inputRoot,'Schedule.json')));cfg=struct('MaxIterations',500,'MaxFunctionEvaluations',5000);
protocolHash=sha(fullfile(inputRoot,'PROTOCOL.json'));codeHash=sha(mfilename('fullpath')+".m");
methods=["HomoML","RepDiagPopulation","RepDiagFinite300"];targets=["TwrBsMyt","TwrBsMxt","TwrBsMzt"];
if mode=="pilot",ids=1;else,ids=1:numel(schedule);end
timer=tic;completed=0;
for ii=ids
 u=schedule(ii);folder=fullfile(outputRoot,'Units',u.Unit);gate=fullfile(folder,'Complete.json');
 if isfile(gate)
  g=jsondecode(fileread(gate));assert(g.Passed&&g.ProtocolSHA256==string(protocolHash)&&g.CodeSHA256==string(codeHash));
  actual=study_file_manifest([fullfile(folder,'Predictions.csv');fullfile(folder,'Fits.json')]);
  assert(isfield(g,'Outputs')&&isequaln(g.Outputs,actual),'Study:OutputsChanged','Cached output missing or changed. Choose a new output directory.');
  completed=completed+1;continue;
 end
 if ~isfolder(folder),mkdir(folder);end
 D=load(fullfile(inputRoot,string(u.Scenario)+'_archive.mat'));test=u.TestConditions(:);saved={};rows={};k=0;j=0;
 for arm=1:numel(u.Arms)
  a=u.Arms(arm);cond=a.Conditions(:);indices=a.Rows;r=size(indices,2);n=numel(cond);assert(n*r==u.Budget&&isempty(intersect(test,cond)));
  purchased=zeros(n,r,3);for c=1:n,purchased(c,:,:)=D.LogY(cond(c),indices(c,:),:);end
  xmu=mean(D.X(cond,:),1);xsd=std(D.X(cond,:),0,1);assert(all(xsd>0));X=(D.X(cond,:)-xmu)./xsd;Xs=(D.X(test,:)-xmu)./xsd;
  for target=1:3
   Y=purchased(:,:,target);means=mean(Y,2);vars=var(Y,0,2);alpha=(r-1)/(r-1+4);shrunk=alpha*vars+(1-alpha)*mean(vars);ymu=mean(means);ysd=std(means);assert(ysd>0);yn=(means-ymu)/ysd;
   for method=1:3
    if method==1,V=zeros(n);elseif method==2,V=diag(shrunk/r/ysd^2);else,V=diag((1/r-1/300)*shrunk/ysd^2);end
    f=ext_gp_core('fit',X,yn,V,cfg);pred=ext_gp_core('predict',f,Xs);mu=ymu+ysd*pred.Mean;
    k=k+1;saved{k}=struct('Unit',u.Unit,'Scenario',u.Scenario,'Partition',u.Partition,'OuterFold',u.OuterFold,'Budget',u.Budget,'Allocation',u.Allocation,'Arm',a.Name,'Target',targets(target),'Method',methods(method),'TrainConditions',cond,'PurchasedRows',indices,'TestConditions',test,'XMean',xmu,'XSD',xsd,'YMean',ymu,'YSD',ysd,'PurchasedMean',means,'PurchasedVariance',vars,'ShrunkVariance',shrunk,'Model',f,'TestX',Xs,'PredictedLogDEL',mu,'LatentVariance',ysd^2*pred.LatentVariance);
    truth=D.LogY(test,:,target);delta=truth-mu;SSE=sum(delta.^2,2);meanerr=(mean(truth,2)-mu).^2;SAE=sum(abs(10.^truth-10.^mu),2);sumDEL=sum(10.^truth,2);
    for c=1:numel(test)
     j=j+1;rows(j,:)={string(u.Unit),string(u.Scenario),u.Partition,u.OuterFold,u.Budget,u.Allocation,string(a.Name),targets(target),methods(method),test(c),mu(c),SSE(c),meanerr(c),SAE(c),sumDEL(c),300};
    end
   end
  end
 end
 T=cell2table(rows,'VariableNames',{'Unit','Scenario','Partition','OuterFold','Budget','Allocation','Arm','Target','Method','ConditionID','PredictedLogDEL','SSE','MeanSquaredError','SAE','SumDEL','N'});writetable(T,fullfile(folder,'Predictions.csv'));
 writejson(fullfile(folder,'Fits.json'),[saved{:}]);writejson(gate,struct('Passed',true,'Models',k,'Rows',height(T),'ProtocolSHA256',protocolHash,'CodeSHA256',codeHash,'ElapsedTotalSeconds',toc(timer),'Outputs',study_file_manifest([fullfile(folder,'Predictions.csv');fullfile(folder,'Fits.json')])));
 completed=completed+1;if mod(completed,10)==0||mode=="pilot",fprintf('%s: %d/400 units, %d fits; %.1fs\n',u.Unit,completed,18*completed,toc(timer));end
end
fprintf('Completed mode %s: %d units, %.1fs\n',mode,completed,toc(timer));
end
function s=sha(path)
md=java.security.MessageDigest.getInstance('SHA-256');fid=fopen(path,'r');v=fread(fid,Inf,'*uint8');fclose(fid);md.update(v);s=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
end
function writejson(path,S)
fid=fopen(path,'w');assert(fid>0);fprintf(fid,'%s',jsonencode(S));fclose(fid);
end
