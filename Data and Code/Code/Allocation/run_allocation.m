function run_allocation(worker,sourceRoot,outputRoot,taskIDs)
if nargin<4,taskIDs=[];end
codeRoot=string(fileparts(mfilename('fullpath')));root=string(outputRoot);archive=string(sourceRoot);
assert(isfolder(archive)&&isfolder(root));
deps=fullfile(codeRoot,'dependencies');addpath(deps,'-begin');addpath(codeRoot,'-begin');
bridgeReference=readtable(fullfile(root,'shared','Archived_Comparator_Reference.csv'),'TextType','string');
assert(strcmp(version('-release'),'2024b'));maxNumCompThreads(2);assert(ismember(worker,1:4));
F=jsondecode(fileread(fullfile(root,'protocol','Frozen.json')));verifyFrozen(root,F);
cfg=struct('MaxIterations',500,'MaxFunctionEvaluations',5000,'PriorDF',4);
qout=fullfile(root,'diagnostics',sprintf('worker_%d_modules',worker));if ~isfolder(qout),mkdir(qout);end;h2_verify_modules(qout);
Q=load(fullfile(archive,'Derived','AllocationDesign.mat'));
A=load(fullfile(archive,'Derived','StudyData.mat'),'data');data=A.data;
tasks=readtable(fullfile(root,'protocol','Task_Table.csv'));tasks=tasks(tasks.Worker==worker,:);if ~isempty(taskIDs),tasks=tasks(ismember(tasks.TaskID,taskIDs),:);end
out=fullfile(root,'results','units');if ~isfolder(out),mkdir(out);end;stages=fullfile(root,'results','staging');if ~isfolder(stages),mkdir(stages);end
started=tic;newUnits=0;reused=0;fitCount=0;warnCount=0;optimizerCalls=0;
for ti=1:height(tasks)
 p=tasks.Partition(ti);b=tasks.Budget(ti);r=tasks.Repetition(ti);
 fprintf('WORKER %d TASK %d P%d B%d R%d at %s\n',worker,tasks.TaskID(ti),p,b,r,char(datetime('now')));
 for fold=1:5
  selection=Q.schedules(Q.schedules.Partition==p&Q.schedules.Budget==b&Q.schedules.Repetition==r&Q.schedules.OuterFold==fold,:);
  C=selection(selection.Arm=="Coverage",:);R=selection(selection.Arm=="Replication",:);
  testCases=Q.outer.CaseID(Q.outer.Partition==p&Q.outer.OuterFold==fold);checkSchedule(C,R,b,testCases);
  for target=["My","Mz"]
   T=data.(target);T=T(ismember(T.DLC,data.RepeatedDLCs),:);test=T(ismember(T.CaseID,testCases),:);predictors=removevars(test,{'Damage','LogDamage'});
   for arm=["Coverage","Replication"]
    unit=string(sprintf('P%d_F%d_B%03d_R%02d_%s_%s',p,fold,b,r,target,arm));dest=fullfile(out,unit);
    if isfolder(dest),validateUnit(dest,F.ExecutionIdentity);reused=reused+1;continue;end
    stage=fullfile(stages,unit+"_"+string(java.util.UUID.randomUUID()));mkdir(stage);ut=tic;
    s=selection(selection.Arm==arm,:);tr=T(ismember(T.CaseID,s.CaseID),:);purchases=sort(unique(s.CaseID));
    S=h2_prepare_training(tr,purchases,cfg.PriorDF);Z=h2_test_predictors(predictors,S);
    expectedR=b/36;if arm=="Replication",expectedR=b/18;end;assert(S.R==expectedR&&numel(S.Conditions)*S.R==b);
    rejected=false;try,h2_test_predictors(test,S);catch err,rejected=strcmp(err.identifier,'H2:TargetInPredictors');end;assert(rejected);
    rejected2=false;try,h2_prepare_training([tr;test(1,:)],purchases,4);catch err,rejected2=strcmp(err.identifier,'H2:Unpurchased');end;assert(rejected2);
    poison=test;poison.LogDamage(:)=Inf;poison.Damage(:)=NaN;Zbad=h2_test_predictors(removevars(poison,{'Damage','LogDamage'}),S);assert(isequaln(Z,Zbad));
    writetable(s,fullfile(stage,'PurchasedCases.csv'));writetable(S.VarianceTable,fullfile(stage,'Noise_Estimates.csv'));
    [ii,jj]=ndgrid(1:numel(Z.Conditions),1:numel(S.Locations));base=table(Z.Conditions(ii(:)),S.Locations(jj(:)),...
        'VariableNames',{'ConditionID','LocationID'});P=table;D=table;
    oldcfg=struct('RandomSeed',s.FitSeed(1),'SourceCodeDir',char(deps));ft=tic;
    oldmodel=fit_independent(tr,oldcfg);oldPred=predict_independent(oldmodel,predictors);oldSeconds=toc(ft);
    br=bridgeReference(bridgeReference.Unit==unit,{'ConditionID','LocationID','PredLogDamage'});old=innerjoin(predictors(:,{'CaseID','ConditionID','LocationID'}),br,'Keys',{'ConditionID','LocationID'});
    new=predictors(:,{'CaseID','LocationID'});new.PredLogDamage=oldPred;new=sortrows(new,{'CaseID','LocationID'});old=sortrows(old,{'CaseID','LocationID'});
    assert(isequal(new(:,{'CaseID','LocationID'}),old(:,{'CaseID','LocationID'})));bridge=max(abs(new.PredLogDamage-old.PredLogDamage));
    assert(bridge<1e-8,'H2:Bridge','Fresh original-spec replay mismatch %.17g',bridge);
    mu=accumarray([Z.RowMap Z.LocationMap],oldPred,[numel(Z.Conditions),numel(S.Locations)],@mean);
    R0=base;R0.Method=repmat("ReferenceGP",height(base),1);R0.PredLogDamage=mu(:);R0.LatentVariance=nan(height(base),1);P=[P;R0];
    nl=numel(S.Locations);
    for j=1:nl
       gp=oldmodel.GP{j};if isnumeric(gp),params="[]";beta=gp;sigma=NaN;else,params=string(jsonencode(gp.KernelInformation.KernelParameters'));beta=gp.Beta;sigma=gp.Sigma;end
       D=[D;diagRow("ReferenceGP",S.Locations(j),params,beta,sigma,oldmodel.Center(j),oldmodel.OutputScale(j),...
           NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,oldSeconds/nl,0,0,0,false,0,NaN,NaN)];
    end
    for method=["HomoML","RepDiagPopulation","RepDiagFinite6","RepCovFinite6"]
      MU=zeros(numel(Z.Conditions),nl);VV=MU;
      for j=1:nl
       switch method
         case "HomoML",V=zeros(numel(S.Conditions));
         case "RepDiagPopulation",V=diag(diag(S.ShrunkCovariance(:,:,j)))/S.R;
         case "RepDiagFinite6",V=(1/S.R-1/6)*diag(diag(S.ShrunkCovariance(:,:,j)));
         case "RepCovFinite6",V=(1/S.R-1/6)*S.ShrunkCovariance(:,:,j);
       end
       m=h2_formal_fit(S.X,(S.Y(:,j)-S.YCenter(j))/S.YScale(j),V/S.YScale(j)^2,cfg);pr=h2_gp_core('predict',m,Z.X);pb=h2_gp_core('predict',m,Zbad.X);assert(isequaln(pr,pb));
       MU(:,j)=pr.Mean*S.YScale(j)+S.YCenter(j);VV(:,j)=pr.LatentVariance*S.YScale(j)^2;
       D=[D;diagRow(method,S.Locations(j),string(jsonencode(m.Theta')),m.Beta,sqrt(1e-10+exp(2*m.Theta(end))),S.YCenter(j),S.YScale(j),...
          m.ExitFlag,m.TotalIterations,m.TotalEvaluations,m.ProjectedGradientInf,m.KKTStationarityInf,m.NLL,m.InitialExit,m.InitialNLL,m.InitialProjectedGradient,...
          m.ElapsedSeconds,sum(m.ActiveLower),sum(m.ActiveUpper),m.OptimizerCalls,m.NumericalWarning,m.ContinuationAccepted,pr.MinimumRawVariance,norm(m.Gradient,Inf))];
      end
      rows=base;rows.Method=repmat(method,height(base),1);rows.PredLogDamage=MU(:);rows.LatentVariance=VV(:);P=[P;rows];
    end
    writetable(P,fullfile(stage,'Condition_Predictions.csv'));writetable(D,fullfile(stage,'Model_Parameters.csv'));
    info=struct('Unit',unit,'TaskID',tasks.TaskID(ti),'Worker',worker,'Partition',p,'Budget',b,'Repetition',r,'OuterFold',fold,...
      'Target',target,'Arm',arm,'R',S.R,'TrainingConditions',numel(S.Conditions),'TestConditions',numel(Z.Conditions),'Channels',nl,...
      'PurchasedCases',numel(purchases),'UniquePredictionRows',height(P),'ExpandedCasePredictionRows',height(P)*6,'PrimaryScalarFits',nl*5,...
      'NumericalWarnings',sum(D.NumericalWarning),'OptimizerCalls',sum(D.OptimizerCalls)+nl,...
      'MaximumProjectedGradient',max(D.ProjectedGradientInf,[],'omitnan'),'OriginalComparatorMaxDifference',bridge,...
      'PurchasedBoundaryPassed',true,'PredictorTargetRejectionPassed',true,'UnpurchasedRowRejectionPassed',true,'PoisonTestPassed',true,...
      'ElapsedSeconds',toc(ut),'ExecutionIdentity',F.ExecutionIdentity);
    writeJSON(fullfile(stage,'Unit.json'),info);payload=["PurchasedCases.csv","Noise_Estimates.csv","Condition_Predictions.csv","Model_Parameters.csv","Unit.json"];
    H=struct('File',{},'Bytes',{},'SHA256',{});for z=1:numel(payload),f=dir(fullfile(stage,payload(z)));H(z)=struct('File',payload(z),'Bytes',f.bytes,'SHA256',dt_sha256(fullfile(stage,payload(z))));end
    writeJSON(fullfile(stage,'Complete.json'),struct('Passed',true,'Unit',unit,'ExecutionIdentity',F.ExecutionIdentity,'Payload',H));
    validateUnit(stage,F.ExecutionIdentity);assert(startsWith(string(java.io.File(dest).getCanonicalPath()),string(java.io.File(out).getCanonicalPath())+filesep));movefile(stage,dest);
    newUnits=newUnits+1;fitCount=fitCount+nl*5;warnCount=warnCount+info.NumericalWarnings;optimizerCalls=optimizerCalls+info.OptimizerCalls;
   end
  end
 end
 writeJSON(fullfile(root,'logs',sprintf('Worker_%d_Progress.json',worker)),struct('Worker',worker,'CompletedTask',tasks.TaskID(ti),...
    'NewUnits',newUnits,'ReusedUnits',reused,'NewPrimaryScalarFits',fitCount,'OptimizerCalls',optimizerCalls,'NumericalWarnings',warnCount,'ElapsedSeconds',toc(started),'Complete',false));
 fprintf('WORKER %d TASK %d COMPLETE; units %d reused %d fits %d warnings %d elapsed %.1fs\n',worker,tasks.TaskID(ti),newUnits,reused,fitCount,warnCount,toc(started));
end
verifyFrozen(root,F);writeJSON(fullfile(root,'logs',sprintf('Worker_%d_Complete.json',worker)),struct('Passed',true,'Worker',worker,...
 'Tasks',height(tasks),'NewUnits',newUnits,'ReusedUnits',reused,'NewPrimaryScalarFits',fitCount,'OptimizerCalls',optimizerCalls,...
 'NumericalWarnings',warnCount,'ElapsedSeconds',toc(started),'ExecutionIdentity',F.ExecutionIdentity));
fprintf('WORKER %d FINISHED %.1fs\n',worker,toc(started));
end
function D=diagRow(method,loc,params,beta,sigma,center,scale,exitflag,it,fe,pg,kkt,nll,iexit,inll,ipg,seconds,lo,hi,calls,warning,accepted,minvar,grad)
D=table(method,loc,params,beta,sigma,center,scale,exitflag,it,fe,pg,kkt,nll,iexit,inll,ipg,seconds,lo,hi,calls,logical(warning),logical(accepted),minvar,grad,...
 'VariableNames',{'Method','LocationID','Parameters','Beta','NuggetSD','ResponseCenter','ResponseScale','ExitFlag','Iterations','FunctionEvaluations',...
 'ProjectedGradientInf','KKTStationarityInf','NegativeLogLikelihood','InitialExitFlag','InitialNLL','InitialProjectedGradient','FitSeconds',...
 'ActiveLowerCount','ActiveUpperCount','OptimizerCalls','NumericalWarning','ContinuationAccepted','MinimumRawLatentVariance','RawGradientInf'});
end
function checkSchedule(C,R,b,testCases)
assert(height(C)==b&&height(R)==b&&numel(unique(C.ConditionID))==36&&numel(unique(R.ConditionID))==18);
assert(all(ismember(unique(R.ConditionID),unique(C.ConditionID))));assert(isempty(intersect([C.CaseID;R.CaseID],testCases)));
for d=unique(C.DLC)',assert(sum(C.DLC==d)==sum(R.DLC==d));end
assert(isequal(sort(unique(C.ConditionID(C.IsCommonAnchor))),sort(unique(R.ConditionID(R.IsCommonAnchor)))));
assert(numel(unique(C.ConditionID(C.IsCommonAnchor)))==2&&all(ismember(unique(C.Seed),unique(R.Seed))));
end
function verifyFrozen(root,F)
p=fullfile(root,'protocol','Frozen_Identities.csv');assert(dt_sha256(p)==string(F.ExecutionIdentity));H=readtable(p,'TextType','string','Delimiter',',','ReadVariableNames',true,'VariableNamingRule','preserve');
for k=1:height(H),assert(dt_sha256(H.File(k))==H.SHA256(k),'H2:FrozenChanged','Frozen file changed: %s',H.File(k));end
end
function validateUnit(out,identity)
c=jsondecode(fileread(fullfile(out,'Complete.json')));assert(c.Passed&&string(c.ExecutionIdentity)==string(identity));
f=dir(out);names=sort(string({f(~[f.isdir]).name}));expected=sort([string({c.Payload.File}),"Complete.json"]);assert(isequal(names,expected));
for k=1:numel(c.Payload),p=fullfile(out,c.Payload(k).File);d=dir(p);assert(d.bytes==c.Payload(k).Bytes&&dt_sha256(p)==string(c.Payload(k).SHA256));end
end
function writeJSON(p,o),fid=fopen(p,'w','n','UTF-8');assert(fid>=0);c=onCleanup(@()fclose(fid));fprintf(fid,'%s',jsonencode(o,'PrettyPrint',true));end
