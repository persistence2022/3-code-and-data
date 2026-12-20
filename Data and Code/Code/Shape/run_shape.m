function run_shape(stage,workspaceRoot,researchRoot)
arguments
 stage (1,1) string
 workspaceRoot (1,1) string
 researchRoot (1,1) string
end
root=researchRoot;if ~isfolder(root),mkdir(root);end;maxNumCompThreads(2);
source=string(fileparts(mfilename('fullpath')));protocol=fullfile(source,'PROTOCOL.json');Pcfg=jsondecode(fileread(protocol));
addpath(fileparts(source));study_resume_guard(root,[source;fullfile(workspaceRoot,'Derived','ShapeInputs')]);
gate=struct('ProtocolSHA256',hashfile(protocol));codehash=hashfile(mfilename('fullpath')+".m");
analytic=pilotAnalytic();assert(all(analytic.Passed));writetable(analytic,fullfile(root,'AnalyticChecks.csv'));
out=fullfile(root,upperFirst(stage));if ~isfolder(out),mkdir(out);end
base=fullfile(workspaceRoot,'Derived','ShapeInputs');dirs=[fullfile(base,'Partition1'),fullfile(base,'Partition2'),fullfile(base,'Partition3')];
adds=fullfile(dirs,'AdditionalBaselinePredictions.csv');parts=["Partition1","Partition2","Partition3"];partRun=1:3;foldRun=1:5;if stage=="pilot",partRun=1;foldRun=1;end
allC={};allP={};allS={};allU={};allD={};started=tic;
for pa=partRun
 A=readtable(fullfile(dirs(pa),'OutputAblationPredictions.csv'),'TextType','string');A=A(A.Protocol=="NestedCondition"&ismember(A.Method,["IndependentLocationGP","LowRankGP"]),:);
 B=readtable(adds(pa),'TextType','string');B=B(B.Protocol=="NestedCondition"&B.Method=="Rank1GP",:);A=[A;B];
 M=readtable(fullfile(dirs(pa),'OutputAblationSplitManifest.csv'),'TextType','string');M=M(M.Protocol=="NestedCondition"&M.InnerFold==0,:);
 for ti=1:2
  targets=["My","Mz"];target=targets(ti);Q=A(A.Target==target&A.Method=="IndependentLocationGP",:);
  Q=sortrows(Q,{'CaseID','LocationID'});locations=unique(Q.LocationID,'sorted');cases=unique(Q.CaseID,'sorted');nc=numel(cases);nl=numel(locations);expected=[42,21];assert(nc==336&&nl==expected(ti));
  [~,ic]=ismember(Q.CaseID,cases);[~,il]=ismember(Q.LocationID,locations);assert(all(accumarray([ic,il],1,[nc,nl])==1,'all'));
  Z=accumarray([ic,il],log10(Q.Damage),[nc,nl]);assert(max(abs(log10(Q.Damage)-Q.LogDamage))<1e-12);
  [~,ia]=ismember(cases,Q.CaseID);E=Q(ia,{'CaseID','ConditionID','DLC','WindSpeed','InflowAngle','Duration','OuterFold'});scalar=mean(Z,2);shape=Z-scalar;
  reference=struct;
  for method=["IndependentLocationGP","LowRankGP","Rank1GP"]
   V=sortrows(A(A.Target==target&A.Method==method,:),{'CaseID','LocationID'});
   assert(isequal(Q(:,{'CaseID','ConditionID','LocationID','OuterFold','Damage','Duration'}),V(:,{'CaseID','ConditionID','LocationID','OuterFold','Damage','Duration'})));
   reference.(method)=reshape(V.PredLogDamage,nl,nc)';
  end
  for fold=foldRun
   unit=parts(pa)+"_"+target+"_F"+fold;udir=fullfile(out,unit);if ~isfolder(udir),mkdir(udir);end
   unitGate=fullfile(udir,'Completion.json');loaded=false;
   if isfile(unitGate)
    old=jsondecode(fileread(unitGate));loaded=old.Passed&&string(old.CodeSHA256)==codehash&&string(old.ProtocolSHA256)==gate.ProtocolSHA256;
    if loaded
     for ff=1:numel(old.Files),loaded=loaded&&isfile(fullfile(udir,old.Files(ff).Name))&&hashfile(fullfile(udir,old.Files(ff).Name))==string(old.Files(ff).SHA256);end
    end
   end
   if loaded
    C=readtable(fullfile(udir,'CaseMetrics.csv'),'TextType','string');PR=readtable(fullfile(udir,'Predictions.csv'),'TextType','string');ST=readtable(fullfile(udir,'TrainingProfiles.csv'),'TextType','string');U=readtable(fullfile(udir,'TrainingTestIdentity.csv'),'TextType','string');DG=readtable(fullfile(udir,'GPDiagnostics.csv'),'TextType','string');
   else
    T=M(M.Target==target&M.OuterFold==fold,:);tr=ismember(cases,T.CaseID(T.Role=="Train"));te=ismember(cases,T.CaseID(T.Role=="Test"));
    assert(all(tr|te)&&~any(tr&te));assert(isequal(find(te),find(E.OuterFold==fold)));assert(isempty(intersect(E.ConditionID(tr),E.ConditionID(te))));
    globalProfile=mean(shape(tr,:),1);dlcs=unique(E.DLC,'sorted');profile=zeros(numel(dlcs),nl);
    for di=1:numel(dlcs),mask=tr&E.DLC==dlcs(di);assert(any(mask));profile(di,:)=mean(shape(mask,:),1);end
    assert(max(abs(mean([globalProfile;profile],2)))<1e-12);
    [condition,first,ig]=unique(E.ConditionID(tr),'sorted');trainE=E(tr,:);trainE=trainE(first,:);aTrain=splitapply(@mean,scalar(tr),ig);
    counts=accumarray(ig,1);assert(all(counts==6));levels=unique(trainE.DLC,'sorted');X=envMatrix(trainE,levels);Xtest=envMatrix(E(te,:),levels);
    center=mean(aTrain);scale=std(aTrain);if scale<1e-9,scale=1;end;y=(aTrain-center)/scale;
    rng(Pcfg.GP.Seed+100*pa+10*ti+fold,'twister');lastwarn('');fitStart=tic;
    if std(y)<1e-9
     model=mean(y);apred=repmat(model,sum(te),1);replay=struct('Constant',true,'ConstantValue',model,'Center',center,'Scale',scale);
     sigma=NaN;logLikelihood=NaN;beta=model;params=[];
    else
     opts=statset('fitrgp');opts.MaxIter=Pcfg.GP.MaxIterations;
     model=fitrgp(X,y,'KernelFunction','ardsquaredexponential','BasisFunction','constant','FitMethod','exact','PredictMethod','exact',...
      'Standardize',true,'Sigma',max(.03,.08*std(y)),'SigmaLowerBound',1e-5,'Optimizer','quasinewton','OptimizerOptions',opts);
     apred=predict(model,Xtest);sigma=model.Sigma;logLikelihood=model.LogLikelihood;beta=model.Beta;params=model.KernelInformation.KernelParameters;
     replay=struct('Constant',false,'Center',center,'Scale',scale,'PredictorLocation',model.PredictorLocation,'PredictorScale',model.PredictorScale,...
      'KernelParameters',params,'Alpha',model.Alpha,'Beta',model.Beta,'Sigma',sigma,'XTrainRaw',X,'YTrainNormalized',y,'XTestRaw',Xtest);
    end
    fitSeconds=toc(fitStart);[warningMessage,warningID]=lastwarn;apred=apred*scale+center;assert(all(isfinite(apred)));
    meta=struct('ProtocolSHA256',gate.ProtocolSHA256,'CodeSHA256',codehash,'PartitionLabel',parts(pa),'Target',target,'OuterFold',fold,'TrainingCases',cases(tr),'TestingCases',cases(te));
    replay.Metadata=meta;writejson(fullfile(udir,'GPReplay.json'),replay);save(fullfile(udir,'Model.mat'),'model','meta','globalProfile','profile','dlcs','locations','center','scale','-v7.3');
    nm=["IndependentLocationGP","LowRankGP","Rank1GP","GlobalShapeScalarGP","DLCShapeScalarGP","GlobalShapeOracle","DLCShapeOracle"];
    [~,idlc]=ismember(E.DLC(te),dlcs);predictions=cat(3,reference.IndependentLocationGP(te,:),reference.LowRankGP(te,:),reference.Rank1GP(te,:),...
     apred+globalProfile,apred+profile(idlc,:),scalar(te)+globalProfile,scalar(te)+profile(idlc,:));
    C=table;PR=table;testIDs=find(te);
    for mi=1:numel(nm)
     for ci=1:numel(testIDs)
      idx=testIDs(ci);truth=Z(idx,:);pred=predictions(ci,:,mi);ahat=mean(pred);ad=ahat-scalar(idx);sd=(pred-ahat)-shape(idx,:);mse=mean((pred-truth).^2);amp=ad^2;sh=mean(sd.^2);cross=2*ad*mean(sd);
      assert(abs(mse-amp-sh)<1e-11&&abs(cross)<1e-11);d=10.^truth;p=10.^pred;[recall,regret,k]=rankMetrics(d,pred,locations);
      row=table(parts(pa),target,fold,E.CaseID(idx),E.ConditionID(idx),E.DLC(idx),E.Duration(idx),nm(mi),mi>=6,nl,...
       mse,amp,sh,cross,sum(abs(d-p)),sum(d),sum(abs(d-p))/E.Duration(idx),sum(d)/E.Duration(idx),k,recall,regret,scalar(idx),ahat,...
       'VariableNames',{'PartitionLabel','Target','OuterFold','CaseID','ConditionID','DLC','Duration','Method','OracleDiagnostic','NLocations','LogMSE','AmplitudeMSE','ShapeMSE','CrossTerm','SAE','SumDamage','SAERate','SumDamageRate','TopK','TopKRecall','Top1Regret','TrueLogAmplitude','PredLogAmplitude'});
      C=[C;row];
      pr=repmat(row(:,1:9),nl,1);pr.LocationID=locations;pr.Damage=d';pr.LogDamage=truth';pr.PredLogDamage=pred';PR=[PR;pr];
     end
    end
    ST=table;for pi=1:numel(dlcs)+1
     if pi==1,lev="Global";b=globalProfile;numTrain=sum(tr);else,lev=dlcs(pi-1);b=profile(pi-1,:);numTrain=sum(tr&E.DLC==lev);end
     z=table(repmat(parts(pa),nl,1),repmat(target,nl,1),repmat(fold,nl,1),repmat(lev,nl,1),locations,b',repmat(numTrain,nl,1),...
      'VariableNames',{'PartitionLabel','Target','OuterFold','ProfileDLC','LocationID','LogShape','TrainCases'});ST=[ST;z];
    end
    U=table(parts(pa),target,fold,sum(tr),sum(te),numel(unique(E.ConditionID(tr))),numel(unique(E.ConditionID(te))),true,...
     'VariableNames',{'PartitionLabel','Target','OuterFold','TrainCases','TestCases','TrainConditions','TestConditions','SeparatedAndMatched'});
    DG=table(parts(pa),target,fold,numel(condition),fitSeconds,sigma,logLikelihood,center,scale,string(warningID),string(warningMessage),...
     'VariableNames',{'PartitionLabel','Target','OuterFold','TrainingConditions','FitSeconds','Sigma','LogLikelihood','OutputCenter','OutputScale','WarningID','WarningMessage'});
    writetable(C,fullfile(udir,'CaseMetrics.csv'));writetable(PR,fullfile(udir,'Predictions.csv'));writetable(ST,fullfile(udir,'TrainingProfiles.csv'));writetable(U,fullfile(udir,'TrainingTestIdentity.csv'));writetable(DG,fullfile(udir,'GPDiagnostics.csv'));
    names=["CaseMetrics.csv","Predictions.csv","TrainingProfiles.csv","TrainingTestIdentity.csv","GPDiagnostics.csv","GPReplay.json","Model.mat"];files=struct('Name',{},'SHA256',{});for ff=1:numel(names),files(ff).Name=names(ff);files(ff).SHA256=hashfile(fullfile(udir,names(ff)));end
    writejson(unitGate,struct('Passed',true,'ProtocolSHA256',gate.ProtocolSHA256,'CodeSHA256',codehash,'Files',files));
   end
   allC{end+1}=C;allP{end+1}=PR;allS{end+1}=ST;allU{end+1}=U;allD{end+1}=DG;
   fprintf('SpatialProfiles %s %s done, %d case-method rows; cached=%d\n',stage,unit,height(C),loaded);
  end
 end
end
C=vertcat(allC{:});PR=vertcat(allP{:});writetable(C,fullfile(out,'CaseMetrics.csv'));writetable(PR,fullfile(out,'Predictions.csv'));writetable(vertcat(allS{:}),fullfile(out,'TrainingProfiles.csv'));writetable(vertcat(allU{:}),fullfile(out,'TrainingTestIdentity.csv'));writetable(vertcat(allD{:}),fullfile(out,'GPDiagnostics.csv'));
if stage=="formal"
 assert(numel(allU)==30&&height(PR)==444528&&height(C)==14112);summarize(C,out);bootstrap(C,out,Pcfg.Bootstrap.Replicates,Pcfg.Bootstrap.Seed);
end
record=struct('Passed',true,'AnalysisID','SpatialProfiles','Stage',stage,'ProtocolSHA256',gate.ProtocolSHA256,'CodeSHA256',codehash,'Units',numel(allU),'PredictionRows',height(PR),'CaseMetricRows',height(C),'MaxIdentityResidual',max(abs(C.LogMSE-C.AmplitudeMSE-C.ShapeMSE)),'MaxAbsCrossTerm',max(abs(C.CrossTerm)),'ElapsedSeconds',toc(started));
writejson(fullfile(root,"SpatialProfiles_"+upperFirst(stage)+"Completion.json"),record);disp(record);
end
function R=pilotAnalytic()
b=[-2,-1,0,1,2];a=[-3;-2;-1];Z=a+b;Zp=(a+.2)+b;e=Zp-Z;ad=mean(Zp,2)-mean(Z,2);ss=(Zp-mean(Zp,2))-(Z-mean(Z,2));
v=[max(abs(mean(e.^2,2)-ad.^2-mean(ss.^2,2))),max(abs(mean(ss.^2,2))),max(abs(mean(e.^2,2)-.04))];
Z2=Z+[1,-1,0,0,0];oracle=mean(Z2,2)+b;v(end+1)=max(abs(mean((oracle-Z2).^2,2)-.4));
[rec,reg,k]=rankMetrics([1,1,1,1,1],[0,0,0,0,0],["b","a","c","d","e"]');v(end+1)=abs(rec-1)+abs(reg)+abs(k-1);
R=table(["Orthogonal decomposition";"Exactly separable zero shape error";"Known scalar offset MSE";"Changing shape oracle residual";"Deterministic exact ties"],v',v'<1e-12,'VariableNames',{'Check','MaxAbsError','Passed'});
end
function X=envMatrix(E,levels)
assert(all(ismember(E.DLC,levels)));X=[E.WindSpeed,E.InflowAngle];for j=1:numel(levels),X=[X,double(E.DLC==levels(j))];end
end
function [rec,reg,k]=rankMetrics(d,p,locations)
d=d(:);p=p(:);locations=locations(:);k=ceil(.1*numel(d));T=table(-d,locations,(1:numel(d))','VariableNames',{'Value','LocationID','Index'});T=sortrows(T,{'Value','LocationID'});truth=T.Index;
T=table(-p,locations,(1:numel(d))','VariableNames',{'Value','LocationID','Index'});T=sortrows(T,{'Value','LocationID'});pred=T.Index;rec=numel(intersect(truth(1:k),pred(1:k)))/k;reg=(max(d)-d(pred(1)))/max(d);
end
function summarize(C,out)
[g,U]=findgroups(C(:,{'PartitionLabel','Target','Method','OracleDiagnostic'}));rows={};
for i=1:height(U)
 X=C(g==i,:);dlcs=unique(X.DLC);per=zeros(numel(dlcs),8);
 for d=1:numel(dlcs)+1
  if d<=numel(dlcs),Q=X(X.DLC==dlcs(d),:);scope="DLC";dlc=dlcs(d);else,Q=X;scope="ArchiveCase";dlc="All";end
  val=metrics(Q);if d<=numel(dlcs),per(d,:)=val;end
  R=U(i,:);R.Scope=scope;R.DLC=dlc;R.Cases=height(Q);R.Conditions=numel(unique(Q.ConditionID));R=[R,array2table(val,'VariableNames',metricNames())];rows{end+1}=R;
 end
 val=mean(per,1);val(2)=sqrt(val(1));R.Scope="DLCEqual";R{:,9:end}=val;rows{end+1}=R;
end
E=vertcat(rows{:});writetable(E,fullfile(out,'EndpointMetrics.csv'));Q=table;
for method=["GlobalShapeScalarGP","DLCShapeScalarGP","GlobalShapeOracle","DLCShapeOracle"]
 for ref=["IndependentLocationGP","LowRankGP","Rank1GP"]
  keys={'PartitionLabel','Target','Scope','DLC'};A=sortrows(E(E.Method==method,:),keys);B=sortrows(E(E.Method==ref,:),keys);assert(isequal(A(:,keys),B(:,keys)));R=A(:,keys);R.Method=repmat(method,height(A),1);R.Reference=repmat(ref,height(A),1);
  for name=string(metricNames()),R.(name+"Delta")=A.(name)-B.(name);end
  R.LogRMSERelativeChange=(A.LogRMSE-B.LogRMSE)./B.LogRMSE;R.WAPERelativeChange=(A.WAPE-B.WAPE)./B.WAPE;Q=[Q;R];
 end
end
writetable(Q,fullfile(out,'PairedContrasts.csv'));
end
function val=metrics(Q)
v=mean(Q.LogMSE);val=[v,sqrt(v),mean(Q.AmplitudeMSE),mean(Q.ShapeMSE),sum(Q.SAE)/sum(Q.SumDamage),sum(Q.SAERate)/sum(Q.SumDamageRate),mean(Q.TopKRecall),mean(Q.Top1Regret)];
end
function n=metricNames()
n={'LogMSE','LogRMSE','AmplitudeMSE','ShapeMSE','WAPE','DamageRateWAPE','TopKRecall','Top1Regret'};
end
function bootstrap(C,out,nboot,seed)
pairs=["GlobalShapeScalarGP","Rank1GP";"DLCShapeScalarGP","Rank1GP";"GlobalShapeScalarGP","LowRankGP";"DLCShapeScalarGP","LowRankGP";"GlobalShapeOracle","Rank1GP";"DLCShapeOracle","Rank1GP";"DLCShapeOracle","GlobalShapeOracle"];
parts=unique(C.PartitionLabel,'stable');rows={};drawrows={};rng(seed,'twister');
for pa=1:numel(parts)
 base=C(C.PartitionLabel==parts(pa)&C.Target=="My"&C.Method=="Rank1GP",:);[cond,ia]=unique(base.ConditionID,'sorted');dlc=base.DLC(ia);dlcs=unique(dlc,'sorted');W=zeros(numel(cond),nboot);
 for d=1:numel(dlcs)
  ix=find(dlc==dlcs(d));ids=ix(randi(numel(ix),numel(ix),nboot));for j=1:nboot,W(:,j)=W(:,j)+accumarray(ids(:,j),1,[numel(cond),1]);end
 end
 names="C"+(1:numel(cond));writetable(array2table(W','VariableNames',cellstr(names)),fullfile(out,parts(pa)+"_BootstrapWeights.csv"));writetable(table(names',cond,dlc,'VariableNames',{'WeightColumn','ConditionID','DLC'}),fullfile(out,parts(pa)+"_BootstrapConditions.csv"));W=[ones(numel(cond),1),W];
 for target=["My","Mz"]
  for cp=1:size(pairs,1)
   vals=zeros(nboot+1,8,2);
   for arm=1:2
    X=C(C.PartitionLabel==parts(pa)&C.Target==target&C.Method==pairs(cp,arm),:);[gg,cc]=findgroups(X.ConditionID);assert(isequal(cc,cond));
    m=splitapply(@mean,X.LogMSE,gg);am=splitapply(@mean,X.AmplitudeMSE,gg);sh=splitapply(@mean,X.ShapeMSE,gg);sa=splitapply(@sum,X.SAE,gg);sd=splitapply(@sum,X.SumDamage,gg);sr=splitapply(@sum,X.SAERate,gg);dr=splitapply(@sum,X.SumDamageRate,gg);rk=splitapply(@mean,X.TopKRecall,gg);rg=splitapply(@mean,X.Top1Regret,gg);
    M=(m'*W)./sum(W,1);vals(:,:,arm)=[M',sqrt(M'),(am'*W./sum(W,1))',(sh'*W./sum(W,1))',(sa'*W./(sd'*W))',(sr'*W./(dr'*W))',(rk'*W./sum(W,1))',(rg'*W./sum(W,1))'];
   end
   delta=vals(:,:,1)-vals(:,:,2);rel=[delta(:,2)./vals(:,2,2),delta(:,5)./vals(:,5,2)];delta=[delta,rel];dn=[string(metricNames())+"Delta","LogRMSERelativeChange","WAPERelativeChange"];
   R=table(parts(pa),target,pairs(cp,1),pairs(cp,2),nboot,seed,'VariableNames',{'PartitionLabel','Target','Method','Reference','NBootstrap','Seed'});
   for j=1:numel(dn),R.(dn(j))=delta(1,j);R.(dn(j)+"Lo")=prctile(delta(2:end,j),2.5);R.(dn(j)+"Hi")=prctile(delta(2:end,j),97.5);end
   rows{end+1}=R;D=repmat(R(:,1:4),nboot,1);D.BootstrapID=(1:nboot)';D=[D,array2table(delta(2:end,:),'VariableNames',cellstr(dn))];drawrows{end+1}=D;
  end
 end
end
writetable(vertcat(rows{:}),fullfile(out,'ConditionBootstrap.csv'));writetable(vertcat(drawrows{:}),fullfile(out,'ConditionBootstrap_Draws.csv'));
end
function x=upperFirst(s),x=upper(extractBefore(s,2))+extractAfter(s,1);end
function writejson(path,value),fid=fopen(path,'w','n','UTF-8');assert(fid>=0);clean=onCleanup(@()fclose(fid));fprintf(fid,'%s',jsonencode(value,'PrettyPrint',true));end
function h=hashfile(path),fid=fopen(path,'rb');assert(fid>=0);c=onCleanup(@()fclose(fid));md=java.security.MessageDigest.getInstance('SHA-256');while ~feof(fid),md.update(fread(fid,1048576,'*uint8'));end;h=lower(join(compose('%02x',typecast(md.digest(),'uint8')),''));end
