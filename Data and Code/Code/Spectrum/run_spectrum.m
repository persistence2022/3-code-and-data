function run_spectrum(stage,projectRoot,root)
arguments
 stage (1,1) string {mustBeMember(stage,["pilot","formal"])}
 projectRoot (1,1) string
 root (1,1) string
end
assert(strcmp(version('-release'),'2024b'));maxNumCompThreads(2);
source=fileparts(mfilename('fullpath'));protocol=fullfile(source,'PROTOCOL.json');PH=sha(protocol);cfg=jsondecode(fileread(protocol));CH=sha(mfilename('fullpath')+".m");
addpath(fileparts(source));study_resume_guard(root,[string(source);fullfile(projectRoot,'Derived','Spectra','AnalysisRows.csv');fullfile(projectRoot,'Derived','OuterAssignments.csv');fullfile(projectRoot,'Derived','SpectrumReference')]);
out=root;if ~isfolder(out),mkdir(out);end;timer=tic;B=mathChecks(cfg);assert(all(B.Passed));
T=readtable(fullfile(projectRoot,'Derived','Spectra','AnalysisRows.csv'),'TextType','string');
O=readtable(fullfile(projectRoot,'Derived','OuterAssignments.csv'),'TextType','string');
if stage=="pilot",parts=1;folds=1;dest=fullfile(out,'Pilot');else,parts=1:2;folds=1:5;dest=fullfile(out,'Formal');end
if ~isfolder(dest),mkdir(dest);end
completed=0;allModels=0;allRows=0;maxBinding=0;
for part=parts,for fold=folds,for target=["My","Mz"],for scale=["PeakToPeak","CycleRMS"]
 unit=sprintf('P%d_F%d_%s_%s',part,fold,target,scale);u=fullfile(dest,unit);prior=fullfile(projectRoot,'Derived','SpectrumReference',unit);
 if isfile(fullfile(u,'Complete.json'))
  q=jsondecode(fileread(fullfile(u,'Complete.json')));assert(q.Passed&&string(q.ProtocolSHA256)==PH&&string(q.CodeSHA256)==CH&&string(q.InputManifestSHA256)==PH);verifyOutputs(u);
  completed=completed+1;allModels=allModels+q.Models;allRows=allRows+q.Predictions;maxBinding=max(maxBinding,q.MaximumBindingDifference);fprintf('RESUME %s\n',unit);continue
 end
 if ~isfolder(u),mkdir(u);end;ut=tic;
 D=T(T.Target==target,:);testCases=O.CaseID(O.Partition==part&O.OuterFold==fold);test=ismember(D.CaseID,testCases);
 tr=D(~test,:);te=D(test,:);assert(isempty(intersect(tr.ConditionID,te.ConditionID)));
 inner=readtable(fullfile(prior,'InnerConditions.csv'),'TextType','string');
 assert(isequal(sort(unique(tr.ConditionID)),sort(inner.ConditionID)));writetable(inner,fullfile(u,'InnerConditions.csv'));
 M=unique(D(:,{'CaseID','ConditionID','DLC'}),'rows');M.Role=repmat("Train",height(M),1);M.Role(ismember(M.CaseID,testCases))="Test";writetable(M,fullfile(u,'CaseMembership.csv'));
 preds={};selections={};coefficients={};transforms={};metadata={};fits=struct([]);ni=0;
 for loc=unique(D.LocationID,'stable')'
  a=tr(tr.LocationID==loc,:);b=te(te.LocationID==loc,:);[found,ix]=ismember(a.ConditionID,inner.ConditionID);assert(all(found));inn=inner.InnerFold(ix);X=raw(a,scale);Z=raw(b,scale);
  for mi=1:numel(cfg.Models)
   model=cfg.Models(mi);name=string(model.Name);grid=cfg.Training.Lambda(:);scores=zeros(numel(grid),1);sf=zeros(numel(grid),3);
   for li=1:numel(grid)
    err=[];
    for g=1:3
     it=inn~=g;iv=~it;fit=train(X(it,:),a.LogRate(it),a.DLC(it),grid(li),model);
     ev=predict(fit,X(iv,:),a.DLC(iv))-a.LogRate(iv);sf(li,g)=mean(ev.^2);err=[err;ev.^2];
    end
    scores(li)=mean(err);
   end
   [~,chosen]=min(scores);fit=train(X,a.LogRate,a.DLC,grid(chosen),model);yr=predict(fit,Z,b.DLC);yp=yr+log10(b.Duration);
   P=b(:,{'CaseID','ConditionID','DLC','LocationID','Member','Azimuth','Height','StationIndex','Duration','Damage','LogDamage','LogRate'});
   P.Partition=repmat(part,height(P),1);P.OuterFold=repmat(fold,height(P),1);P.Target=repmat(target,height(P),1);P.Scale=repmat(scale,height(P),1);P.Model=repmat(name,height(P),1);P.PredictedLogRate=yr;P.PredictedLogDamage=yp;P.Residual=yp-P.LogDamage;P.Lambda=repmat(grid(chosen),height(P),1);preds{end+1}=P;
   selections{end+1}=table(repmat(loc,numel(grid),1),repmat(name,numel(grid),1),grid,scores,sf(:,1),sf(:,2),sf(:,3),(1:numel(grid))'==chosen,...
    'VariableNames',{'LocationID','Model','Lambda','InnerPooledMSE','Fold1MSE','Fold2MSE','Fold3MSE','Selected'});
   nt=numel(fit.beta);nc=size(fit.Exponents,1);nl=numel(fit.Levels);terms=["Intercept";"DLC="+fit.Levels(2:end);"Term"+(1:nc)'];
   coefficients{end+1}=table(repmat(loc,nt,1),repmat(name,nt,1),terms,[zeros(nl,1);(1:nc)'],fit.beta,[nan(nl,1);fit.TermMean(:)],[nan(nl,1);fit.TermSD(:)],...
    'VariableNames',{'LocationID','Model','Term','TermIndex','Coefficient','TrainingMean','TrainingSD'});
   transforms{end+1}=table(repmat(loc,numel(fit.Active),1),repmat(name,numel(fit.Active),1),fit.Active(:),fit.BaseMean(:),fit.BaseSD(:),...
    'VariableNames',{'LocationID','Model','VariableIndex','BaseMean','BaseSD'});
   metadata{end+1}=table(loc,name,numel(a.LogRate),nc,nl,grid(chosen),scores(chosen),fit.TrainRMSE,fit.EffectiveDF,fit.EffectiveDF-nl,fit.DesignRank,fit.ConditionNumber,...
    'VariableNames',{'LocationID','Model','TrainingRows','ContinuousTerms','DLCColumns','Lambda','SelectedInnerMSE','TrainingRMSE','EffectiveDF','ContinuousEffectiveDF','DesignRank','PenalizedConditionNumber'});
   ni=ni+1;fits(ni).LocationID=loc;fits(ni).Model=name;fits(ni).Fit=fit;
  end
 end
 P=vertcat(preds{:});oldP=readtable(fullfile(prior,'Predictions.csv'),'TextType','string');binding=0;
 for pair=["L1_A1","A1";"L2_A2_3","A2_3"]'
  x=P(P.Model==pair(1),:);y=oldP(oldP.Model==pair(2),:);kx=x.CaseID+"|"+x.LocationID;ky=y.CaseID+"|"+y.LocationID;[found,ix]=ismember(kx,ky);assert(all(found)&&height(x)==height(y));
  e=max(abs(x.PredictedLogDamage-y.PredictedLogDamage(ix)));binding=max(binding,e);assert(e<1e-9&&all(x.Lambda==y.Lambda(ix)),'H1:BindingMismatch');
 end
 writetable(P,fullfile(u,'Predictions.csv'));writetable(vertcat(selections{:}),fullfile(u,'Selection.csv'));writetable(vertcat(coefficients{:}),fullfile(u,'Coefficients.csv'));writetable(vertcat(transforms{:}),fullfile(u,'Transforms.csv'));writetable(vertcat(metadata{:}),fullfile(u,'FitMetadata.csv'));save(fullfile(u,'Models.mat'),'fits','-v7');
 saveManifest(u);
 q=struct('Passed',true,'ProtocolSHA256',PH,'CodeSHA256',CH,'InputManifestSHA256',PH,'Partition',part,'OuterFold',fold,'Target',target,'Scale',scale,'Models',ni,'Predictions',height(P),'MaximumBindingDifference',binding,'Seconds',toc(ut));
 writejson(q,fullfile(u,'Complete.json'));completed=completed+1;allModels=allModels+ni;allRows=allRows+height(P);maxBinding=max(maxBinding,binding);fprintf('COMPLETE %s %d fits %d predictions %.2fs\n',unit,ni,height(P),toc(ut));
end,end,end,end
expectedUnits=40;expectedModels=6300;expectedRows=423360;if stage=="pilot",expectedUnits=4;expectedModels=630;expectedRows=height(T(ismember(T.CaseID,O.CaseID(O.Partition==1&O.OuterFold==1)),:))*10;end
assert(completed==expectedUnits&&allModels==expectedModels&&allRows==expectedRows);
writejson(struct('Passed',true,'Stage',stage,'ProtocolSHA256',PH,'CodeSHA256',CH,'InputManifestSHA256',PH,'Units',completed,'Models',allModels,'Predictions',allRows,'MaximumBindingDifference',maxBinding,'ModelSelectionChangedAfterPilot',false,'Seconds',toc(timer)),fullfile(out,'H1_'+upperFirst(stage)+'.json'));
end
function X=raw(T,scale)
if scale=="PeakToPeak",R=T.PeakToPeak;P=T.P3;else,R=T.CycleRMS;P=T.P3_RMS;end
X=log10([R,T.CycleRate,P]);assert(all(isfinite(X),'all'));
end
function fit=train(X,y,dlc,lambda,model)
fit.Exponents=double(model.Exponents);fit.Active=find(any(fit.Exponents~=0,1));A=X(:,fit.Active);
if model.BaseStandardization,fit.BaseMean=mean(A,1);fit.BaseSD=std(A,0,1);fit.BaseSD(fit.BaseSD<1e-12)=1;else,fit.BaseMean=zeros(1,numel(fit.Active));fit.BaseSD=ones(1,numel(fit.Active));end
B=expand((A-fit.BaseMean)./fit.BaseSD,fit.Exponents(:,fit.Active));
fit.TermMean=mean(B,1);fit.TermSD=std(B,0,1);fit.TermSD(fit.TermSD<1e-12)=1;Z=(B-fit.TermMean)./fit.TermSD;
fit.Levels=unique(dlc);U=dummies(dlc,fit.Levels);A=[U Z];G=A'*A/numel(y);pen=diag([zeros(1,size(U,2)),ones(1,size(Z,2))]);system=G+lambda*pen;
fit.beta=system\(A'*y/numel(y));fit.Lambda=lambda;fit.EffectiveDF=trace(system\G);fit.DesignRank=rank(A);fit.ConditionNumber=cond(system);fit.TrainRMSE=sqrt(mean((A*fit.beta-y).^2));
end
function y=predict(fit,X,dlc)
B=expand((X(:,fit.Active)-fit.BaseMean)./fit.BaseSD,fit.Exponents(:,fit.Active));Z=(B-fit.TermMean)./fit.TermSD;y=[dummies(dlc,fit.Levels),Z]*fit.beta;
end
function B=expand(X,E)
B=ones(size(X,1),size(E,1));for j=1:size(E,1),for k=1:size(E,2),if E(j,k),B(:,j)=B(:,j).*X(:,k).^E(j,k);end,end,end
end
function U=dummies(dlc,levels)
assert(all(ismember(dlc,levels)));U=ones(numel(dlc),1);for k=2:numel(levels),U=[U,double(dlc==levels(k))];end
end
function B=mathChecks(cfg)
B=table(strings(0,1),zeros(0,1),zeros(0,1),false(0,1),'VariableNames',{'Check','Error','Tolerance','Passed'});
X=[2 3 4;-1 2 .5];m=cfg.Models(3);actual=expand(X,m.Exponents);expected=[2 3 4 6 9 8 12 18 27;-1 2 1 -2 4 -1 2 -4 8];B=[B;check("Two-variable complete cubic has nine correct monomials",max(abs(actual-expected),[],'all'),0)];
a=cfg.Models(4);assert(size(a.Exponents,1)==9&&size(unique(a.Exponents,'rows'),1)==9&&all(sum(a.Exponents,2)<=2));
assert(isequal(cfg.Models(5).Exponents(1:9,:),cfg.Models(3).Exponents));
B=[B;check("Quadratic term count and cubic-plus-shape nesting",0,0)];
x=[linspace(-1,1,60)',sin((1:60)'),cos((1:60)')];y=2+x(:,1)-.4*x(:,2)+.2*x(:,1).^2;d=repmat(["DLC1";"DLC2";"DLC3"],20,1);
f=train(x,y,d,1e-4,m);g=train(x+[3 -5 2],y,d,1e-4,m);e=max(abs(predict(f,x,d)-predict(g,x+[3 -5 2],d)));B=[B;check("Polynomial input translation invariance after training centering",e,1e-10)];
g=train(x,y+7,d,1e-4,m);e=max(abs(predict(g,x,d)-predict(f,x,d)-7));B=[B;check("Unpenalized DLC intercept response translation",e,1e-10)];
end
function q=check(name,value,tol),q=table(string(name),value,tol,value<=tol,'VariableNames',{'Check','Error','Tolerance','Passed'});assert(q.Passed,name);end
function verifyInputs(I,project),for k=1:height(I),assert(sha(fullfile(project,I.File(k)))==I.SHA256(k),'H1:SourceChanged');end,end
function saveManifest(folder)
D=dir(folder);D=D(~[D.isdir]);names=string({D.name})';names=names(~ismember(names,["OutputHashes.csv","Complete.json"]));hashes=arrayfun(@(x)sha(fullfile(folder,x)),names);writetable(table(names,hashes,'VariableNames',{'File','SHA256'}),fullfile(folder,'OutputHashes.csv'));
end
function verifyOutputs(folder),M=readManifest(fullfile(folder,'OutputHashes.csv'));for k=1:height(M),assert(sha(fullfile(folder,M.File(k)))==M.SHA256(k));end,end
function M=readManifest(path),opts=delimitedTextImportOptions('NumVariables',2,'Delimiter',',','DataLines',[2 Inf],'VariableNames',{'File','SHA256'},'VariableTypes',{'string','string'});M=readtable(path,opts);end
function h=sha(path),fid=fopen(path,'rb');assert(fid>=0);c=onCleanup(@()fclose(fid));x=fread(fid,inf,'*uint8');md=java.security.MessageDigest.getInstance('SHA-256');md.update(x);h=lower(string(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[])));end
function writejson(q,path),fid=fopen(path,'w','n','UTF-8');fprintf(fid,'%s',jsonencode(q,'PrettyPrint',true));fclose(fid);end
function s=upperFirst(s),s=upper(extractBefore(s,2))+extractAfter(s,1);end
