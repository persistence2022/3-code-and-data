function run_mechanical(project,out)
if nargin<1, project=fileparts(fileparts(fileparts(mfilename('fullpath')))); end
source=fileparts(mfilename('fullpath'));if nargin<2,out=tempname;end
if ~exist(out,'dir'),mkdir(out);end
prot=fullfile(source,'PROTOCOL.json');
P=jsondecode(fileread(prot));
for part=P.partitions', for fold=P.outer_folds'
unit=fullfile(out,sprintf('P%d_F%d',part,fold));if ~exist(unit,'dir'),mkdir(unit);end
rows=fullfile(project,P.source_rows); folds=fullfile(project,P.source_folds);
before=[sha(rows);sha(folds);sha(prot)];
T=readtable(rows,'TextType','string'); O=readtable(folds,'TextType','string');
O=O(O.Partition==part,:); assert(height(O)==336);
assert(height(unique(T(:,{'Target','CaseID','LocationID'}),'rows'))==height(T));
G=findgroups(O.ConditionID); assert(all(splitapply(@(x)max(x)-min(x),O.OuterFold,G)==0));
testIDs=O.CaseID(O.OuterFold==fold); trainIDs=O.CaseID(O.OuterFold~=fold);
assert(isempty(intersect(O.ConditionID(O.OuterFold==fold),O.ConditionID(O.OuterFold~=fold))));
models=string(P.moment_models)'; R=table(); F=cell(252,1); fi=0;
assert(max(abs(log10(T.MomentRate3)-(log10(T.CycleRate)+3*log10(T.PeakToPeak)+log10(T.P3))))<1e-10);
assert(max(abs(log10(T.MomentRate3)-3*log10(T.MomentRate3.^(1/3))))<1e-10);
for target=["My","Mz"]
 D=T(T.Target==target,:); locations=sort(unique(D.LocationID));
 for loc=locations'
  A=D(D.LocationID==loc & ismember(D.CaseID,trainIDs),:);
  B=D(D.LocationID==loc & ismember(D.CaseID,testIDs),:);
  assert(height(A)+height(B)==336 && ~isempty(A) && ~isempty(B));
  levels=sort(unique(A.DLC)); assert(all(ismember(B.DLC,levels)));
  X=log10([A.MomentRate3,A.MomentRate5]); Z=log10([B.MomentRate3,B.MomentRate5]);
  y=A.LogRate; U=double(A.DLC==levels'); V=double(B.DLC==levels');
  for k=1:numel(models)
   mu=mean(X,1); sd=std(X,0,1); assert(all(sd>0));
   switch k
    case 1
     beta=mean(y-X(:,1)); pred=Z(:,1)+beta; df=1; condNumber=1;
    case 2
     beta=U\(y-X(:,1)); pred=Z(:,1)+V*beta; df=size(U,2); condNumber=cond(U);
    case 3
     a=[U,(X(:,1)-mu(1))/sd(1)]; b=[V,(Z(:,1)-mu(1))/sd(1)];
     assert(rank(a)==size(a,2)); beta=a\y; pred=b*beta; df=size(a,2); condNumber=cond(a);
    case 4
     a=[U,(X-mu)./sd]; b=[V,(Z-mu)./sd];
     assert(rank(a)==size(a,2)); beta=a\y; pred=b*beta; df=size(a,2); condNumber=cond(a);
   end
   r=B(:,{'Target','CaseID','ConditionID','LocationID','DLC','Member','Duration','Damage','LogDamage'});
   r.Partition=repmat(part,height(r),1);r.OuterFold=repmat(fold,height(r),1);
   r.Model=repmat(models(k),height(r),1);r.PredictedLogRate=pred;
   r.PredictedLogDamage=pred+log10(B.Duration);r.Residual=r.PredictedLogDamage-B.LogDamage;
   R=[R;r];
   fi=fi+1;F{fi}=struct('Target',target,'LocationID',loc,'Model',models(k),'TrainCases',height(A), ...
    'TestCases',height(B),'DLCLevels',levels,'FeatureMean',mu,'FeatureSD',sd,'Beta',beta, ...
    'EffectiveParameters',df,'DesignConditionNumber',condNumber);
  end
 end
end
assert(fi==252);writetable(R,fullfile(unit,'Predictions_MATLAB.csv'));
fid=fopen(fullfile(unit,'Fits_MATLAB.json'),'w');fprintf(fid,'%s',jsonencode(F,PrettyPrint=true));fclose(fid);
S=table(); for target=["My","Mz"], for model=models
 r=R(R.Target==target & R.Model==model,:);
 v=table(target,model,height(r),numel(unique(r.CaseID)),numel(unique(r.ConditionID)), ...
  sqrt(mean(r.Residual.^2)),sum(abs(10.^r.PredictedLogDamage-r.Damage))/sum(r.Damage), ...
  'VariableNames',{'Target','Model','Rows','Cases','Conditions','LogRMSE','DamageWAPE'});S=[S;v];
end,end
writetable(S,fullfile(unit,'Metrics_MATLAB.csv'));
after=[sha(rows);sha(folds);sha(prot)];assert(isequal(before,after));
q=struct('Passed',true,'Scope','One fold of the two fivefold partitions','ModelsFitted',fi,'PredictionRows',height(R), ...
 'DataSHA256',before(1),'FoldsSHA256',before(2),'ProtocolSHA256',before(3),'CodeSHA256',sha([mfilename('fullpath') '.m']), ...
 'UnchangedInputHashes',true,'MATLABVersion',version);
fid=fopen(fullfile(unit,'Execution_MATLAB.json'),'w');fprintf(fid,'%s',jsonencode(q,PrettyPrint=true));fclose(fid);
fprintf('Spectrum models P%d F%d PASS: %d fitted channel models, %d predictions.\n',part,fold,fi,height(R));
end,end
end
function h=sha(p)
fid=fopen(p,'rb');assert(fid>=0);x=fread(fid,inf,'*uint8');fclose(fid);
md=java.security.MessageDigest.getInstance('SHA-256');md.update(x);d=typecast(md.digest(),'uint8');h=string(lower(reshape(dec2hex(d,2)',1,[])));
end
