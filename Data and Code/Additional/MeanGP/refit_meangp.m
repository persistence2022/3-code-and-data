function refit_meangp(dataRoot,out,nworkers)
% Refit the 108-run torsion models to log10 of within-training-condition means.
if nargin<3,nworkers=0;end
if nargin<2,error('Supply the data root and output directory.');end
if ~isfolder(out),mkdir(out);end
cfg.SourceCodeDir=fullfile(dataRoot,'Code','Allocation','dependencies');
addpath(cfg.SourceCodeDir);
assert(license('test','Statistics_Toolbox'));
prev=maxNumCompThreads(2);
restore=onCleanup(@()maxNumCompThreads(prev));
inputs=load(fullfile(dataRoot,'Derived','StudyData.mat'),'data');
T=inputs.data.Mz;
T=T(ismember(T.DLC,inputs.data.RepeatedDLCs),:);
source=fullfile(dataRoot,'Additional','GP','Output');
members=readtable(fullfile(source,'test_folds.csv'),'TextType','string');
jobs=readtable(fullfile(source,'training_cases.csv'),'TextType','string');
jobs=jobs(jobs.Budget==108,:);
ids=unique(jobs.Job);
assert(numel(ids)==800);
cases=cell(numel(ids),1);
for j=1:numel(ids)
    cases{j}=jobs(jobs.Job==ids(j),:);
    assert(height(cases{j})==108);
end
if nworkers>0
    assert(license('test','Distrib_Computing_Toolbox'));
    existing=gcp('nocreate');
    if isempty(existing)
        cluster=parcluster('Processes');
        cluster.NumThreads=2;
        store=tempname;
        mkdir(store);
        cluster.JobStorageLocation=store;
        pool=parpool(cluster,nworkers);
        shutdown=onCleanup(@()delete(pool));
    else
        assert(existing.NumWorkers>=nworkers);
    end
end
for part=1:20
    t=tic;
    file=fullfile(out,sprintf('predictions_%02d.csv',part));
    if isfile(file),error('Choose an empty output directory for prediction files.');end
    queued=cases(ismember(ids,jobs.Job(jobs.Part==part)));
    assert(numel(queued)==40);
    vals=cell(40,1);
    parfor (j=1:40,nworkers)
        vals{j}=fitArm(T,members,queued{j},cfg);
    end
    block=vertcat(vals{:});
    writetable(block,file);
    fprintf('Partition %d of 20 in %.2f seconds\n',part,toc(t));
end
end

function result=fitArm(T,members,sub,cfg)
prev=maxNumCompThreads(2);
restore=onCleanup(@()maxNumCompThreads(prev));
cfg.RandomSeed=sub.FitSeed(1);
test=members.ConditionID(members.Part==sub.Part(1)&members.Fold==sub.Fold(1));
train=T(ismember(T.CaseID,sub.CaseID),:);
val=T(ismember(T.ConditionID,test),:);
assert(numel(unique(train.CaseID))==108&&isempty(intersect(train.ConditionID,val.ConditionID)));
model=fit_training_means(train,cfg);
assert(numel(model.Locations)==21);
assert(all(model.TrainingCounts(:)==3+3*(sub.Arm(1)=="Replication")));
y=predict_independent(model,val);
assert(all(isfinite(y)));
[g,ConditionID,LocationID]=findgroups(val.ConditionID,val.LocationID);
assert(all(accumarray(g,1)==6)&&numel(ConditionID)==numel(test)*numel(model.Locations));
PredLogDamage=accumarray(g,y,[],@min);
assert(isequal(PredLogDamage,accumarray(g,y,[],@max)));
Job=repmat(sub.Job(1),numel(ConditionID),1);
Target=repmat("Mz",numel(ConditionID),1);
result=table(Job,ConditionID,Target,LocationID,PredLogDamage);
end

function model=fit_training_means(T,cfg)
S=dt_state_matrix(T);
S.Y=log10(S.D);
levels=unique(string(S.Environment.DLC),'sorted');
assert(S.BalancedConditionCounts,'Study:Unbalanced','Equal seeds per condition required.');
X=[S.Environment.WindSpeed S.Environment.InflowAngle];
for k=1:numel(levels),X=[X double(string(S.Environment.DLC)==levels(k))];end
center=mean(S.Y,1);Z=S.Y-center;scale=std(Z,0,1);scale(scale<1e-9)=1;nl=numel(S.Locations);
spec=struct('KernelFunction','ardsquaredexponential','BasisFunction','constant', ...
 'FitMethod','exact','PredictMethod','exact','StandardizePredictors',true, ...
 'Optimizer','quasinewton','MaxIter',500,'SigmaInitialFloor',0.03, ...
 'SigmaInitialSDFraction',0.08,'SigmaLowerBound',1e-5, ...
 'OutputNormalization','Training-only center and sample SD per response channel');
rows=string(T.CaseID)+";"+string(T.LocationID)+";"+compose('%.17g',T.LogDamage);
meta=join(sort(rows),newline)+"|"+dt_sha256([mfilename('fullpath') '.m'])+"|"+string(cfg.RandomSeed)+"|"+string(jsonencode(spec));
md=java.security.MessageDigest.getInstance('SHA-256');md.update(unicode2native(char(meta),'UTF-8'));
digest=typecast(md.digest(),'uint8');id="IndependentGP_"+string(lower(reshape(dec2hex(digest(1:10),2)',1,[])));
model=struct('Method',"IndependentLocationGP",'ModelID',id,'Locations',S.Locations, ...
 'DLCLevels',levels,'Center',center,'OutputScale',scale,'Specification',spec, ...
 'TrainingCases',unique(T.CaseID),'TrainingConditions',S.Conditions, ...
 'TrainingStateMeans',S.Y,'TrainingCounts',S.Counts,'Environment',S.Environment, ...
 'LocationRegistry',S.LocationRegistry,'ArchivedImplementationSHA256', ...
 dt_sha256(fullfile(cfg.SourceCodeDir,'dt_run_output_ablation.m')));
model.GP=cell(nl,1);opts=statset('fitrgp');opts.MaxIter=500;rng(cfg.RandomSeed,'twister');
for j=1:nl
 y=Z(:,j)/scale(j);
 if std(y)<1e-9,model.GP{j}=mean(y);
 else
  model.GP{j}=fitrgp(X,y,'KernelFunction','ardsquaredexponential','BasisFunction','constant', ...
   'FitMethod','exact','PredictMethod','exact','Standardize',true, ...
   'Sigma',max(0.03,std(y)*0.08),'SigmaLowerBound',1e-5,'Optimizer','quasinewton','OptimizerOptions',opts);
 end
end
end
