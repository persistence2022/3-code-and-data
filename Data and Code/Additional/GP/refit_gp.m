function refit_gp(dataRoot,out,nworkers)
if nargin<3,nworkers=0;end
if nargin<2,error('Supply the data root and output directory.');end
cfg.SourceCodeDir=fullfile(dataRoot,'Code','Allocation','dependencies');
addpath(cfg.SourceCodeDir);
assert(license('test','Statistics_Toolbox'));
prev=maxNumCompThreads(2);
restore=onCleanup(@()maxNumCompThreads(prev));
inputs=load(fullfile(dataRoot,'Derived','StudyData.mat'),'data');
data=inputs.data;
for comp=["My","Mz"]
    T=data.(comp);
    data.(comp)=T(ismember(T.DLC,data.RepeatedDLCs),:);
end
v=fullfile(dataRoot,'Results','Validation');
refmem=readtable(fullfile(v,'group_folds.csv'),'TextType','string');
refjobs=readtable(fullfile(v,'group_schedule.csv'),'TextType','string');
ref=readtable(fullfile(v,'group_scores.csv'),'TextType','string');
for id=1:2
    t=tic;
    [~,control]=fitArm(data,refmem,refjobs(refjobs.Job==id,:),cfg);
    a=ref(ref.Job==id,:);
    [ok,ix]=ismember(control.ConditionID+" "+control.Target,a.ConditionID+" "+a.Target);
    assert(all(ok)&&height(a)==height(control));
    dif=[max(abs(a.SSE(ix)-control.SSE)./a.N(ix)),max(abs(a.SAE(ix)-control.SAE)./a.Damage(ix))];
    assert(max(dif)<1e-5);
    fprintf('Reference %d: %.9g %.9g in %.2f seconds\n',id,dif,toc(t));
end
members=readtable(fullfile(out,'test_folds.csv'),'TextType','string');
jobs=readtable(fullfile(out,'training_cases.csv'),'TextType','string');
nj=max(jobs.Job);
cases=cell(nj,1);
for j=1:nj
    cases{j}=jobs(jobs.Job==j,:);
    assert(height(cases{j})==cases{j}.Budget(1));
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
chunk=80;
for start=1:chunk:nj
    t=tic;
    last=min(nj,start+chunk-1);
    ids=start:last;
    vals=cell(numel(ids),1);
    queued=cases(ids);
    file=fullfile(out,sprintf('predictions_%04d.csv',start));
    if isfile(file)
        error('Choose an empty output directory for prediction files.');
    end
    parfor (j=1:numel(ids),nworkers)
        vals{j}=fitArm(data,members,queued{j},cfg);
    end
    part=vertcat(vals{:});
    writetable(part,file);
    fprintf('%d of %d jobs in %.2f seconds for last block\n',last,nj,toc(t));
end
end

function [result,control]=fitArm(data,members,sub,cfg)
prev=maxNumCompThreads(2);
restore=onCleanup(@()maxNumCompThreads(prev));
cfg.RandomSeed=sub.FitSeed(1);
test=members.ConditionID(members.Part==sub.Part(1)&members.Fold==sub.Fold(1));
ids=sub.CaseID;
result=table;
control=table;
for comp=["My","Mz"]
    T=data.(comp);
    train=T(ismember(T.CaseID,ids),:);
    val=T(ismember(T.ConditionID,test),:);
    assert(numel(unique(train.CaseID))==numel(ids)&&isempty(intersect(train.ConditionID,val.ConditionID)));
    model=fit_independent(train,cfg);
    y=predict_independent(model,val);
    assert(all(isfinite(y)));
    [g,ConditionID,LocationID]=findgroups(val.ConditionID,val.LocationID);
    assert(all(accumarray(g,1)==6)&&numel(ConditionID)==numel(test)*numel(model.Locations));
    PredLogDamage=accumarray(g,y,[],@min);
    assert(isequal(PredLogDamage,accumarray(g,y,[],@max)));
    Job=repmat(sub.Job(1),numel(ConditionID),1);
    Target=repmat(comp,numel(ConditionID),1);
    result=[result;table(Job,ConditionID,Target,LocationID,PredLogDamage)];
    if nargout>1
        [i,ConditionID]=findgroups(val.ConditionID);
        Target=repmat(comp,numel(ConditionID),1);
        SSE=accumarray(i,(y-val.LogDamage).^2);
        SAE=accumarray(i,abs(10.^y-val.Damage));
        control=[control;table(ConditionID,Target,SSE,SAE)];
    end
end
end
