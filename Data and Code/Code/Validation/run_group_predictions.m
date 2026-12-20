function run_group_predictions(G,A,stage)
cfg.SourceCodeDir=fullfile(G,'Code','Allocation','dependencies');
addpath(cfg.SourceCodeDir);
assert(license('test','Statistics_Toolbox'));
oldThreads=maxNumCompThreads(2);
restoreThreads=onCleanup(@()maxNumCompThreads(oldThreads));
Adata=load(fullfile(G,'Derived','StudyData.mat'),'data');
data=Adata.data;
for comp=["My","Mz"]
 T=data.(comp);data.(comp)=T(ismember(T.DLC,data.RepeatedDLCs),:);
end

s=fullfile(G,'Derived','AllocationReference','CommonAnchor');
r=readtable(fullfile(s,'PurchasedCaseSchedules.csv'),'TextType','string');
raw=readtable(fullfile(s,'OuterAssignments.csv'),'TextType','string');
u=r(r.Partition==1&r.OuterFold==1&r.Budget==72&r.Repetition==1&r.Arm=="Coverage",:);
test=unique(raw.ConditionID(raw.Partition==1&raw.OuterFold==1));
cfg.RandomSeed=u.FitSeed(1);
out=onePair(data,u.CaseID,test,cfg);
ref=table;
for comp=["My","Mz"]
    pathRef=fullfile(G,'Results','Allocation','condition_metrics',"P1_F1_B072_R01_"+comp+"_Coverage.csv");
    z=readtable(pathRef,'TextType','string');
    ref=[ref;z(z.Method=="ReferenceGP",:)];
end
assert(height(ref)==height(out))
[ok,ix]=ismember(out.ConditionID+" "+out.Target,ref.ConditionID+" "+ref.Target);
assert(all(ok));
d=[max(abs(ref.SSE(ix)-out.SSE)./out.N),max(abs(ref.SAE(ix)-out.SAE)./out.Damage)];
fprintf('Initial schedule: maximum differences in log MSE and WAPE %.9g %.9g\n',d)
assert(max(d)<1e-5);
n=0;
if stage=="study" && license('test','Distrib_Computing_Toolbox')
    existing=gcp('nocreate');
    if ~isempty(existing) && isa(existing,"parallel.ProcessPool") && isprop(existing.Cluster,"NumThreads") && existing.Cluster.NumThreads==2
        n=min(existing.NumWorkers,6);
    elseif isempty(existing)
        try
            cluster=parcluster("Processes");
            if isprop(cluster,"NumThreads"),cluster.NumThreads=2;end
            store=fullfile(A,'pool_work');
            if ~isfolder(store),mkdir(store);end
            cluster.JobStorageLocation=store;
            n=min(6,cluster.NumWorkers);
            pool=parpool(cluster,n);
            stopPool=onCleanup(@()delete(pool));
        catch ME
            disp(ME.message);
            n=0;
        end
    end
end
for prefix=["archive","group","loo"]
    members=readtable(fullfile(A,prefix+"_folds.csv"),'TextType','string');
    jobs=readtable(fullfile(A,prefix+"_schedule.csv"),'TextType','string');
    nj=max(jobs.Job);
    assert((ismember(prefix,["archive","group"]) && nj==600)||(prefix=="loo" && nj==840));
    name=prefix+"_scores.csv";
    if stage=="pilot"
        nj=2;
        name=prefix+"_sample.csv";
    end
    values=cell(nj,1);
    parfor (id=1:nj,n)
        values{id}=evaluate(id,data,members,jobs,cfg);
        if mod(id,60)==0,fprintf('%s schedule %d of %d\n',prefix,id,nj);end
    end
    result=vertcat(values{:});
    if stage=="study"
        control=evaluate(1,data,members,jobs,cfg);
        assert(isequal(control(:,["ConditionID","Target","N"]),values{1}(:,["ConditionID","Target","N"])));
        trial=[max(abs(control.SSE-values{1}.SSE)./control.N),max(abs(control.SAE-values{1}.SAE)./control.Damage)];
        fprintf('%s first schedule: maximum serial differences in log MSE and WAPE %.9g %.9g\n',prefix,trial);
        assert(max(trial)<1e-6);
    end
    assert(all(isfinite(result.SSE)) && all(isfinite(result.SAE)) && all(result.Damage>0));
    writetable(result,fullfile(A,name));
end
end
function out=evaluate(num,data,members,jobs,cfg)
prev=maxNumCompThreads(2);
assert(maxNumCompThreads==2);
restore=onCleanup(@()maxNumCompThreads(prev));
sub=jobs(jobs.Job==num,:);
cfg.RandomSeed=sub.FitSeed(1);
test=members.ConditionID(members.Part==sub.Part(1)&members.Fold==sub.Fold(1));
out=onePair(data,sub.CaseID,test,cfg);
out.Job=repmat(num,height(out),1);

end
function out=onePair(data,ids,test,cfg)
out=table;
for comp=["My","Mz"]
 x=data.(comp);
 train=x(ismember(x.CaseID,ids),:);
 val=x(ismember(x.ConditionID,test),:);
 assert(numel(unique(train.CaseID))==numel(ids)&&isempty(intersect(train.ConditionID,val.ConditionID)));
 model=fit_independent(train,cfg);
 z=predict_independent(model,val);
 assert(all(isfinite(z)));
 [i,ConditionID]=findgroups(val.ConditionID);
 Target=repmat(comp,numel(ConditionID),1);
 N=accumarray(i,1);
 SSE=accumarray(i,(z-val.LogDamage).^2);
 SAE=accumarray(i,abs(10.^z-val.Damage));
 Damage=accumarray(i,val.Damage);
 assert(length(ConditionID)==numel(test)&&all(N==6*numel(model.Locations)));
 out=[out;table(ConditionID,Target,N,SSE,SAE,Damage)];
end
end
