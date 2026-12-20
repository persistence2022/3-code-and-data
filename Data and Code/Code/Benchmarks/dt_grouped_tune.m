function [params,tuning,manifest] = dt_grouped_tune(T,method,cfg,context)
method=string(method);
K=3; if isfield(cfg,'InnerConditionFolds'),K=cfg.InnerConditionFolds;end
seed=20260908; if isfield(cfg,'RandomSeed'),seed=cfg.RandomSeed;end
K=min(K,numel(unique(T.ConditionID)));
assert(K>=2,'At least two training conditions are needed for tuning.');
candidates={};
if method=="LSBoost"
    for maxSplits=[31 127]
        for leaf=[5 20]
            candidates{end+1}=struct('MaxNumSplits',maxSplits, ...
                'MinLeafSize',leaf,'NumLearningCycles',200,'LearnRate',0.08);
        end
    end
elseif method=="LowRankGP"
    for r=[2 4 8],candidates{end+1}=struct('Rank',r);end
else
    candidates={struct};
end
if isfield(cfg,'Mode') && strcmpi(cfg.Mode,'smoke')
    candidates=candidates(1);
    if method=="LSBoost",candidates{1}.NumLearningCycles=20;end
end
fold=dt_condition_folds(T,K,seed+1000+context.OuterFold);
tuning=table;manifest=table;
for f=1:K
    manifest=[manifest;dt_split_rows(T(fold~=f,:),context,"InnerTrain",f); ...
        dt_split_rows(T(fold==f,:),context,"InnerValidation",f)];
end
scores=inf(numel(candidates),1);
for c=1:numel(candidates)
    pred=nan(height(T),1);
    for f=1:K
        tr=T(fold~=f,:);va=T(fold==f,:);
        assert(isempty(intersect(tr.ConditionID,va.ConditionID)), ...
            'Inner validation contains training conditions.');
        model=dt_fit(tr,method,candidates{c},cfg);
        pv=dt_predict(model,va);pred(fold==f)=pv(:);
        err=(pv(:)-va.LogDamage).^2;
        [g,~]=findgroups(string(va.CaseID));
        s=sqrt(mean(splitapply(@mean,err,g)));
        row=table(string(context.Target),string(context.Protocol), ...
            context.OuterFold,context.TestSeed,string(context.ModelID), ...
            method,c,f,string(jsonencode(candidates{c})),s,height(tr), ...
            height(va),"CaseEqualRMSE",'VariableNames',{'Target','Protocol', ...
            'OuterFold','TestSeed','ModelID','Method','Candidate','InnerFold', ...
            'Parameters','InnerCaseEqualRMSE','NTrainRows','NValidationRows','SelectionRule'});
        tuning=[tuning;row];
    end
    assert(all(isfinite(pred)),'A tuning candidate produced nonfinite predictions.');
    [g,~]=findgroups(string(T.CaseID));
    scores(c)=sqrt(mean(splitapply(@mean,(pred-T.LogDamage).^2,g)));
end
[~,best]=min(scores);params=candidates{best};
tuning.Selected=tuning.Candidate==best;
tuning.PooledInnerCaseEqualRMSE=scores(tuning.Candidate);
end
