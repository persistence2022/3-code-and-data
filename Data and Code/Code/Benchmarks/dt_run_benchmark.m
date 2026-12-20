function result = dt_run_benchmark(data,cfg)
arguments
    data struct
    cfg struct
end
cfg=defaults(cfg);
out=fullfile(cfg.OutputDir,'Benchmark');if ~isfolder(out),mkdir(out);end
predictions=table;metrics=table;tuning=table;manifest=table;modelManifest=table;
models={}; targets=["My","Mz"];
for target=targets
    T=data.(target);T=T(ismember(string(T.DLC),string(data.RepeatedDLCs)),:);
    assert(all(ismember(T.Seed,1:6)),'Unexpected repeated-state seed ID.');
    assert(all(ismember(cfg.SeedIDs,unique(T.Seed))), ...
        'A requested held-out seed is absent from the repeated-state archive.');
    methods=["LookupMean","LookupMedian","StateInterpolation","LSBoost","LowRankGP"];
    for testSeed=cfg.SeedIDs
        fprintf('[Benchmark] %s seed %d/%d fixed specification\n',target,testSeed,numel(cfg.SeedIDs));
        tr=T(T.Seed~=testSeed,:);te=T(T.Seed==testSeed,:);
        ctx=struct('Target',target,'Protocol',"SeedRotationFixedSpecification", ...
            'OuterFold',0,'TestSeed',testSeed,'ModelID',"");
        assert(isempty(intersect(tr.CaseID,te.CaseID)),'Seed split leaks cases.');
        assert(isequal(sort(unique(tr.ConditionID)),sort(unique(te.ConditionID))), ...
            'Seed rotation requires the same environmental grid.');
        manifest=[manifest;dt_split_rows(tr,ctx,"Train");dt_split_rows(te,ctx,"Test")];
        for method=methods
            p=fixedParams(method,cfg);
            model=dt_fit(tr,method,p,cfg);
            id=string(model.ModelID);ctx.ModelID=id;
            y=dt_predict(model,te);
            P=predictionRows(te,y,ctx,method);
            predictions=[predictions;P];
            models{end+1}=struct('ModelID',id,'Target',target,'Protocol',ctx.Protocol, ...
                'OuterFold',0,'TestSeed',testSeed,'Model',model, ...
                'TrainCaseIDs',unique(string(tr.CaseID)));
            modelManifest=[modelManifest;modelRow(tr,ctx,method,p,"FixedSpecification")];
        end
    end
    K=min(cfg.OuterConditionFolds,numel(unique(T.ConditionID)));
    outerFold=dt_condition_folds(T,K,cfg.RandomSeed);
    methods=["StateInterpolation","LSBoost","LowRankGP"];
    for f=1:K
        fprintf('[Benchmark] %s nested condition fold %d/%d\n',target,f,K);
        tr=T(outerFold~=f,:);te=T(outerFold==f,:);
        ctx=struct('Target',target,'Protocol',"NestedCondition", ...
            'OuterFold',f,'TestSeed',0,'ModelID',target+"_NestedCondition_F"+f);
        assert(isempty(intersect(tr.ConditionID,te.ConditionID)), ...
            'Outer-test conditions are present in outer training.');
        manifest=[manifest;dt_split_rows(tr,ctx,"Train");dt_split_rows(te,ctx,"Test")];
        innerRecorded=false;
        for method=methods
            if method=="StateInterpolation"
                p=fixedParams(method,cfg); tune=table;
            else
                [p,tune,im]=dt_grouped_tune(tr,method,cfg,ctx);
                if ~innerRecorded,manifest=[manifest;im];innerRecorded=true;end
            end
            model=dt_fit(tr,method,p,cfg);ctx.ModelID=string(model.ModelID);
            if ~isempty(tune),tune.ModelID(:)=ctx.ModelID;tuning=[tuning;tune];end
            y=dt_predict(model,te);P=predictionRows(te,y,ctx,method);
            predictions=[predictions;P];
            models{end+1}=struct('ModelID',ctx.ModelID,'Target',target, ...
                'Protocol',ctx.Protocol,'OuterFold',f,'TestSeed',0,'Model',model, ...
                'TrainCaseIDs',unique(string(tr.CaseID)));
            rule="CaseEqualRMSE";if method=="StateInterpolation",rule="FixedSpecification";end
            modelManifest=[modelManifest;modelRow(tr,ctx,method,p,rule)];
        end
        checkpoint=struct('Predictions',predictions,'Tuning',tuning, ...
            'SplitManifest',manifest,'ModelManifest',modelManifest);
        save(fullfile(out,'BenchmarkCheckpoint.mat'),'checkpoint','-v7.3');
    end
end
for target=targets
    for protocol=unique(predictions.Protocol,'stable')'
        for method=unique(predictions.Method(predictions.Protocol==protocol),'stable')'
            Q=predictions(predictions.Target==target & predictions.Protocol==protocol & predictions.Method==method,:);
            if isempty(Q),continue;end
            metrics=[metrics;metricRow(Q,0,0)];
            if protocol=="SeedRotationFixedSpecification"
                for s=unique(Q.TestSeed)'
                    metrics=[metrics;metricRow(Q(Q.TestSeed==s,:),0,s)];
                end
            else
                for f=unique(Q.OuterFold)'
                    metrics=[metrics;metricRow(Q(Q.OuterFold==f,:),f,0)];
                end
            end
        end
    end
end
paired=pairedComparisons(predictions,cfg);
result=struct('Predictions',predictions,'Metrics',metrics,'Tuning',tuning, ...
    'PairedComparisons',paired,'SplitManifest',manifest,'ModelManifest',modelManifest);
writetable(predictions,fullfile(out,'BenchmarkPredictions.csv'));
writetable(metrics,fullfile(out,'BenchmarkMetrics.csv'));
writetable(tuning,fullfile(out,'BenchmarkTuning.csv'));
writetable(manifest,fullfile(out,'BenchmarkSplitManifest.csv'));
writetable(modelManifest,fullfile(out,'BenchmarkModelManifest.csv'));
writetable(paired,fullfile(out,'BenchmarkPairedComparisons.csv'));
save(fullfile(out,'BenchmarkResults.mat'),'result','-v7.3');
save(fullfile(out,'BenchmarkModels.mat'),'models','modelManifest','-v7.3');
end
function cfg=defaults(cfg)
d=struct('RandomSeed',20260908,'BootstrapReplicates',1000, ...
    'OuterConditionFolds',5,'InnerConditionFolds',3,'SeedIDs',1:6,'Mode','full');
for n=string(fieldnames(d))',if ~isfield(cfg,n),cfg.(n)=d.(n);end,end
end
function p=fixedParams(method,cfg)
p=struct;
if method=="LSBoost"
    p=struct('MaxNumSplits',127,'MinLeafSize',5,'NumLearningCycles',200,'LearnRate',0.08);
    if strcmpi(cfg.Mode,'smoke'),p.NumLearningCycles=20;end
elseif method=="LowRankGP",p=struct('Rank',4);
elseif method=="StateInterpolation",p=struct('NumNeighbors',3,'Power',2);
end
end
function P=predictionRows(T,y,c,method)
assert(numel(y)==height(T)&&all(isfinite(y)),'Invalid benchmark predictions.');
P=T; n=height(P);
P=addvars(P,repmat(string(c.Target),n,1),repmat(string(c.Protocol),n,1), ...
    repmat(c.OuterFold,n,1),repmat(c.TestSeed,n,1),repmat(string(method),n,1), ...
    repmat(string(c.ModelID),n,1),'Before',1,'NewVariableNames', ...
    {'Target','Protocol','OuterFold','TestSeed','Method','ModelID'});
P.PredLogDamage=y(:);P.ResidualLogDamage=P.LogDamage-P.PredLogDamage;
end
function R=modelRow(T,c,method,p,rule)
R=table(string(c.Target),string(c.Protocol),c.OuterFold,c.TestSeed, ...
    string(method),string(c.ModelID),string(jsonencode(p)),string(rule), ...
    height(T),numel(unique(T.CaseID)),numel(unique(T.ConditionID)), ...
    strjoin(string(unique(T.Seed)'),','),'VariableNames',{'Target','Protocol', ...
    'OuterFold','TestSeed','Method','ModelID','Parameters','SelectionRule', ...
    'NTrainRows','NTrainCases','NTrainConditions','TrainSeeds'});
end
function R=metricRow(P,fold,seed)
e=P.PredLogDamage-P.LogDamage;
[g,~]=findgroups(string(P.CaseID));
ce=sqrt(mean(splitapply(@mean,e.^2,g)));
den=sum((P.LogDamage-mean(P.LogDamage)).^2);
r2=NaN;if den>0,r2=1-sum(e.^2)/den;end
R=table(P.Target(1),P.Protocol(1),P.Method(1),fold,seed,height(P), ...
    numel(unique(P.CaseID)),numel(unique(P.ConditionID)),sqrt(mean(e.^2)), ...
    mean(abs(e)),mean(e),r2,ce,'VariableNames',{'Target','Protocol','Method', ...
    'OuterFold','TestSeed','NRows','NCases','NConditions','RMSE','MAE','Bias','R2','CaseEqualRMSE'});
end
function R=pairedComparisons(P,cfg)
R=table; rs=RandStream('mt19937ar','Seed',cfg.RandomSeed+910);
for target=unique(P.Target)'
    for protocol=unique(P.Protocol)'
        Q=P(P.Target==target & P.Protocol==protocol,:);
        if protocol=="NestedCondition",base="StateInterpolation";else,base="LookupMean";end
        B=Q(Q.Method==base,:);bk=string(B.CaseID)+"|"+string(B.LocationID);
        assert(numel(unique(bk))==height(B),'Baseline prediction key is duplicated.');
        for method=unique(Q.Method)'
            if method==base,continue;end
            A=Q(Q.Method==method,:);ak=string(A.CaseID)+"|"+string(A.LocationID);
            [ok,loc]=ismember(ak,bk);assert(all(ok),'Unpaired benchmark predictions.');
            a=(A.PredLogDamage-A.LogDamage).^2;
            b=(B.PredLogDamage(loc)-B.LogDamage(loc)).^2;
            [g,~]=findgroups(string(A.ConditionID));
            a=splitapply(@mean,a,g);b=splitapply(@mean,b,g);nc=numel(a);
            bootIndex=randi(rs,nc,nc,cfg.BootstrapReplicates);
            delta=sqrt(mean(a(bootIndex),1))-sqrt(mean(b(bootIndex),1));
            ci=prctile(delta,[2.5 97.5]);point=sqrt(mean(a))-sqrt(mean(b));
            R=[R;table(target,protocol,method,base,point,ci(1),ci(2),nc, ...
                cfg.BootstrapReplicates,"ConditionID", ...
                "Retrospective design sensitivity; not external-population inference", ...
                'VariableNames',{'Target','Protocol','Method','ReferenceMethod', ...
                'DeltaCaseEqualRMSE','CILower','CIUpper','NClusters', ...
                'BootstrapReplicates','ClusterUnit','Interpretation'})];
        end
    end
end
end
