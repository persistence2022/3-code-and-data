function result=dt_run_output_ablation(data,benchmark,cfg)
arguments
    data struct
    benchmark struct
    cfg struct
end
if ~isfield(cfg,'RandomSeed'),cfg.RandomSeed=20260908;end
if ~isfield(cfg,'BootstrapReplicates'),cfg.BootstrapReplicates=1000;end
out=fullfile(cfg.OutputDir,'OutputAblation');if ~isfolder(out),mkdir(out);end
P=benchmark.Predictions(benchmark.Predictions.Protocol=="NestedCondition",:);
assert(~isempty(P),'Saved NestedCondition predictions are required.');
assert(all(ismember(unique(P.Method),["StateInterpolation","LSBoost","LowRankGP"])), ...
    'Unexpected methods in the saved condition benchmark.');
sourceHash=dt_sha256([mfilename('fullpath') '.m']);
referenceGPHash=dt_sha256(which('dt_fit'));
stateMatrixHash=dt_sha256(which('dt_state_matrix'));
models={};modelManifest=table;checks=table;predictionSeconds=0;fitSeconds=0;
for target=["My","Mz"]
    T=data.(target);T=T(ismember(string(T.DLC),string(data.RepeatedDLCs)),:);
    fids=unique(P.OuterFold(P.Target==target));
    for f=fids'
        Q=P(P.Target==target & P.OuterFold==f & P.Method=="LowRankGP",:);
        assert(~isempty(Q),'Missing LowRankGP reference rows for an outer fold.');
        M=benchmark.SplitManifest;
        M=M(M.Target==target & M.Protocol=="NestedCondition" & M.OuterFold==f & M.InnerFold==0,:);
        trainCases=unique(string(M.CaseID(M.Role=="Train")));
        testCases=unique(string(M.CaseID(M.Role=="Test")));
        tr=T(ismember(string(T.CaseID),trainCases),:);
        te=Q(:,T.Properties.VariableNames);
        assert(isequal(sort(unique(te.CaseID)),sort(testCases)),'Reference test manifest mismatch.');
        separated=isempty(intersect(tr.ConditionID,te.ConditionID)) && isempty(intersect(tr.CaseID,te.CaseID));
        assert(separated,'Output ablation split contains condition leakage.');
        fprintf('[OutputAblation] %s fold %d/%d independent location GPs\n',target,f,numel(fids));
        timer=tic;model=fitIndependent(tr,cfg,sourceHash,referenceGPHash,stateMatrixHash);fitTime=toc(timer);
        timer=tic;y=predictIndependent(model,te);predictionTime=toc(timer);
        fitSeconds=fitSeconds+fitTime;predictionSeconds=predictionSeconds+predictionTime;
        I=Q;I.Method(:)="IndependentLocationGP";I.ModelID(:)=model.ModelID;
        I.PredLogDamage=y;I.ResidualLogDamage=I.LogDamage-y;P=[P;I];
        models{end+1}=struct('Target',target,'OuterFold',f,'ModelID',model.ModelID, ...
            'Model',model,'TrainCaseIDs',trainCases);
        modelManifest=[modelManifest;table(target,f,"IndependentLocationGP",model.ModelID, ...
            height(tr),numel(trainCases),numel(unique(tr.ConditionID)),numel(model.Locations), ...
            fitTime,predictionTime,sourceHash,referenceGPHash,stateMatrixHash, ...
            string(version('-release')),string(jsonencode(model.Specification)), ...
            "Fixed GP specification; training-only marginal likelihood optimization", ...
            'VariableNames',{'Target','OuterFold','Method','ModelID','NTrainRows', ...
            'NTrainCases','NTrainConditions','NLocationGPs','FitSeconds','PredictionSeconds', ...
            'AblationSourceSHA256','ReferenceGPSourceSHA256','StateMatrixSourceSHA256', ...
            'MATLABRelease','Specification','SelectionRule'})];
        checks=[checks;checkRow(target,f,"No train/test ConditionID overlap",separated,0); ...
            checkRow(target,f,"Prediction count and finite values",numel(y)==height(te)&&all(isfinite(y)),numel(y))];
    end
end
metrics=table;
for target=["My","Mz"]
    Q=P(P.Target==target,:);
    for method=unique(Q.Method,'stable')'
        A=Q(Q.Method==method,:);
        ids=A.CaseID+"|"+A.LocationID;
        checks=[checks;checkRow(target,0,method+": each physical row predicted once",numel(unique(ids))==height(A),height(A))];
        for fold=[0;unique(A.OuterFold)]'
            if fold==0,F=A;else,F=A(A.OuterFold==fold,:);end
            metrics=[metrics;metricRow(F,fold,"AllRepeated","ALL")];
            for dlc=unique(F.DLC,'sorted')'
                metrics=[metrics;metricRow(F(F.DLC==dlc,:),fold,"DLC",dlc)];
            end
        end
    end
end
paired=pairedComparisons(P,cfg);
referenceModelManifest=benchmark.ModelManifest(benchmark.ModelManifest.Protocol=="NestedCondition",:);
result=struct('Predictions',P,'Metrics',metrics,'PairedComparisons',paired, ...
    'ModelManifest',modelManifest,'ReferenceModelManifest',referenceModelManifest, ...
    'SplitManifest',benchmark.SplitManifest(benchmark.SplitManifest.Protocol=="NestedCondition",:), ...
    'Checks',checks,'AblationSourceSHA256',sourceHash, ...
    'TotalFitSeconds',fitSeconds,'TotalPredictionSeconds',predictionSeconds, ...
    'EvidenceStatus',"Additional retrospective ablation on existing condition folds; no new independent test");
names={'Predictions','Metrics','PairedComparisons','ModelManifest','ReferenceModelManifest','SplitManifest','Checks'};
for j=1:numel(names),writetable(result.(names{j}),fullfile(out,['OutputAblation',names{j},'.csv']));end
save(fullfile(out,'OutputAblationModels.mat'),'models','modelManifest','-v7.3');
save(fullfile(out,'OutputAblationResults.mat'),'result','-v7.3');
assert(all(checks.Passed),'Output ablation validation failed.');
fprintf('[OutputAblation] Completed %d outer models; fit %.2f s, prediction %.2f s.\n',numel(models),fitSeconds,predictionSeconds);
end
function model=fitIndependent(T,cfg,sourceHash,referenceHash,stateHash)
S=dt_state_matrix(T);levels=unique(string(S.Environment.DLC),'sorted');
assert(S.BalancedConditionCounts,'DTotal:UnbalancedIndependentGPTraining', ...
    'Independent location GPs require equal training case counts per condition; unbalanced weighting is not specified.');
X=envMatrix(S.Environment,levels);center=mean(S.Y,1);Z=S.Y-center;
scale=std(Z,0,1);scale(scale<1e-9)=1;nl=numel(S.Locations);
spec=struct('KernelFunction','ardsquaredexponential','BasisFunction','constant', ...
    'FitMethod','exact','PredictMethod','exact','StandardizePredictors',true, ...
    'Optimizer','quasinewton','MaxIter',500,'SigmaInitialFloor',0.03, ...
    'SigmaInitialSDFraction',0.08,'SigmaLowerBound',1e-5, ...
    'OutputNormalization','Training-only center and sample SD per response channel');
validationHash=dt_sha256(which('dt_validate_physical_table'));
rows=string(T.CaseID)+";"+string(T.ConditionID)+";"+string(T.LocationID)+";"+string(T.DLC)+";"+string(T.Member);
for name=["Seed","WindSpeed","InflowAngle","Height","Azimuth","LogDamage"]
    rows=rows+";"+compose('%.17g',T.(name));
end
meta="IndependentLocationGP|"+sourceHash+"|"+referenceHash+"|"+stateHash+"|"+validationHash+"|"+ ...
    string(version('-release'))+"|"+cfg.RandomSeed+"|"+string(jsonencode(spec))+"|"+ ...
    join(sort(rows),newline);
md=java.security.MessageDigest.getInstance('SHA-256');md.update(unicode2native(char(meta),'UTF-8'));
digest=typecast(md.digest(),'uint8');id="IndependentLocationGP_"+string(lower(reshape(dec2hex(digest(1:10),2)',1,[])));
model=struct('Method',"IndependentLocationGP",'ModelID',id,'Locations',S.Locations, ...
    'DLCLevels',levels,'Center',center,'OutputScale',scale,'Specification',spec, ...
    'TrainingCases',unique(T.CaseID),'TrainingConditions',S.Conditions, ...
    'TrainingStateMeans',S.Y,'TrainingCounts',S.Counts,'Environment',S.Environment, ...
    'LocationRegistry',S.LocationRegistry,'SourceSHA256',sourceHash, ...
    'ReferenceGPSourceSHA256',referenceHash,'StateMatrixSourceSHA256',stateHash, ...
    'ValidationSourceSHA256',validationHash);
model.GP=cell(nl,1);opts=statset('fitrgp');opts.MaxIter=500;rng(cfg.RandomSeed,'twister');
for j=1:nl
    y=Z(:,j)/scale(j);
    if std(y)<1e-9,model.GP{j}=mean(y);
    else
        model.GP{j}=fitrgp(X,y,'KernelFunction','ardsquaredexponential', ...
            'BasisFunction','constant','FitMethod','exact','PredictMethod','exact', ...
            'Standardize',true,'Sigma',max(0.03,std(y)*0.08),'SigmaLowerBound',1e-5, ...
            'Optimizer','quasinewton','OptimizerOptions',opts);
    end
end
end
function y=predictIndependent(model,T)
dt_validate_physical_table(T,"predict", ...
    struct('Environment',model.Environment,'LocationRegistry',model.LocationRegistry));
[ok,il]=ismember(T.LocationID,model.Locations);assert(all(ok),'Unknown output location.');
[~,ia,it]=unique(T.ConditionID,'sorted');E=T(ia,:);
assert(all(ismember(E.DLC,model.DLCLevels)),'Unknown DLC.');
X=envMatrix(E,model.DLCLevels);Y=zeros(height(E),numel(model.Locations));
for j=1:numel(model.Locations)
    if isnumeric(model.GP{j}),Y(:,j)=model.GP{j};else,Y(:,j)=predict(model.GP{j},X);end
end
Y=Y.*model.OutputScale+model.Center;y=Y(sub2ind(size(Y),it,il));y=y(:);
end
function X=envMatrix(T,levels)
X=[T.WindSpeed T.InflowAngle];
for j=1:numel(levels),X=[X double(string(T.DLC)==levels(j))];end
end
function R=metricRow(P,fold,scope,dlc)
e=P.PredLogDamage-P.LogDamage;[g,~]=findgroups(P.CaseID);
den=sum((P.LogDamage-mean(P.LogDamage)).^2);r2=NaN;if den>0,r2=1-sum(e.^2)/den;end
R=table(P.Target(1),"NestedCondition",P.Method(1),fold,scope,string(dlc),height(P), ...
    numel(unique(P.CaseID)),numel(unique(P.ConditionID)),sqrt(mean(e.^2)), ...
    mean(abs(e)),mean(e),r2,sqrt(mean(splitapply(@mean,e.^2,g))), ...
    'VariableNames',{'Target','Protocol','Method','OuterFold','Scope','DLC','NRows', ...
    'NCases','NConditions','RMSE','MAE','Bias','R2','CaseEqualRMSE'});
end
function R=pairedComparisons(P,cfg)
R=table;rs=RandStream('mt19937ar','Seed',cfg.RandomSeed+7710);
for target=["My","Mz"]
    Q=P(P.Target==target,:);
    for dlc=["ALL";unique(Q.DLC,'sorted')]'
        if dlc=="ALL",F=Q;scope="AllRepeated";else,F=Q(Q.DLC==dlc,:);scope="DLC";end
        B=F(F.Method=="IndependentLocationGP",:);bk=B.CaseID+"|"+B.LocationID;
        for method=["LowRankGP","LSBoost","StateInterpolation"]
            A=F(F.Method==method,:);[ok,loc]=ismember(A.CaseID+"|"+A.LocationID,bk);
            assert(all(ok)&&height(A)==height(B),'Ablation pairing mismatch.');
            [g,~]=findgroups(A.ConditionID);
            a=splitapply(@mean,(A.PredLogDamage-A.LogDamage).^2,g);
            b=splitapply(@mean,(B.PredLogDamage(loc)-B.LogDamage(loc)).^2,g);
            nc=numel(a);ix=randi(rs,nc,nc,cfg.BootstrapReplicates);
            draws=sqrt(mean(a(ix),1))-sqrt(mean(b(ix),1));ci=prctile(draws,[2.5 97.5]);
            ra=sqrt(mean(a));rb=sqrt(mean(b));delta=ra-rb;gain=100*(1-ra/rb);
            R=[R;table(target,scope,dlc,method,"IndependentLocationGP",ra,rb,delta, ...
                ci(1),ci(2),gain,nc,cfg.BootstrapReplicates,"ConditionID", ...
                "Paired fixed-prediction design sensitivity; no refitting; retrospective ablation", ...
                'VariableNames',{'Target','Scope','DLC','Method','ReferenceMethod', ...
                'MethodCaseEqualRMSE','ReferenceCaseEqualRMSE','DeltaCaseEqualRMSE', ...
                'CILower','CIUpper','ReductionPercent','NClusters','BootstrapReplicates', ...
                'ClusterUnit','Interpretation'})];
        end
    end
end
end
function R=checkRow(target,fold,check,passed,value)
R=table(string(target),fold,string(check),logical(passed),double(value), ...
    'VariableNames',{'Target','OuterFold','Check','Passed','Value'});
end
