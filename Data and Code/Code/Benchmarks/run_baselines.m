function run_baselines(stage,packageRoot,outputRoot)
arguments
 stage (1,1) string {mustBeMember(stage,["pilot","formal"])}
 packageRoot (1,1) string
 outputRoot (1,1) string
end
maxNumCompThreads('automatic');cfg=dt_config('full');cfg.SourceCodeDir=fullfile(packageRoot,'Code','Allocation','dependencies');cfg.Workbook=fullfile(packageRoot,'Derived','Damage_Labels.xlsx');cfg.OutputDir=outputRoot;
if ~isfolder(outputRoot),mkdir(outputRoot);end
data=dt_load_data(cfg);seeds=[20260908 20261011 20261012];parts=1:3;folds=1:5;if stage=="pilot",parts=1;folds=1;end
checks=table;
for part=parts
 cfg.RandomSeed=seeds(part);base=fullfile(packageRoot,'Derived','ShapeInputs',"Partition"+part);
 P=readtable(fullfile(base,'OutputAblationPredictions.csv'),'TextType','string');A=readtable(fullfile(base,'AdditionalBaselinePredictions.csv'),'TextType','string');M=readtable(fullfile(base,'OutputAblationSplitManifest.csv'),'TextType','string');
 for target=["My","Mz"]
  T=data.(target);T=T(ismember(string(T.DLC),string(data.RepeatedDLCs)),:);
  for f=folds
   Q=P(P.Target==target&P.OuterFold==f&P.Method=="LowRankGP",:);te=Q(:,T.Properties.VariableNames);
   J=M(M.Target==target&M.OuterFold==f&M.InnerFold==0,:);tr=T(ismember(T.CaseID,J.CaseID(J.Role=="Train")),:);
   assert(isempty(intersect(tr.ConditionID,te.ConditionID)));ctx=struct('Target',target,'Protocol',"NestedCondition",'OuterFold',f,'TestSeed',0,'ModelID',"");
   result=table;tuning=table;models={};
   for method=["StateInterpolation","LSBoost","LowRankGP","IndependentLocationGP","Rank1GP","TunedStateInterpolation"]
    if method=="IndependentLocationGP"
     model=fit_independent(tr,cfg);y=predict_independent(model,te);parameters=struct;
    else
     underlying=method;
     if method=="StateInterpolation",parameters=struct('NumNeighbors',3,'Power',2);
     elseif method=="Rank1GP",underlying="LowRankGP";parameters=struct('Rank',1);
     elseif method=="TunedStateInterpolation",underlying="StateInterpolation";[parameters,tune]=tuneInterpolation(tr,cfg,f);tuning=[tuning;tune];
     else,[parameters,~,inner]=dt_grouped_tune(tr,method,cfg,ctx);verifyInner(inner,M,target,f);end
     model=dt_fit(tr,underlying,parameters,cfg);y=dt_predict(model,te);
    end
    F=Q;F.Method(:)=method;F.ModelID(:)=string(model.ModelID);F.PredLogDamage=y;F.ResidualLogDamage=F.LogDamage-y;result=[result;F];
    if ismember(method,["Rank1GP","TunedStateInterpolation"]),reference=A(A.Target==target&A.OuterFold==f&A.Method==method,:);else,reference=P(P.Target==target&P.OuterFold==f&P.Method==method,:);end
    [ok,ix]=ismember(F.CaseID+"|"+F.LocationID,reference.CaseID+"|"+reference.LocationID);assert(all(ok)&&height(F)==height(reference));difference=max(abs(y-reference.PredLogDamage(ix)));
    assert(difference<5e-7,'Reference predictions differ for %s: %.17g.',method,difference);
    checks=[checks;table(part,target,f,method,height(F),difference,'VariableNames',{'Partition','Target','OuterFold','Method','PredictionRows','MaximumPredictionDifference'})];
    models{end+1}=struct('Method',method,'Model',model,'Parameters',parameters);
   end
   unit=fullfile(outputRoot,"Partition"+part+"_"+target+"_F"+f);mkdir(unit);writetable(result,fullfile(unit,'Predictions.csv'));writetable(tuning,fullfile(unit,'InterpolationSelection.csv'));save(fullfile(unit,'Models.mat'),'models','-v7.3');
   fprintf('BASELINES Partition%d %s F%d complete.\n',part,target,f);
  end
 end
end
writetable(checks,fullfile(outputRoot,'PredictionComparison.csv'));disp(max(checks.MaximumPredictionDifference));
end
function verifyInner(I,M,target,f)
for inner=1:3
 a=sort(unique(I.CaseID(I.InnerFold==inner&I.Role=="InnerValidation")));
 b=sort(unique(M.CaseID(M.Target==target&M.OuterFold==f&M.InnerFold==inner&M.Role=="InnerValidation")));
 assert(isequal(a,b),'Inner condition assignment mismatch.');
end
end
function [params,tuning]=tuneInterpolation(T,cfg,f)
candidates={};for scaling=["range","std"],for k=[1 3 5],for power=[1 2],candidates{end+1}=struct('NumNeighbors',k,'Power',power,'DistanceScaling',char(scaling));end,end,end
fold=dt_condition_folds(T,3,cfg.RandomSeed+1000+f);loss=nan(numel(candidates),1);
for j=1:numel(candidates)
 squared=[];cases=strings(0,1);
 for inner=1:3
  tr=T(fold~=inner,:);te=T(fold==inner,:);m=dt_fit(tr,'StateInterpolation',candidates{j},cfg);y=dt_predict(m,te);squared=[squared;(y-te.LogDamage).^2];cases=[cases;string(te.CaseID)];
 end
 g=findgroups(cases);loss(j)=sqrt(mean(splitapply(@mean,squared,g)));
end
[~,best]=min(loss);params=candidates{best};tuning=table((1:numel(loss))',loss,(1:numel(loss))'==best,'VariableNames',{'Candidate','CaseEqualRMSE','Selected'});
end


