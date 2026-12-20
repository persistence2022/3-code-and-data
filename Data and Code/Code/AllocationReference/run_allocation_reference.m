function run_allocation_reference(stage,packageRoot,outputRoot)
arguments
 stage (1,1) string {mustBeMember(stage,["pilot","formal"])}
 packageRoot (1,1) string
 outputRoot (1,1) string
end
maxNumCompThreads('automatic');if ~isfolder(outputRoot),mkdir(outputRoot);end
A=load(fullfile(packageRoot,'Derived','StudyData.mat'),'data');data=A.data;cfg=dt_config('full');cfg.SourceCodeDir=fullfile(packageRoot,'Code','Allocation','dependencies');checks=table;
for design=["Original","CommonAnchor"]
 source=fullfile(packageRoot,'Derived','AllocationReference',design);S=readtable(fullfile(source,'PurchasedCaseSchedules.csv'),'TextType','string');F=readtable(fullfile(source,'OuterAssignments.csv'),'TextType','string');
 keys=unique(S(:,{'Partition','OuterFold','Budget','Repetition','Arm'}),'rows','stable');
 if stage=="pilot",keys=keys(keys.Partition==1&keys.OuterFold==1&keys.Budget==72&keys.Repetition==1,:);end
 for target=["My","Mz"]
  D=data.(target);D=D(ismember(D.DLC,data.RepeatedDLCs),:);
  for k=1:height(keys)
   K=keys(k,:);J=S(S.Partition==K.Partition&S.OuterFold==K.OuterFold&S.Budget==K.Budget&S.Repetition==K.Repetition&S.Arm==K.Arm,:);
   tr=D(ismember(D.CaseID,J.CaseID),:);test=F(F.Partition==K.Partition&F.OuterFold==K.OuterFold,:);te=D(ismember(D.CaseID,test.CaseID),:);
   assert(numel(unique(tr.CaseID))==K.Budget);assert(isempty(intersect(tr.ConditionID,te.ConditionID)));cfg.RandomSeed=J.FitSeed(1);
   id=sprintf('P%d_F%d_B%03d_R%02d_%s_%s',K.Partition,K.OuterFold,K.Budget,K.Repetition,target,K.Arm);out=fullfile(outputRoot,design,id);if ~isfolder(out),mkdir(out);end
   ref=fullfile(packageRoot,'Results','AllocationReference',design,'Units',id,'Predictions.csv.gz');tmp=gunzip(ref,out);R=readtable(tmp{1},'TextType','string');delete(tmp{1});
   ctx=struct('Target',target,'Protocol',design,'OuterFold',K.OuterFold,'TestSeed',0,'ModelID',"");result=table;models={};tuning=table;
   for method=["IndependentLocationGP","LowRankGP","StateInterpolation"]
    params=struct;
    if method=="LowRankGP",[params,tuning,inner]=dt_grouped_tune(tr,method,cfg,ctx);end
    if method=="IndependentLocationGP",m=fit_independent(tr,cfg);pred=predict_independent(m,te);else,m=dt_fit(tr,method,params,cfg);pred=dt_predict(m,te);end
    Q=R(R.Method==method,:);[ok,ix]=ismember(te.CaseID+"|"+te.LocationID,Q.CaseID+"|"+Q.LocationID);assert(all(ok)&&height(te)==height(Q));difference=max(abs(pred-Q.PredLogDamage(ix)));
    assert(difference<5e-7,'Reference prediction differs: %s %s %.17g',design,id,difference);
    Z=te;Z.Method=repmat(method,height(Z),1);Z.PredLogDamage=pred;Z.ResidualLogDamage=Z.LogDamage-pred;result=[result;Z];models{end+1}=struct('Method',method,'Parameters',params,'Model',m);
    checks=[checks;table(design,string(id),method,height(te),difference,'VariableNames',{'Design','Unit','Method','PredictionRows','MaximumPredictionDifference'})];
   end
   writetable(result,fullfile(out,'Predictions.csv'));writetable(tuning,fullfile(out,'InnerSelection.csv'));save(fullfile(out,'Models.mat'),'models','-v7.3');
   fprintf('ALLOCATION REFERENCE %s %s complete.\n',design,id);
  end
 end
end
writetable(checks,fullfile(outputRoot,'PredictionComparison.csv'));
end
