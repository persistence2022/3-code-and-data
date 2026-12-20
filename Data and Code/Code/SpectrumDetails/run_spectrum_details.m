function run_spectrum_details(packageRoot,outputRoot)
if ~isfolder(outputRoot),mkdir(outputRoot);end
T=readtable(fullfile(packageRoot,'Derived','Spectra','AnalysisRows.csv'),'TextType','string');withinCondition(T,outputRoot);
run_tail_concentration(packageRoot,fullfile(outputRoot,'TailConcentration'));check_signed_transfer(outputRoot);check_spectrum_boundaries(outputRoot);
end
function withinCondition(T,out)
rows={};coef={};centerRows={};
for target=["My","Mz"]
 D=T(T.Target==target,:);
 for scale=["PeakToPeak","CycleRMS"]
  [X,~]=features(D,scale,"A2_3");[X5,~]=features(D,scale,"A2_5");X=[X X5(:,3)];G=findgroups(D.ConditionID,D.LocationID);
  means=splitapply(@mean,D.LogRate,G);y=D.LogRate-means(G);
  for k=1:4,means=splitapply(@mean,X(:,k),G);X(:,k)=X(:,k)-means(G);end
  C=D(:,{'CaseID','ConditionID','DLC','LocationID','Member','Height'});C.Target=repmat(target,height(C),1);C.Scale=repmat(scale,height(C),1);C.CenteredLogRate=y;C.CenteredLogR=X(:,1);C.CenteredLogNu=X(:,2);C.CenteredLogP3=X(:,3);C.CenteredLogP5=X(:,4);centerRows{end+1}=C;
  members=["All";unique(D.Member)];
  for member=members'
   use=true(height(D),1);if member~="All",use=D.Member==member;end
   yy=y(use);xx=X(use,:);sse0=sum(yy.^2);previous=[];
   for model=["A0","A1","A2_3","A2_5"]
    if model=="A0",cols=1;elseif model=="A1",cols=1:2;elseif model=="A2_3",cols=1:3;else,cols=[1 2 4];end
    beta=pinv(xx(:,cols))*yy;res=yy-xx(:,cols)*beta;sse=sum(res.^2);
    rows{end+1}=table(target,scale,member,model,numel(yy),numel(unique(D.ConditionID(use))),sse,sse0,1-sse/sse0,'VariableNames',{'Target','Scale','Member','Model','Rows','Conditions','ResidualSS','CenteredTotalSS','ExplainedFraction'});
    for j=1:numel(cols),coef{end+1}=table(target,scale,member,model,cols(j),beta(j),'VariableNames',{'Target','Scale','Member','Model','PredictorIndex','Coefficient'});end
   end
  end
 end
end
writetable(vertcat(rows{:}),fullfile(out,'WithinConditionAssociation.csv'));writetable(vertcat(coef{:}),fullfile(out,'WithinConditionCoefficients.csv'));writetable(vertcat(centerRows{:}),fullfile(out,'WithinConditionCenteredRows.csv'));
end
function [X,names]=features(T,scale,model)
if scale=="PeakToPeak",R=T.PeakToPeak;p3=T.P3;p5=T.P5;else,R=T.CycleRMS;p3=T.P3_RMS;p5=T.P5_RMS;end
X=log10(R);names="logR";
if model~="A0",X=[X,log10(T.CycleRate)];names=[names;"logNu"];end
if model=="A2_3",X=[X,log10(p3)];names=[names;"logP3"];elseif model=="A2_5",X=[X,log10(p5)];names=[names;"logP5"];end
assert(all(isfinite(X),'all'));
end
