function result=pmr_validate_zero_cycle_export(outputDir)
if ~isfolder(outputDir),mkdir(outputDir);end
x=ones(5,1)*7;t=(0:4)'*.05;c=rainflow(x);c=c(c(:,2)>0,:);
independent=pmr_astm_three_point(x);a=sortrows(c(:,1:3));b=sortrows(independent(:,1:3));
assert(isequal(size(a),size(b)));if isempty(a),maxScaledDifference=0;else,maxScaledDifference=max(abs(a-b)./max(1,abs(a)),[],'all');end
variation=sum(abs(diff(x)));summed=2*sum(c(:,1).*c(:,2));assert(variation==0 && summed==0 && maxScaledDifference==0);
C=[c(:,1:2),c(:,2)/2,c(:,3:5),t(c(:,4)),t(c(:,5))];assert(isequal(size(C),[0 8]));
save(fullfile(outputDir,'ConstantHistoryZeroCycles.mat'),'C');loaded=load(fullfile(outputDir,'ConstantHistoryZeroCycles.mat'));assert(isequal(size(loaded.C),[0 8]));
cols={'Count','RangeNative','TrueHalfRangeNative','MeanNative','StartIndex','EndIndex','StartTime_s','EndTime_s'};
E=array2table(C,'VariableNames',cols);writetable(E,fullfile(outputDir,'ConstantHistoryZeroCycles.csv'));
M=pmr_markov_matrix(zeros(0,3),[0 1],[0 1],.5,.5);assert(nnz(M.Counts)==0 && M.TotalCycleCount==0);
result=table(true,true,true,0,0,'VariableNames',{'ZeroCycleMATRoundTrip','ZeroCycleCSVWritten','ZeroCountMarkov','MaxCycleDifference','ConservationError'});
writetable(result,fullfile(outputDir,'ZeroCycleWorkflowChecks.csv'));
end
