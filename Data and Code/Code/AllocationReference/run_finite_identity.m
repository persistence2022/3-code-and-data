function result=run_finite_identity(packageRoot,outputRoot)
if ~isfolder(outputRoot),mkdir(outputRoot);end
P=readtable(fullfile(packageRoot,'Derived','Spectra','AnalysisRows.csv'),'TextType','string');
assert(height(P)==21168);
assert(height(unique(P(:,{'Target','CaseID','LocationID'})))==height(P));
[g,targets,conditions,locations]=findgroups(P.Target,P.ConditionID,P.LocationID);
assert(max(g)==3528);
out=cell(max(g)*6,11); row=0; maxMeanError=0;maxUnusedError=0;
for i=1:max(g)
    Q=sortrows(P(g==i,:),'Seed');z=Q.LogDamage;
    assert(isequal(Q.Seed,(1:6)'));
    v=var(z,0); mu=mean(z);
    for r=1:6
        A=nchoosek(1:6,r); me=zeros(size(A,1),1); unused=[];
        for a=1:size(A,1)
            mr=mean(z(A(a,:)));me(a)=(mr-mu)^2;
            unused=[unused;(z(setdiff(1:6,A(a,:)))-mr).^2];
        end
        expectedMean=(1/r-1/6)*v;
        e1=abs(mean(me)-expectedMean); maxMeanError=max(maxMeanError,e1);
        assert(e1<2e-11*(1+abs(expectedMean)));
        if r<6
            expectedUnused=(1+1/r)*v; observedUnused=mean(unused);
            e2=abs(observedUnused-expectedUnused);maxUnusedError=max(maxUnusedError,e2);
            assert(e2<2e-11*(1+abs(expectedUnused)));
        else
            expectedUnused=NaN;observedUnused=NaN;
        end
        row=row+1;out(row,:)={targets(i),conditions(i),locations(i),r,size(A,1),numel(unused),v,mean(me),expectedMean,observedUnused,expectedUnused};
    end
end
R=cell2table(out,'VariableNames',{'Target','ConditionID','LocationID','Replicates','SubsetCount','UnusedTestTerms','SampleVariance','MeanMSE_Enumeration','MeanMSE_Identity','UnusedRealizationMSE_Enumeration','UnusedRealizationMSE_Identity'});
writetable(R,fullfile(outputRoot,'FiniteArchive_Identity.csv'));
result=struct('status','PASS','runtime',version,'release',version('-release'), ...
    'groups',max(g),'observations',height(P),'group_replicate_checks',height(R), ...
    'max_absolute_mean_identity_error',maxMeanError, ...
    'max_absolute_unused_test_identity_error',maxUnusedError);
f=fopen(fullfile(outputRoot,'FiniteArchive_Identity.json'),'w');
assert(f>0);fprintf(f,'%s',jsonencode(result,PrettyPrint=true));fclose(f);
disp(result);
end
