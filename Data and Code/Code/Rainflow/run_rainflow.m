function result=run_rainflow(packageRoot,outputDir,maxCases)
arguments
    packageRoot (1,1) string
    outputDir (1,1) string
    maxCases (1,1) double=Inf
end
assert(~isfolder(outputDir),'Choose a new output directory.');mkdir(outputDir);
here=fileparts(mfilename('fullpath'));root=packageRoot;
addpath(here);addpath(fullfile(root,'Code','Allocation','dependencies'));
diary(fullfile(outputDir,'RainflowReconstruction.log'));cleanup=onCleanup(@()diary('off'));
assert(strcmp(version('-release'),'2024b'));
fprintf('All-case rainflow start: %s\n',string(datetime('now')));
checks=pmr_validate_rainflow();writetable(checks,fullfile(outputDir,'RainflowBoundaryChecks.csv'));
files=["DLC12(2).mat","DLC24(2).mat","DLC31(2).mat","DLC41(2).mat","DLC64(2).mat"];
rawHeights=[11.5 23 34.5 46 57.5 69 80.5];workbookHeights=11.7*(1:7);
components=["My","Mz"];rows={};caseRows={};fileRows={};ncases=0;
mkdir(fullfile(outputDir,'CyclesByCase'));
for file=files
    path=fullfile(root,'Raw',file);before=dt_sha256(path);timer=tic;S=load(path);names=fieldnames(S);
    fprintf('Loaded %s: %d variables\n',file,numel(names));
    for j=1:numel(names)
        if ncases>=maxCases,break;end
        name=names{j};Q=S.(name);if ~istable(Q),continue;end
        ncases=ncases+1;X=double(Q{:,:});assert(width(Q)==55 && all(isfinite(X),'all'));
        t=X(:,1);assert(max(abs(diff(t)-.05))<1e-8);
        token=regexp(name,'^(DLC12|DLC24A|DLC24B|DLC24C|DLC31|DLC41|DLC64)d(m?)([0-9.]+)v([0-9.]+)s([0-9]+)$','tokens','once');
        assert(numel(token)==5);angle=str2double(token{3});if strcmp(token{2},'m'),angle=-angle;end
        wind=str2double(token{4});seed=str2double(token{5});dlc=string(token{1});
        caseID=dlc+"|a"+compose('%g',angle)+"|u"+compose('%g',wind)+"|s"+compose('%d',seed);
        caseCycles=struct('CaseName',string(name),'CaseID',caseID,'SourceFile',file, ...
            'NativeUnits',"N m",'WindowStart_s',t(1), ...
            'WindowEnd_s',t(end),'SampleInterval_s',.05,'RawStationHeights_m',rawHeights, ...
            'WorkbookHeights_m',workbookHeights,'StationRegistration',"Station index association", ...
            'CycleColumns',["Count","RangeNative","TrueHalfRangeNative","MeanNative","StartIndex","EndIndex","StartTime_s","EndTime_s"], ...
            'Components',components,'Cycles',{cell(7,2)});
        exampleRows={};
        for h=1:7
            for k=1:2
                col=1+6*h+1+k;
                channel=string(Q.Properties.VariableNames{col});
                assert(contains(channel,components(k)));x=X(:,col);
                c=rainflow(x);c=c(c(:,2)>0,:);
                independent=pmr_astm_three_point(x);a=sortrows(c(:,1:3));b=sortrows(independent(:,1:3));
                assert(isequal(size(a),size(b)),'Independent count size mismatch');
                if isempty(a),maxScaledDifference=0;
                else,maxScaledDifference=max(abs(a-b)./max(1,abs(a)),[],'all');end
                assert(isempty(a)||maxScaledDifference<1e-12,'Independent cycles differ');
                variation=sum(abs(diff(x)));summed=2*sum(c(:,1).*c(:,2));
                relativeVariationError=abs(variation-summed)/max(1,variation);assert(relativeVariationError<1e-12);
                assert(all(ismember(c(:,1),[.5 1])) && all(c(:,2)>=0));
                assert(all(c(:,4:5)>=1,'all') && all(c(:,4:5)<=numel(x),'all'));
                if ~isempty(c)
                    assert(max(abs(abs(x(c(:,5))-x(c(:,4)))-c(:,2)))<1e-9*max(1,max(abs(x))));
                    assert(max(abs((x(c(:,5))+x(c(:,4)))/2-c(:,3)))<1e-9*max(1,max(abs(x))));
                end
                C=[c(:,1:2),c(:,2)/2,c(:,3:5),t(c(:,4)),t(c(:,5))];caseCycles.Cycles{h,k}=C;
                rows{end+1}=table(string(name),caseID,dlc,angle,wind,seed,h,rawHeights(h),workbookHeights(h),components(k),col,channel, ...
                    numel(x),t(end)-t(1),size(c,1),sum(c(:,1)==1),sum(c(:,1)==.5),sum(c(:,1)), ...
                    sum(c(:,1).*c(:,2).^3),sum(c(:,1).*c(:,2).^5),variation,summed,relativeVariationError,maxScaledDifference, ...
                    'VariableNames',{'CaseName','CaseID','DLC','InflowAngle','WindSpeed','Seed','StationIndex','RawStationHeight_m','WorkbookHeight_m','LoadComponent','SourceColumn','SourceChannel','NSamples','Duration_s','NCycleRecords','NFullCycleRecords','NHalfCycleRecords','EquivalentCycles','SumCountRangeCubed','SumCountRangeFifth','TotalVariation','TwiceCountRangeSum','RelativeConservationError','IndependentMaxScaledDifference'});
                if ncases==1
                    E=array2table(C,'VariableNames',cellstr(caseCycles.CycleColumns));
                    E.CaseName=repmat(string(name),height(E),1);E.StationIndex=repmat(h,height(E),1);E.RawStationHeight_m=repmat(rawHeights(h),height(E),1);E.LoadComponent=repmat(components(k),height(E),1);
                    exampleRows{end+1}=E;
                end
            end
        end
        destination=fullfile(outputDir,'CyclesByCase',string(name)+'.mat');save(destination,'caseCycles','-v7.3');
        caseRows{end+1}=table(string(name),caseID,file,string('CyclesByCase/'+string(name)+'.mat'),dt_sha256(destination), ...
            'VariableNames',{'CaseName','CaseID','SourceFile','CycleFile','CycleFileSHA256'});
        if ncases==1,writetable(vertcat(exampleRows{:}),fullfile(outputDir,'ExampleCase_All14Channels_Cycles.csv'));end
        if mod(ncases,25)==0,fprintf('Counted %d cases (%d histories)\n',ncases,14*ncases);end
    end
    after=dt_sha256(path);assert(before==after);fileRows{end+1}=table(file,before,after,true,toc(timer), ...
        'VariableNames',{'File','SHA256Before','SHA256After','Unchanged','Seconds'});
    clear S Q X
end
A=vertcat(rows{:});K=vertcat(caseRows{:});F=vertcat(fileRows{:});assert(height(A)==14*ncases);if isinf(maxCases),assert(ncases==342);end;
assert(numel(unique(A.CaseID))==ncases && height(unique(A(:,{'CaseID','StationIndex','LoadComponent'})))==14*ncases);
registered=readtable(fullfile(root,'Derived','CaseIndex.csv'),'TextType','string');
assert(all(ismember(K.CaseID,registered.CaseID)),'Raw CaseID registry mismatch');if isinf(maxCases),assert(isequal(sort(K.CaseID),sort(registered.CaseID)));end
writetable(A,fullfile(outputDir,'RainflowHistoryIndex.csv'));writetable(K,fullfile(outputDir,'RainflowCaseManifest.csv'));writetable(F,fullfile(outputDir,'InputFileIntegrity.csv'));
result=struct('NCases',ncases,'NHistories',height(A),'NCycleRecords',sum(A.NCycleRecords), ...
    'NFullCycleRecords',sum(A.NFullCycleRecords),'NHalfCycleRecords',sum(A.NHalfCycleRecords), ...
    'TotalCycleCount',sum(A.EquivalentCycles), ...
    'BoundaryTestsPassed',height(checks),'IndependentImplementationAllMatched',true, ...
    'MaximumRelativeConservationError',max(A.RelativeConservationError), ...
    'MaximumIndependentScaledDifference',max(A.IndependentMaxScaledDifference), ...
    'NativeUnitConversionApplied',false,'PeriodicClosureApplied',false,'BinningApplied',false, ...
    'LifetimeWeightingApplied',false, ...
    'SourceMethod',"TWS 201 (2024) 112051 section 3.2; ASTM three-point cycle and half-cycle counting", ...
    'NumericImplementation',"MATLAB R2024b rainflow with ASTM three-point comparison");
fid=fopen(fullfile(outputDir,'RainflowReconstructionSummary.json'),'w','n','UTF-8');fprintf(fid,'%s',jsonencode(result,PrettyPrint=true));fclose(fid);
fprintf('ALL_RAINFLOW_COMPLETE: %d cases, %d histories, %d cycle records\n',ncases,height(A),result.NCycleRecords);
end
