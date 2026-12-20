function run_tail_concentration(packageRoot,out)
source=fullfile(packageRoot,'Derived','Spectra');if ~isfolder(out),mkdir(out);end
indexFile=fullfile(source,'Independent_CycleBinary_Index.csv');binaryFile=fullfile(source,'Cycles_Count_Range_float64le.bin');spectrumFile=fullfile(source,'SpectrumDescriptors.csv');
I=readtable(indexFile,'TextType','string');S=readtable(spectrumFile,'TextType','string');assert(height(I)==4704&&height(S)==4704);
keyI=I.CaseID+"|h"+I.StationIndex+"|"+I.LoadComponent;keyS=S.CaseID+"|h"+S.StationIndex+"|"+S.LoadComponent;[found,ix]=ismember(keyI,keyS);assert(all(found));S=S(ix,:);
fid=fopen(binaryFile,'r','ieee-le');assert(fid>=0);cycles=fread(fid,[2,inf],'double')';fclose(fid);
fractions=unique([0,logspace(-3,0,61),.01,.05,.1]);nq=numel(fractions);values3=zeros(height(I),nq);values5=values3;maxCountError=0;maxMomentError=0;
for k=1:height(I)
 C=cycles(I.OffsetPairs(k)+(1:I.NumberPairs(k)),:);[r,order]=sort(C(:,2),'descend');n=C(order,1);N=sum(n);c=[0;cumsum(n)];a3=[0;cumsum(n.*r.^3)];a5=[0;cumsum(n.*r.^5)];
 threshold=N*fractions;values3(k,:)=interp1(c,a3,threshold,'linear')/a3(end);values5(k,:)=interp1(c,a5,threshold,'linear')/a5(end);
 maxMomentError=max([maxMomentError,abs(a3(end)/(S.MomentRate3(k)*S.Duration_s(k))-1),abs(a5(end)/(S.MomentRate5(k)*S.Duration_s(k))-1)]);
 for q=[.01 .05 .1]
  used=min(n,max(0,q*N-c(1:end-1)));maxCountError=max(maxCountError,abs(sum(used)/(q*N)-1));
 end
end
assert(maxCountError<1e-12&&maxMomentError<1e-12);assert(all(values3(:,1)==0&values5(:,1)==0));assert(max(abs(values3(:,end)-1))<1e-12&&max(abs(values5(:,end)-1))<1e-12);
assert(min(diff(values3,1,2),[],'all')>=-1e-12&&min(diff(values5,1,2),[],'all')>=-1e-12);assert(min(values5-values3,[],'all')>=-1e-12);
T=S(:,{'CaseID','ConditionID','DLC','LoadComponent','StationIndex','Duration_s','EquivalentCycles','PeakToPeak','P3','P5'});
for q=[1 5 10]
 [~,j]=min(abs(fractions-q/100));assert(abs(fractions(j)-q/100)<1e-15);T.("Top"+q+"Percent_J3")=values3(:,j);T.("Top"+q+"Percent_J5")=values5(:,j);
end
writetable(T,fullfile(out,'HistoryTailConcentration.csv'));
W=T(:,1:5);for j=1:nq,W.(sprintf('M3_k%03d',j))=values3(:,j);W.(sprintf('M5_k%03d',j))=values5(:,j);end
writetable(W,fullfile(out,'CumulativeTailCurves_Wide.csv'));
writetable(table((1:nq)',fractions',compose('M3_k%03d',(1:nq)'),compose('M5_k%03d',(1:nq)'),'VariableNames',{'GridIndex','EquivalentCycleFraction','M3Column','M5Column'}),fullfile(out,'TailFractionGrid.csv'));
rows={};curverows={};
for comp=["My","Mz"]
 scopes=["ALL";unique(T.DLC)];
 for dlc=scopes'
  mask=T.LoadComponent==comp;if dlc~="ALL",mask=mask&T.DLC==dlc;end
  for m=[3 5]
   V=values3;if m==5,V=values5;end
   for q=[1 5 10]
    [~,j]=min(abs(fractions-q/100));z=V(mask,j);pct=prctile(z,[25 50 75]);
    rows{end+1}=table(comp,dlc,m,q,sum(mask),mean(z),pct(1),pct(2),pct(3),min(z),max(z),'VariableNames',{'LoadComponent','DLC','Order','TopEquivalentCyclePercent','Histories','MeanFraction','Q25','MedianFraction','Q75','MinFraction','MaxFraction'});
   end
   pp=prctile(V(mask,:),[25 50 75],1);
   curverows{end+1}=table(repmat(comp,nq,1),repmat(dlc,nq,1),repmat(m,nq,1),fractions',repmat(sum(mask),nq,1),mean(V(mask,:),1)',pp(1,:)',pp(2,:)',pp(3,:)','VariableNames',{'LoadComponent','DLC','Order','EquivalentCycleFraction','Histories','MeanFraction','Q25','MedianFraction','Q75'});
  end
 end
end
summ=vertcat(rows{:});curve=vertcat(curverows{:});writetable(summ,fullfile(out,'TailConcentrationSummary.csv'));writetable(curve,fullfile(out,'CumulativeCurveSummary.csv'));
end
