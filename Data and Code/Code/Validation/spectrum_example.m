function spectrum_example(packageRoot,dest)
caseID="DLC12|a0|u10|s1";
base=fullfile(packageRoot,'Derived');
info=readtable(fullfile(base,'HistoryIndex.csv'),'TextType','string');
h=info(info.CaseID==caseID,:);
assert(height(h)==1 && h.Duration_s==600 && h.NumSamples==12001);
map=readtable(fullfile(base,'DamageCellMap.csv'),'TextType','string');
rows=map(map.CaseID==caseID & map.StationIndex==1 & map.Target=="My",:);
assert(height(rows)==6 && all(rows.SourceColumn==9));
a=load(fullfile(packageRoot,'Raw',h.SourceFile),h.CaseName);
table1=a.(h.CaseName);
v=double(table1{:,rows.SourceColumn(1)});
t=double(table1{:,1});
assert(numel(t)==h.NumSamples && abs(t(end)-t(1)-h.Duration_s)<1e-6);
mat=pmr_astm_three_point(v);
reference=rainflow(v);
reference=reference(reference(:,2)>0,:);
assert(isequal(sortrows(mat(:,1:3)),sortrows(reference(:,1:3))));
assert(all(abs(v(mat(:,4))-v(mat(:,5)))==mat(:,2)));
assert(all((v(mat(:,4))+v(mat(:,5)))/2==mat(:,3)));
mat=sortrows(mat,[-2,4,5]);
n=mat(:,1); r=mat(:,2); m=mat(:,3);
total=sum(n); peak=max(v)-min(v);
assert(sum(n==1)==738 && sum(n==.5)==18 && total==747);
inside=min(n,max(0,.05*total-(cumsum(n)-n)));
assert(abs(sum(inside)-.05*total)<1e-10);
u3=n.*r.^3;u5=n.*r.^5;
j3=sum(u3)/h.Duration_s;j5=sum(u5)/h.Duration_s;
p3=sum(u3)/total/peak^3;p5=sum(u5)/total/peak^5;
fraction3=sum(inside.*r.^3)/sum(u3);fraction5=sum(inside.*r.^5)/sum(u5);
weightedRange=sqrt(j5/j3);
assert(abs(weightedRange/sqrt(sum(u3.*r.^2)/sum(u3))-1)<1e-12);
tab=table(n,r,m,mat(:,4),mat(:,5),t(mat(:,4))-t(1),t(mat(:,5))-t(1),inside,u3/sum(u3),u5/sum(u5), ...
    'VariableNames',{'Count','Range_Nm','SignedMean_Nm','FirstIndex','LastIndex','Start_s','End_s','CountInLargest05','FractionThird','FractionFifth'});
writetable(tab,fullfile(dest,'ExampleCycles.csv'));
sample=table(caseID,peak,h.Duration_s,total,total/h.Duration_s,p3,p5,j3,j5,weightedRange,fraction3,fraction5,...
    'VariableNames',{'CaseID','PeakToPeak_Nm','Duration_s','Count','Rate_per_s','P3','P5','MomentRate3','MomentRate5','WeightedRange_Nm','Share3','Share5'});
writetable(sample,fullfile(dest,'ExampleSpectrum.csv'));
targets=readtable(fullfile(base,'Spectra','AnalysisRows.csv'),'TextType','string');
torsion=map(map.CaseID==caseID & map.StationIndex==1 & map.Target=="Mz",:);
assert(height(torsion)==3 && all(torsion.SourceColumn==10));
torsionMoment=double(table1{:,torsion.SourceColumn(1)});
counts=pmr_astm_three_point(torsionMoment);
control=rainflow(torsionMoment);
assert(isequal(sortrows(counts(:,1:3)),sortrows(control(control(:,2)>0,1:3))));
torsionJ3=sum(counts(:,1).*counts(:,2).^3)/h.Duration_s;
torsionJ5=sum(counts(:,1).*counts(:,2).^5)/h.Duration_s;
rows=[rows;torsion];
for k=1:height(rows)
    y=readmatrix(fullfile(base,'Damage_Labels.xlsx'),'Sheet',rows.SourceSheet(k),'Range',rows.SourceCell(k),'UseExcel',false);
    z=targets(targets.CaseID==caseID & targets.Target==rows.Target(k) & targets.LocationID==rows.LocationID(k),:);
    assert(height(z)==1 && abs(y(1)/z.Damage-1)<1e-11);
    if rows.Target(k)=="My"
        assert(max(abs([z.MomentRate3/j3,z.MomentRate5/j5,z.P3/p3,z.P5/p5]-1))<1e-11);
    else
        ym=readmatrix(fullfile(base,'Damage_Labels.xlsx'),'Sheet',rows.PairedSheet(k),'Range',rows.PairedCell(k),'UseExcel',false);
        assert(ym(1)==y(1));
        assert(max(abs([z.MomentRate3/torsionJ3,z.MomentRate5/torsionJ5]-1))<1e-11);
    end
    rows.Damage(k)=y(1);
    rows.MomentRate3(k)=z.MomentRate3;
    rows.MomentRate5(k)=z.MomentRate5;
end
rows.Rate_per_s=rows.Damage/h.Duration_s;
writetable(rows,fullfile(dest,'ExampleResponseCells.csv'));
end
