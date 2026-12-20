function data=dt_load_data(cfg)
names=["bar11","bar12","bar21","bar22","bar31","bar32"];
members=["Tower","Tower","Brace","Brace","Horizontal","Horizontal"];
parts=cell(6,1);
for j=1:6
    C=readcell(cfg.Workbook,'Sheet',names(j),'UseExcel',false);
    expected=["设计载荷工况","入流角","风速","风种子","计算高度","疲劳损伤My","疲劳损伤Mz"];
    assert(size(C,2)==7 && isequal(string(C(1,1:7)),expected), ...
        'DTotal:WorkbookColumnSchema','Workbook sheet %s has unexpected column names or order.',names(j));
    C=C(2:end,1:7);
    assert(size(C,1)==2394,'Unexpected workbook row count in %s',names(j));
    dlc=string(C(:,1)); alpha=parseNumber(string(C(:,2)),"angle");
    u=parseNumber(string(C(:,3)),"wind"); seed=parseNumber(string(C(:,4)),"seed");
    h=parseNumber(string(C(:,5)),"height"); dmy=cell2mat(C(:,6)); dmz=cell2mat(C(:,7));
    n=numel(u); member=repmat(members(j),n,1); az=repmat(45*mod(j+1,2),n,1);
    cond=dlc+"|a"+compose('%g',alpha)+"|u"+compose('%g',u);
    caseid=cond+"|s"+compose('%d',seed);
    location=compose('h%04.1f',h)+"|"+member+"|az"+compose('%d',az);
    duration=zeros(n,1); durations=[600 60 180 180 300 100 600];
    dlcs=["DLC12","DLC24A","DLC24B","DLC24C","DLC31","DLC41","DLC64"];
    for k=1:numel(dlcs),duration(dlc==dlcs(k))=durations(k);end
    assert(all(duration>0),'Unknown DLC code');
    parts{j}=table(dlc,alpha,u,h,member,az,seed,caseid,cond,location,duration,dmy,dmz, ...
        'VariableNames',{'DLC','InflowAngle','WindSpeed','Height','Member','Azimuth','Seed','CaseID','ConditionID','LocationID','Duration','DamageMy','DamageMz'});
end
T=vertcat(parts{:}); assert(all(isfinite(T.DamageMy)&T.DamageMy>0 & isfinite(T.DamageMz)&T.DamageMz>0));
key=T.CaseID+"|"+compose('%g',T.Height)+"|"+T.Member;
[g,keys]=findgroups(key); counts=splitapply(@numel,T.DamageMz,g);
dif=splitapply(@(x)max(x)-min(x),T.DamageMz,g);
assert(numel(keys)==7182 && all(counts==2) && all(dif==0),'Paired torsional values differ');
data.My=T; data.My.Damage=T.DamageMy; data.My.LogDamage=log10(T.DamageMy);
data.Mz=T(T.Azimuth==0,:); data.Mz.Damage=data.Mz.DamageMz; data.Mz.LogDamage=log10(data.Mz.DamageMz);
data.My=removevars(data.My,{'DamageMy','DamageMz'}); data.Mz=removevars(data.Mz,{'DamageMy','DamageMz'});
data.RepeatedDLCs=["DLC12","DLC24A","DLC24B","DLC24C","DLC64"];
assert(numel(unique(T.CaseID))==342 && numel(unique(T.ConditionID))==62);
for mode=["My","Mz"]
    Q=data.(mode); R=Q(ismember(Q.DLC,data.RepeatedDLCs),:);
    [gc,~]=findgroups(R.ConditionID+"|"+R.LocationID);
    assert(all(splitapply(@(x)numel(unique(x)),R.Seed,gc)==6),'Incomplete six-seed support');
    assert(height(unique(Q(:,{'CaseID','LocationID'}),'rows'))==height(Q),'Duplicate physical key');
end
data.InputHash=dt_sha256(cfg.Workbook);
data.Scope="Lattice-tubular tower with 42 bending and 21 torsional damage channels";
if ~exist(cfg.OutputDir,'dir'),mkdir(cfg.OutputDir);end
design=unique(T(:,{'DLC','ConditionID','CaseID','InflowAngle','WindSpeed','Seed','Duration'}),'rows');
writetable(design,fullfile(cfg.OutputDir,'Input_CaseDesign.csv'));
writetable(table(names',repmat(2394,6,1),'VariableNames',{'Sheet','Rows'}),fullfile(cfg.OutputDir,'Input_WorkbookAudit.csv'));
end
function x=parseNumber(s,kind)
switch kind
    case "angle",s=replace(replace(s,"dm","-"),"d","");
    case "wind",s=erase(s,"v");
    case "seed",s=erase(s,"s");
    case "height",s=erase(s,"m");
end
x=str2double(s); assert(all(isfinite(x)),'Invalid %s labels',kind);
end
