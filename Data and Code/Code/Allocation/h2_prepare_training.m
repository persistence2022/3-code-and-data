function S=h2_prepare_training(T,purchasedCases,priorDF)
assert(all(ismember(T.CaseID,purchasedCases)),'H2:Unpurchased','Unexpected unpurchased training response.');
assert(isequal(sort(unique(T.CaseID)),sort(unique(purchasedCases))),'H2:PurchasedMissing','Missing purchase.');
assert(all(isfinite(T.LogDamage)),'H2:Nonfinite','Nonfinite training response.');
[conditions,ia,ic]=unique(T.ConditionID,'sorted');locations=unique(T.LocationID,'sorted');
labels=unique(T.Seed,'sorted');r=numel(labels);n=numel(conditions);nl=numel(locations);
assert(r>=2&&r<=6);[ok,j]=ismember(T.LocationID,locations);assert(all(ok));
[ok,k]=ismember(T.Seed,labels);assert(all(ok));
N=accumarray([ic k j],1,[n r nl]);assert(all(N(:)==1),'H2:Balanced','Each selected label must occur once at every condition/channel.');
Yrep=accumarray([ic k j],T.LogDamage,[n r nl]);Y=reshape(mean(Yrep,2),n,nl);
E=T(ia,{'ConditionID','DLC','WindSpeed','InflowAngle'});levels=unique(E.DLC,'sorted');
assert(numel(levels)==5);X=[E.WindSpeed E.InflowAngle];
for z=1:numel(levels),X=[X double(E.DLC==levels(z))];end
xcenter=mean(X,1);xscale=std(X,0,1);xscale(xscale<1e-9)=1;X=(X-xcenter)./xscale;
ycenter=mean(Y,1);yscale=std(Y,0,1);yscale(yscale<1e-9)=1;
raw=zeros(n,n,nl);shrunk=raw;varTable=table;weight=(r-1)/(r-1+priorDF);
for z=1:nl
    raw(:,:,z)=cov(Yrep(:,:,z)',0);v=diag(raw(:,:,z));pool=zeros(n,1);
    for d=levels',sel=E.DLC==d;pool(sel)=mean(v(sel));end
    shrunk(:,:,z)=weight*raw(:,:,z)+(1-weight)*diag(pool);
    vs=diag(shrunk(:,:,z));
    varTable=[varTable;table(conditions,repmat(locations(z),n,1),E.DLC,repmat(r,n,1),...
        v,pool,vs,vs/r,(1/r-1/6)*vs,'VariableNames',{'ConditionID','LocationID','DLC','PurchasedR',...
        'RawVariance','PoolVariance','ShrunkVariance','PopulationMeanVariance','FiniteSixMeanVariance'})];
end
S=struct('Conditions',conditions,'Locations',locations,'Labels',labels,'R',r,'Environment',E,...
    'DLCLevels',levels,'X',X,'XCenter',xcenter,'XScale',xscale,'Y',Y,'YReplicates',Yrep,...
    'YCenter',ycenter,'YScale',yscale,'RawCovariance',raw,'ShrunkCovariance',shrunk,...
    'ShrinkWeight',weight,'PriorDF',priorDF,'VarianceTable',varTable);
end
