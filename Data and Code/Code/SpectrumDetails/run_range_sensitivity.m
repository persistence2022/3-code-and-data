function run_range_sensitivity(packageRoot,out,scope)
arguments
    packageRoot (1,1) string
    out (1,1) string
    scope (1,1) string {mustBeMember(scope,["sample","study"])}="study"
end
if ~isfolder(out), mkdir(out); end
t=readtable(fullfile(packageRoot,"Derived","Spectra","AnalysisRows.csv"),TextType="string");
assert(height(t)==21168 && all(t.PeakToPeak>0 & t.P3>0 & t.CycleRate>0));
models=["L1","L2","Q","C2","C1","C3"];
grid=[1e-6 1e-4 1e-2 1 100];
speeds=unique(t.WindSpeed);
order=[2 22 24 10 12 14 16 20 4 6 8 18];
assert(isequal(sort(order),speeds'))
G=unique(t(:,{'Target','LocationID'}),'rows');
assert(height(G)==63)
groups=1:height(G);
if scope=="sample",groups=[1 43];end
pred=cell(numel(groups),numel(models));
fits=cell(numel(groups)*numel(models)*12,8);
n=0;
for p=1:numel(groups)
    j=groups(p);
    q=t(t.Target==G.Target(j) & t.LocationID==G.LocationID(j),:);
    assert(height(q)==336 && numel(unique(q.CaseID))==336);
    x=log10([q.PeakToPeak q.CycleRate q.P3]);
    [~,ix]=ismember(q.WindSpeed,order);
    [~,~,d]=unique(q.DLC);
    dlc=[ones(height(q),1),double(d==(2:5))];
    inner=1+mod(ix-1,3);
    for m=1:numel(models)
        model=models(m);
        v=q(:,{'CaseID','ConditionID','WindSpeed','Target','LocationID','StationIndex','LogDamage'});
        v.Model=repmat(model,height(v),1);
        v.LogRange=x(:,1);
        v.TrainMin=nan(height(v),1);
        v.PredLogDamage=nan(height(v),1);
        v.Slope=nan(height(v),1);
        v.Extension=nan(height(v),1);
        for k=1:12
            holdout=q.WindSpeed==speeds(k);
            train=~holdout;
            loss=zeros(size(grid));
            for g=1:3
                va=inner==g & train;
                it=train & ~va;
                assert(~any(ismember(q.WindSpeed(it),q.WindSpeed(va|holdout))) && rank(dlc(it,:))==5)
                z=regress_range(x,dlc,q.LogRate,it,va,model,grid);
                loss=loss+sum((q.LogRate(va)-z).^2);
            end
            [best,h]=min(loss/nnz(train));
            lambda=grid(h);
            [z,s,change]=regress_range(x,dlc,q.LogRate,train,holdout,model,lambda);
            v.TrainMin(holdout)=min(x(train,1));
            v.PredLogDamage(holdout)=z+log10(q.Duration(holdout));
            v.Slope(holdout)=s;
            v.Extension(holdout)=change;
            n=n+1;
            fits(n,:)={G.Target(j),G.LocationID(j),k,speeds(k),model,lambda,best,nnz(train)};
        end
        assert(all(isfinite([v.PredLogDamage;v.Slope;v.Extension])))
        pred{p,m}=v;
    end
end
P=vertcat(pred{:});
assert(height(P)==numel(groups)*336*6 && n==size(fits,1))
writetable(P,fullfile(out,'RangePredictions.csv'));
writetable(cell2table(fits,'VariableNames',{'Target','LocationID','OuterFold','WindSpeed','Model','Lambda','InnerMSE','Training'}),fullfile(out,'RangeFits.csv'));
fprintf('Range sensitivity: %d channel fits and %d responses.\n',n,height(P));
end

function [z,sl,change]=regress_range(x,U,y,it,te,name,grid)
    mu=mean(x(it,:));sd=std(x(it,:));sd(sd<1e-12)=1;
    if name=="L1" || name=="L2",mu(:)=0;sd(:)=1;end
    [terms,d]=basis((x-mu)./sd,name);
    b=mean(terms(it,:));r=std(terms(it,:));r(r<1e-12)=1;
    A=[U (terms-b)./r];
    G=A(it,:)'*A(it,:)/nnz(it);
    rhs=A(it,:)'*y(it)/nnz(it);
    K=diag([zeros(1,5),ones(1,numel(b))]);
    B=zeros(size(G,1),numel(grid));
    for k=1:numel(grid), B(:,k)=(G+grid(k)*K)\rhs; end
    z=A(te,:)*B;
    if nargout>1
        weights=B(6:end,:)./r';
        sl=(d(te,:)*weights)/sd(1);
        Z=x(te,:);Z(:,1)=max(min(x(it,1)),Z(:,1));
        edge=basis((Z-mu)./sd,name);
        change=(terms(te,:)-edge)*weights;
    end
end

function [a,b]=basis(v,label)
    x=v(:,1);y=v(:,2);s=v(:,3);u=ones(size(x));o=zeros(size(x));
    a=[x y];b=[u o];
    if label=="L1",return;end
    if label=="L2",a=[a s];b=[b o];return;end
    if label=="C2"
        a=[a s x.^2 x.*y x.*s y.^2 y.*s s.^2];b=[b o 2*x y s o o o];
        return;
    end
    a=[a x.^2 x.*y y.^2];b=[b 2*x y o];
    if label=="Q",return;end
    a=[a x.^3 x.^2.*y x.*y.^2 y.^3];b=[b 3*x.^2 2*x.*y y.^2 o];
    if label=="C3",a=[a s];b=[b o];end
end
