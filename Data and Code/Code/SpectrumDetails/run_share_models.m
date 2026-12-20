function run_share_models(packageRoot,folder,scope)
arguments
    packageRoot (1,1) string
    folder (1,1) string
    scope (1,1) string {mustBeMember(scope,["example","study"])} = "study"
end
testSingleBranch();
if scope=="example", return; end
A=readtable(fullfile(packageRoot,"Derived","Spectra","AnalysisRows.csv"),TextType="string");
C=readtable(fullfile(folder,"CycleContributions.csv"),TextType="string");
F=readtable(fullfile(folder,"Folds.csv"),TextType="string");
key=@(T) T.CaseID+"|"+T.StationIndex;
[ok,ix]=ismember(A.Target+"|"+key(A),C.LoadComponent+"|"+key(C));
assert(all(ok) && numel(unique(ix))==height(C) && height(A)==21168)
X=log10([A.MomentRate3,A.MomentRate5,C.Upper05(ix)./A.P3]);
assert(all(isfinite(X),"all") && max(X(:,3))<=0)
labels=["RD","RDUpper05","RDShare","R3","R35","R3Share"];
S=unique(A.DLC);
group=double(A.DLC==S');
assert(isequal(S,["DLC12";"DLC24A";"DLC24B";"DLC24C";"DLC64"]))
rows=cell(22*63*6,14); c=0;
outputs=cell(3,1);
parts=["P1","P2","Speed"];
for p=1:numel(parts)
    folds=F(F.Partition==parts(p) & F.InnerFold==0,:);
    [ok,ix]=ismember(A.Target+"|"+A.ConditionID,folds.Target+"|"+folds.ConditionID);
    assert(all(ok) && height(folds)==112)
    num=folds.OuterFold(ix);
    pred=nan(height(A),6);
    for k=unique(num)'
        test=num==k;
        assert(isempty(intersect(A.ConditionID(test),A.ConditionID(~test))))
        if p==3,assert(isempty(intersect(A.WindSpeed(test),A.WindSpeed(~test))));end
        for t=["My","Mz"]
            for loc=unique(A.LocationID(A.Target==t))'
                member=A.Target==t & A.LocationID==loc;
                fit=member & ~test;
                use=member & test;
                assert(sum(fit)+sum(use)==336 && all(sum(group(fit,:))>0))
                for m=1:6
                    [b,offset,condition]=fitSlope(X(fit,:),group(fit,:),A.LogRate(fit),m);
                    pred(use,m)=X(use,:)*b+group(use,:)*offset+log10(A.Duration(use));
                    c=c+1;
                    rows(c,:)={parts(p),k,t,loc,labels(m),b(1),b(2),b(3),condition,...
                        offset(1),offset(2),offset(3),offset(4),offset(5)};
                end
            end
        end
    end
    assert(all(isfinite(pred),"all"))
    Q=A(:,{'CaseID','ConditionID','DLC','WindSpeed','Target','LocationID','LogDamage','Damage'});
    Q.Partition=repmat(parts(p),height(A),1);
    Q.OuterFold=num;
    outputs{p}=[Q,array2table(pred,VariableNames=cellstr(labels))];
end
assert(c==22*63*6)
B=cell2table(rows,VariableNames={'Partition','OuterFold','Target','LocationID','Model',...
    'SlopeJ3','SlopeJ5','SlopeShare','ScaledConditionNumber','DLC12','DLC24A','DLC24B','DLC24C','DLC64'});
writetable(B,fullfile(folder,"ShareCoefficients.csv"))
writetable(vertcat(outputs{:}),fullfile(folder,"SharePredictions.csv"))
end

function [b,offset,condition]=fitSlope(x,u,y,m)
b=zeros(3,1); v=[];
switch m
    case 1, b(1)=1;
    case 2, b([1 3])=1;
    case 3, b(1)=1; v=3;
    case 4, v=1;
    case 5, v=[1 2];
    case 6, v=[1 3];
end
mu=mean(x(:,v),1);
sd=std(x(:,v),0,1);
assert(all(sd>0))
D=[u,(x(:,v)-mu)./sd];
assert(rank(D)==size(D,2))
condition=cond(D);
coef=D\(y-x*b);
offset=coef(1:size(u,2));
if ~isempty(v)
    b(v)=coef(size(u,2)+1:end)./sd(:);
    offset=offset-mu*b(v);
end
end

function testSingleBranch()
q=(1:60)';
u=double(mod(q,5)==(0:4));
x=[log10(2+q),sin(q),log10(0.1+0.01*q)];
a=(1:5)'/10-11;
for truth=[1 1 .9;0 0 0;0 1 .7]
    y=x*truth+u*a;
    [b,z]=fitSlope(x,u,y,6);
    assert(max(abs(b-truth))<1e-10 && max(abs(z-a))<1e-10)
end
for m=[1 3 4 5 6]
    [b,z]=fitSlope(x,u,x(:,1)+u*a,m);
    assert(max(abs(b-[1;0;0]))<1e-10 && max(abs(z-a))<1e-10)
end
end
