function run_joint_moments(packageRoot,folder,scope)
arguments
    packageRoot (1,1) string
    folder (1,1) string
    scope (1,1) string {mustBeMember(scope,["example","study"])} = "study"
end
a = [1,repmat(1/2,1,19)];
b = [1,repmat(nthroot(1/2,3),1,4),repmat(nthroot(1/40,3),1,15)];
assert(sum(a.^3)==27/8 && abs(sum(b.^3)-27/8)<1e-12)
assert(numel(a)==numel(b) && max(a)==max(b) && sum(b.^5)>sum(a.^5))
j = (1:65)';
g = double(mod(j,5)==(0:4));
x = [sin(j),cos(j*2),log10(j)];
y = x*[3;4;5]+g*(1:5)';
[coef,intercept] = fitJoint(g,x,y);
assert(max(abs(coef-[3;4;5]))<1e-12 && max(abs(intercept-(1:5)'))<1e-12)
if scope=="example", return; end

A=readtable(fullfile(packageRoot,"Derived","Spectra","AnalysisRows.csv"),TextType="string");
C=readtable(fullfile(folder,"CycleContributions.csv"),TextType="string");
F=readtable(fullfile(folder,"Folds.csv"),TextType="string");
key=@(T) T.CaseID+"|"+T.StationIndex;
[ok,ix]=ismember(A.Target+"|"+key(A),C.LoadComponent+"|"+key(C));
assert(all(ok) && numel(unique(ix))==height(C) && height(A)==21168)
rw = sqrt(A.MomentRate5./A.MomentRate3);
assert(all(rw > 0 & rw <= A.PeakToPeak*(1+1e-12)))
X = log10([A.MomentRate3, rw, C.Upper05(ix)./A.P3]);
assert(all(isfinite(X),"all") && max(X(:,3))<=0)
S=unique(A.DLC);
group=double(A.DLC==S');
assert(isequal(S,["DLC12";"DLC24A";"DLC24B";"DLC24C";"DLC64"]))
parts=["P1","P2","Speed"];
rows=cell(22*63,13); c=0; outputs=cell(3,1);
for p=1:3
    folds=F(F.Partition==parts(p) & F.InnerFold==0,:);
    [ok,ix]=ismember(A.Target+"|"+A.ConditionID,folds.Target+"|"+folds.ConditionID);
    assert(all(ok) && height(folds)==112)
    num=folds.OuterFold(ix);
    pred=nan(height(A),1);
    for k=unique(num)'
        test=num==k;
        assert(isempty(intersect(A.ConditionID(test),A.ConditionID(~test))))
        if p==3, assert(isempty(intersect(A.WindSpeed(test),A.WindSpeed(~test)))); end
        for t=["My","Mz"]
            for loc=unique(A.LocationID(A.Target==t))'
                member=A.Target==t & A.LocationID==loc;
                fit=member & ~test;
                use=member & test;
                assert(sum(fit)+sum(use)==336 && all(sum(group(fit,:))>0))
                [s,off,cn]=fitJoint(group(fit,:),X(fit,:),A.LogRate(fit));
                pred(use)=X(use,:)*s+group(use,:)*off+log10(A.Duration(use));
                c=c+1;
                rows(c,:)={parts(p),k,t,loc,s(1),s(2),s(3),cn,off(1),off(2),off(3),off(4),off(5)};
            end
        end
    end
    assert(all(isfinite(pred)))
    Q=A(:,{'CaseID','Target','LocationID'});
    Q.Partition=repmat(parts(p),height(A),1);
    Q.OuterFold=num;
    Q.R35H=pred;
    outputs{p}=Q;
end
assert(c==1386)
B=cell2table(rows,VariableNames={'Partition','OuterFold','Target','LocationID',...
    'SlopeJ3','SlopeWeightedRange','SlopeShare','ScaledConditionNumber','DLC12','DLC24A','DLC24B','DLC24C','DLC64'});
writetable(B,fullfile(folder,"JointCoefficients.csv"))
writetable(vertcat(outputs{:}),fullfile(folder,"JointPredictions.csv"))
end

function [b,offset,condition] = fitJoint(u,x,y)
mu=mean(x,1);
sd=std(x,0,1);
assert(all(sd>0))
design=[u,(x-mu)./sd];
assert(rank(design)==size(design,2))
condition=cond(design);
theta=design\y;
b=theta(size(u,2)+1:end)./sd(:);
offset=theta(1:size(u,2))-mu*b;
end
