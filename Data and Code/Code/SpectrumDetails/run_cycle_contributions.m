function run_cycle_contributions(packageRoot,out,scope)
arguments
    packageRoot (1,1) string
    out (1,1) string
    scope (1,1) string {mustBeMember(scope,["pilot","formal"])} = "formal"
end
if ~isfolder(out), mkdir(out); end
source=fullfile(packageRoot,"Derived","Spectra");
tol=1e-10;
rows=readtable(fullfile(source,"AnalysisRows.csv"),TextType="string");
O=readtable(fullfile(packageRoot,"Derived","OuterAssignments.csv"),TextType="string");
I=readtable(fullfile(source,"Independent_CycleBinary_Index.csv"),TextType="string");
S=readtable(fullfile(source,"SpectrumDescriptors.csv"),TextType="string");
key=@(T) T.CaseID+"|"+T.LoadComponent+"|"+T.StationIndex;
[yes,ix]=ismember(key(I),key(S));
assert(all(yes)&&height(I)==4704&&numel(unique(ix))==height(S));
S=S(ix,:);
assert(height(rows)==21168 && numel(unique(rows.ConditionID))==56)
f=fopen(fullfile(source,"Cycles_Count_Range_float64le.bin"),"r","ieee-le");
assert(f>=0);
cycles=fread(f,[2 inf],"double")';
fclose(f);
assert(all(cycles(:,1)>0 & cycles(:,2)>=0));
assert(isequal(I.OffsetPairs,[0;cumsum(I.NumberPairs(1:end-1))]) && sum(I.NumberPairs)==height(cycles))
parts=[0.01 0.05 0.10];
C=I(:,{'CaseID','LoadComponent','StationIndex'});
Z=zeros(height(C),6);
for h=1:height(C)
    c=cycles(I.OffsetPairs(h)+(1:I.NumberPairs(h)),:);
    [d,j]=sort(c(:,2),'descend');
    n=c(j,1); total=sum(n); assert(total==S.EquivalentCycles(h));
    use=min(n,max(0,total*parts-[0;cumsum(n(1:end-1))]));
    assert(max(abs(sum(use)/total-parts))<1e-12)
    v=(d/S.PeakToPeak(h)).^3/total;
    Z(h,1:2:5)=v'*use;
    Z(h,2:2:6)=v'*(n-use);
end
assert(min(Z,[],"all")>0 && all(isfinite(Z),"all"));
assert(max(abs((Z(:,1:2:5)+Z(:,2:2:6))./S.P3-1),[],"all")<tol)
models=["C1","C3","Upper01","Rest99","Upper05","Rest95","Upper10","Rest90"];
C=[C,array2table(Z,'VariableNames',cellstr(models(3:end)))];
writetable(C,fullfile(out,"CycleContributions.csv"));
models=[models "L2" "L2Upper05" "L2Rest95" "RD" "RDUpper05" "RDRest95"];
[yes,ix]=ismember(rows.CaseID+"|"+rows.Target+"|"+rows.StationIndex,key(I));
assert(all(yes)&&max(abs(rows.P3./S.P3(ix)-1))<tol)
X=log10([rows.PeakToPeak rows.CycleRate rows.P3 Z(ix,:)]);
assert(all(isfinite(X),"all"))
penalty=[1e-6 1e-4 1e-2 1 100];
speeds=unique(rows.WindSpeed);
order=[2 22 24 10 12 14 16 20 4 6 8 18];
assert(isequal(sort(order),speeds'))
[~,speedindex]=ismember(rows.WindSpeed,order);
[~,~,cls]=unique(rows.DLC);
dlcDesign=[ones(height(rows),1),double(cls==(2:5))];
splits=["P1","P2","Speed"];
if scope=="pilot",splits="P1";end
predictions={}; selection={}; foldInfo={}; a=0; nfits=0;
for s=1:numel(splits)
    pred=nan(height(rows),numel(models));
    outer=zeros(height(rows),1);
    if s<3
        o=O(O.Partition==s,:);
        [ok,ind]=ismember(rows.CaseID,o.CaseID);
        assert(all(ok) && numel(unique(o.CaseID))==height(o))
        fold=o.OuterFold(ind);
    else
        [~,fold]=ismember(rows.WindSpeed,speeds);
    end
    folds=unique(fold)';
    if scope=="pilot",folds=1;end
    for k=folds
        holdout=fold==k;
        assert(isempty(intersect(rows.ConditionID(holdout),rows.ConditionID(~holdout))))
        if s==3
            assert(isempty(intersect(rows.WindSpeed(holdout),rows.WindSpeed(~holdout))))
        end
        outer(holdout)=outer(holdout)+1;
        for target=["My","Mz"]
            comp=rows.Target==target;
            if s==3
                inner=1+mod(speedindex-1,3);
            else
                path=fullfile(packageRoot,"Derived","SpectrumReference",sprintf("P%d_F%d_%s_PeakToPeak",s,k,target));
                m=readtable(fullfile(path,"InnerConditions.csv"),TextType="string");
                assert(isequal(sort(m.ConditionID),unique(rows.ConditionID(~holdout & comp))))
                [~,ii]=ismember(rows.ConditionID,m.ConditionID);
                inner=zeros(height(rows),1); inner(~holdout)=m.InnerFold(ii(~holdout));
            end
            inner(holdout)=0;
            for g=1:3
                assert(numel(unique(cls(inner>0 & inner~=g)))==5)
                assert(isempty(intersect(rows.ConditionID(inner==g),rows.ConditionID(inner~=g))))
            end
            b=unique(table(rows.ConditionID(comp),rows.WindSpeed(comp),inner(comp),'VariableNames',{'ConditionID','WindSpeed','InnerFold'}),'rows');
            assert(height(b)==56)
            b.OuterFold=repmat(k,56,1); b.Target=repmat(target,56,1); b.Partition=repmat(splits(s),56,1);
            foldInfo{end+1}=b;
            for l=unique(rows.LocationID(comp))'
                mask=comp & rows.LocationID==l;
                test=mask & holdout;
                learn=mask & ~holdout;
                for j=1:numel(models)
                    columns=[1 2];
                    if j>1 && j<=8,columns=[1 2 j+1];end
                    if j>8
                        selected=[3 6 7];
                        columns=[1 2 selected(mod(j-9,3)+1)];
                    end
                    if j>11
                        offset=X(:,columns)*[3;1;1];
                        intercept=dlcDesign(learn,:)\(rows.LogRate(learn)-offset(learn));
                        pred(test,j)=offset(test)+dlcDesign(test,:)*intercept+log10(rows.Duration(test));
                        continue
                    end
                    linear=j>8;
                    score=zeros(1,numel(penalty));
                    for g=1:3
                        va=mask & inner==g;
                        it=learn & ~va;
                        yhat=applyRidge(X(it,columns),dlcDesign(it,:),rows.LogRate(it),X(va,columns),dlcDesign(va,:),penalty,linear);
                        score=score+sum((yhat-rows.LogRate(va)).^2,1);
                    end
                    [mse,best]=min(score/sum(learn)); lambda=penalty(best);
                    pred(test,j)=applyRidge(X(learn,columns),dlcDesign(learn,:),rows.LogRate(learn),X(test,columns),dlcDesign(test,:),lambda,linear)+log10(rows.Duration(test));
                    nfits=nfits+1;
                    selection(nfits,:)={splits(s),k,target,l,models(j),lambda,mse};
                end
            end
        end
    end
    chosen=outer>0;
    assert(all(outer(chosen)==1)&&all(isfinite(pred(chosen,:)),'all'));
    if scope=="formal",assert(all(chosen));end
    p=rows(chosen,{'CaseID','ConditionID','DLC','WindSpeed','Target','LocationID','Damage','LogDamage'});
    p.Partition=repmat(splits(s),height(p),1); p.OuterFold=fold(chosen);
    a=a+1;predictions{a}=[p,array2table(pred(chosen,:),'VariableNames',cellstr(models))];
end
writetable(vertcat(foldInfo{:}),fullfile(out,"Folds.csv"));
writetable(cell2table(selection,'VariableNames',{'Partition','OuterFold','Target','LocationID','Model','Lambda','InnerMSE'}),fullfile(out,"RidgePenalties.csv"));
writetable(vertcat(predictions{:}),fullfile(out,"PredictedLogDamage.csv"));
end

function pred=applyRidge(X,U,y,V,W,grid,linear)
    mu=mean(X);sd=std(X);sd(sd<1e-12)=1;
    if linear
        x=X;v=V;
    else
        x=expandTerms((X-mu)./sd);
        v=expandTerms((V-mu)./sd);
    end
    mu=mean(x);sd=std(x);sd(sd<1e-12)=1;
    A=[U,(x-mu)./sd];
    B=[W,(v-mu)./sd];
    penalty=diag([zeros(1,size(U,2)) ones(1,size(x,2))]);
    G=A'*A/length(y);
    rhs=A'*y/length(y);
    pred=zeros(size(B,1),numel(grid));
    for i=1:numel(grid)
        pred(:,i)=B*((G+grid(i)*penalty)\rhs);
    end
end

function X=expandTerms(z)
    x=z(:,1);y=z(:,2);
    X=[x y x.^2 x.*y y.^2 x.^3 x.^2.*y x.*y.^2 y.^3 z(:,3:end)];
end
