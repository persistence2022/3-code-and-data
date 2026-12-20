function checks=pmr_validate_rainflow()
signals={[],3,[3 3 3],[0 1],[0 1 2],[0 1 0],[0 1 0 -1 0], ...
    [0 0 1 1 0 0 -1 -1 0 0],[0 -2 1 -3 5 -1 3 -4 4 -2 0], ...
    [0 1 0 1 0 1 0]};
names=["Empty","Single","Constant","Two samples","Monotonic","Closed excursion", ...
    "Open endpoint residuals","Plateaus","Nested excursions","Repeated equal ranges"];
rows=cell(numel(signals),1);
for j=1:numel(signals)
    x=signals{j}(:);c=pmr_astm_three_point(x);
    if numel(x)>=3 && any(diff(x)~=0)
        builtin=rainflow(x);builtin=builtin(builtin(:,2)>0,:);reference="MATLAB rainflow";
    elseif numel(x)==2 && x(1)~=x(2)
        builtin=[.5 abs(x(2)-x(1)) mean(x) 1 2];reference="Analytical half cycle; MATLAB requires 3 samples";
    else,builtin=zeros(0,5);reference="Analytical zero-variation boundary";end
    a=sortrows(c(:,1:3));b=sortrows(builtin(:,1:3));
    eq=isequal(size(a),size(b)) && (isempty(a)||max(abs(a-b),[],'all')<1e-12);
    variation=sum(abs(diff(x)));v=2*sum(c(:,1).*c(:,2));
    conservation=abs(v-variation)<=1e-12*max(1,variation);
    if isempty(x),invariance=true;else
        shifted=sortrows(pmr_astm_three_point(x+7));scaled=sortrows(pmr_astm_three_point(3*x));
        base=sortrows(c);invariance=isequal(shifted(:,1:2),base(:,1:2)) && ...
            (isempty(base)||max(abs(shifted(:,3)-base(:,3)-7))<1e-12) && ...
            isequal(scaled(:,1),base(:,1)) && ...
            (isempty(base)||max(abs(scaled(:,2:3)-3*base(:,2:3)),[],'all')<1e-12);
    end
    assert(eq && conservation && invariance,'Boundary test failed: %s',names(j));
    rows{j}=table(names(j),reference,numel(x),size(c,1),sum(c(:,1)),variation,v,eq,conservation,invariance, ...
        'VariableNames',{'Test','ComparisonReference','NSamples','NCycleRecords','EquivalentCycles','TotalVariation','TwiceCountRangeSum','EqualsStatedReference','VariationConserved','ShiftScaleInvariance'});
end
checks=vertcat(rows{:});
end
