function y=dt_predict(model,T)
assert(isfield(model,'LocationRegistry'),'DTotal:MissingModelRegistry', ...
    'Saved model lacks LocationRegistry; refit with the current package.');
dt_validate_physical_table(T,"predict", ...
    struct('Environment',model.State.Environment,'LocationRegistry',model.LocationRegistry));
[ok,il]=ismember(T.LocationID,model.Locations);assert(all(ok),'Unregistered output location');
switch model.Method
    case {"LookupMean","LookupMedian"}
        [ok,ic]=ismember(T.ConditionID,model.State.Conditions);assert(all(ok),'Lookup requires an observed training condition');
        y=model.State.Y(sub2ind(size(model.State.Y),ic,il));
    case "StateInterpolation"
        [conditions,ia,it]=unique(T.ConditionID,'sorted');Q=T(ia,:);pred=zeros(numel(conditions),numel(model.Locations));
        E=model.State.Environment;
        for i=1:height(Q)
            k=find(E.DLC==Q.DLC(i));assert(~isempty(k),'Unseen DLC cannot be interpolated');
            d=sqrt(((E.WindSpeed(k)-Q.WindSpeed(i))/model.EnvScale(1)).^2+ ...
                ((E.InflowAngle(k)-Q.InflowAngle(i))/model.EnvScale(2)).^2);
            [d,ord]=sort(d);k=k(ord);
            if d(1)<1e-12,w=1;k=k(1);
            else,n=min(model.NumNeighbors,numel(k));k=k(1:n);w=1./d(1:n).^model.Power;w=w/sum(w);end
            pred(i,:)=w(:)'*model.State.Y(k,:);
        end
        y=pred(sub2ind(size(pred),it,il));
    case "LSBoost"
        assert(all(ismember(T.DLC,string(model.DLCLevels))),'Unseen DLC category');
        X=table(categorical(T.DLC,model.DLCLevels),T.InflowAngle,T.WindSpeed,T.Height, ...
            categorical(T.Member,model.MemberLevels),T.Azimuth, ...
            'VariableNames',{'DLC','InflowAngle','WindSpeed','Height','Member','Azimuth'});
        y=predict(model.Core,X);
    case "LowRankGP"
        [~,ia,it]=unique(T.ConditionID,'sorted');E=T(ia,:);
        assert(all(ismember(E.DLC,model.DLCLevels)),'Unseen DLC category');
        X=[E.WindSpeed E.InflowAngle];
        for j=1:numel(model.DLCLevels),X=[X double(E.DLC==model.DLCLevels(j))];end
        scores=zeros(height(E),model.Rank);
        for j=1:model.Rank
            if isnumeric(model.GP{j}),scores(:,j)=model.GP{j};else,scores(:,j)=predict(model.GP{j},X);end
        end
        scores=scores.*model.ScoreScale;
        P=scores*model.Basis'+model.Center;y=P(sub2ind(size(P),it,il));
    otherwise,error('Unknown method');
end
y=y(:);assert(all(isfinite(y)),'Nonfinite point prediction');
end
