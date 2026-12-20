function y=predict_independent(model,T)
dt_validate_physical_table(T,"predict",struct('Environment',model.Environment,'LocationRegistry',model.LocationRegistry));
[ok,il]=ismember(T.LocationID,model.Locations);assert(all(ok));
[~,ia,it]=unique(T.ConditionID,'sorted');E=T(ia,:);
assert(all(ismember(E.DLC,model.DLCLevels)));
X=[E.WindSpeed E.InflowAngle];
for k=1:numel(model.DLCLevels),X=[X double(string(E.DLC)==model.DLCLevels(k))];end
Y=zeros(height(E),numel(model.Locations));
for j=1:numel(model.Locations)
 if isnumeric(model.GP{j}),Y(:,j)=model.GP{j};else,Y(:,j)=predict(model.GP{j},X);end
end
Y=Y.*model.OutputScale+model.Center;y=Y(sub2ind(size(Y),it,il));y=y(:);
assert(all(isfinite(y)));
end
