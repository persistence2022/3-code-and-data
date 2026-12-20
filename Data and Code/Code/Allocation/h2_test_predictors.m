function Z=h2_test_predictors(T,S)
assert(~any(ismember({'Damage','LogDamage'},T.Properties.VariableNames)),...
    'H2:TargetInPredictors','Test truth columns are not accepted.');
assert(isempty(intersect(unique(T.ConditionID),S.Conditions)),...
    'H2:ConditionLeakage','Test condition occurs in training.');
[conditions,ia,row]=unique(T.ConditionID,'sorted');E=T(ia,:);
assert(all(ismember(E.DLC,S.DLCLevels)));X=[E.WindSpeed E.InflowAngle];
for d=S.DLCLevels',X=[X double(E.DLC==d)];end
[ok,location]=ismember(T.LocationID,S.Locations);assert(all(ok));
Z=struct('X',(X-S.XCenter)./S.XScale,'Conditions',conditions,'RowMap',row,'LocationMap',location);
end
