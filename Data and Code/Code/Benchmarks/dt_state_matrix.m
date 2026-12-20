function S=dt_state_matrix(T)
registry=dt_validate_physical_table(T,"train");
[conditions,ia,ic]=unique(T.ConditionID,'sorted'); locations=unique(T.LocationID,'sorted');
[ok,il]=ismember(T.LocationID,locations); assert(all(ok));
nc=numel(conditions); nl=numel(locations);
N=accumarray([ic il],1,[nc nl]); assert(all(N(:)>0),'Incomplete response vector in training data');
Y=accumarray([ic il],T.LogDamage,[nc nl],@sum)./N;
if ismember('Damage',T.Properties.VariableNames)
    D=accumarray([ic il],T.Damage,[nc nl],@sum)./N;
else
    D=nan(nc,nl);
end
S=struct('Conditions',conditions,'Locations',locations,'Y',Y,'D',D,'Counts',N, ...
    'Environment',T(ia,{'ConditionID','DLC','InflowAngle','WindSpeed'}), ...
    'LocationRegistry',registry.LocationRegistry,'CaseCounts',registry.CaseCounts, ...
    'BalancedConditionCounts',registry.BalancedConditionCounts);
end
