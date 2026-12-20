function registry=dt_validate_physical_table(T,mode,reference)
arguments
    T table
    mode (1,1) string {mustBeMember(mode,["train","predict"])} = "train"
    reference struct = struct
end
required={'ConditionID','LocationID','DLC','WindSpeed','InflowAngle','Height','Member','Azimuth'};
assert(~isempty(T) && all(ismember(required,T.Properties.VariableNames)), ...
    'DTotal:PhysicalTableSchema','Missing physical predictor columns or empty input.');
for name=["ConditionID","LocationID","DLC","Member"]
    value=string(T.(name));
    assert(all(~ismissing(value)&strlength(value)>0),'DTotal:MissingPhysicalIdentifier', ...
        'Missing %s identifiers.',name);
end
for name=["WindSpeed","InflowAngle","Height","Azimuth"]
    value=T.(name);
    assert(isnumeric(value)&&isreal(value)&&iscolumn(value)&&all(isfinite(value)), ...
        'DTotal:InvalidPhysicalPredictor','%s must be a finite real numeric column.',name);
end
environment=unique(T(:,{'ConditionID','DLC','WindSpeed','InflowAngle'}),'rows');
locations=unique(T(:,{'LocationID','Height','Member','Azimuth'}),'rows');
assert(height(environment)==numel(unique(string(environment.ConditionID))), ...
    'DTotal:InconsistentConditionMetadata','One ConditionID maps to multiple environmental predictor tuples.');
assert(height(locations)==numel(unique(string(locations.LocationID))), ...
    'DTotal:InconsistentLocationMetadata','One LocationID maps to multiple spatial predictor tuples.');
registry=struct('Environment',environment,'LocationRegistry',locations);
if mode=="train"
    assert(all(ismember({'CaseID','Seed','LogDamage'},T.Properties.VariableNames)), ...
        'DTotal:TrainingSchema','Training needs CaseID, Seed, and LogDamage.');
    assert(all(isfinite(T.LogDamage))&&isreal(T.LogDamage), ...
        'DTotal:TrainingResponse','Training LogDamage must be finite and real.');
    assert(isnumeric(T.Seed)&&isreal(T.Seed)&&all(isfinite(T.Seed))&&all(T.Seed==fix(T.Seed)), ...
        'DTotal:TrainingSeed','Seed must contain finite integer labels.');
    assert(all(~ismissing(string(T.CaseID))&strlength(string(T.CaseID))>0), ...
        'DTotal:TrainingCaseID','Training CaseID cannot be missing.');
    if ismember('Damage',T.Properties.VariableNames)
        assert(isnumeric(T.Damage)&&isreal(T.Damage)&&all(isfinite(T.Damage)&T.Damage>0), ...
            'DTotal:TrainingDamage','Training Damage must be positive, finite, and real.');
        assert(all(abs(log10(T.Damage)-T.LogDamage)<=1e-10.*max(1,abs(T.LogDamage))), ...
            'DTotal:DamageLogMismatch','Training Damage and LogDamage are inconsistent.');
    end
    keys=string(T.CaseID)+"|"+string(T.LocationID);
    assert(numel(unique(keys))==height(T),'DTotal:DuplicatePhysicalTrainingRow', ...
        'Each training CaseID/LocationID pair must occur exactly once.');
    cases=unique(T(:,{'CaseID','ConditionID','Seed'}),'rows');
    assert(height(cases)==numel(unique(string(cases.CaseID))), ...
        'DTotal:InconsistentCaseMetadata','One CaseID maps to multiple conditions or seeds.');
    pairs=unique(cases(:,{'ConditionID','Seed'}),'rows');
    assert(height(pairs)==height(cases),'DTotal:DuplicateConditionSeed', ...
        'Each condition/seed pair must map to one CaseID.');
    [g,~]=findgroups(string(T.CaseID));counts=splitapply(@numel,T.LocationID,g);
    assert(all(counts==height(locations)),'DTotal:IncompleteTrainingCase', ...
        'Every training CaseID must contain the complete registered location vector.');
    [g,ids]=findgroups(string(cases.ConditionID));caseCounts=splitapply(@numel,cases.CaseID,g);
    registry.CaseRegistry=cases;
    registry.CaseCounts=table(ids,caseCounts,'VariableNames',{'ConditionID','NTrainingCases'});
    registry.BalancedConditionCounts=all(caseCounts==caseCounts(1));
else
    assert(isfield(reference,'Environment')&&isfield(reference,'LocationRegistry'), ...
        'DTotal:MissingModelRegistry','Model lacks predictor registries; refit with the current package.');
    E=reference.Environment;L=reference.LocationRegistry;
    assert(all(ismember(string(T.DLC),unique(string(E.DLC)))), ...
        'DTotal:UnregisteredDLC','Prediction contains an unregistered DLC.');
    [known,at]=ismember(string(environment.ConditionID),string(E.ConditionID));
    if any(known)
        A=environment(known,:);B=E(at(known),:);
        assert(all(string(A.DLC)==string(B.DLC))&& ...
            numericallySame(A.WindSpeed,B.WindSpeed)&&numericallySame(A.InflowAngle,B.InflowAngle), ...
            'DTotal:RegisteredConditionMismatch','Known ConditionID has conflicting environmental metadata.');
    end
    [known,at]=ismember(string(locations.LocationID),string(L.LocationID));
    assert(all(known),'DTotal:UnregisteredLocation','Prediction contains an unregistered output location.');
    B=L(at,:);
    assert(all(string(locations.Member)==string(B.Member))&& ...
        numericallySame(locations.Height,B.Height)&&numericallySame(locations.Azimuth,B.Azimuth), ...
        'DTotal:RegisteredLocationMismatch','Known LocationID has conflicting spatial metadata.');
end
end
function yes=numericallySame(a,b)
yes=all(abs(a-b)<=1e-10.*max(1,max(abs(a),abs(b))));
end
