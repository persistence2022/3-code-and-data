function fold = dt_condition_folds(T,K,randomSeed)
arguments
    T table
    K (1,1) double {mustBeInteger,mustBePositive}
    randomSeed (1,1) double = 20260908
end
[ids,ia] = unique(string(T.ConditionID),'sorted');
states = string(T.DLC(ia));
assignment = zeros(numel(ids),1);
rs = RandStream('mt19937ar','Seed',randomSeed);
levels = unique(states,'sorted');
offset = 0;
for j = 1:numel(levels)
    idx = find(states==levels(j));
    idx = idx(randperm(rs,numel(idx)));
    assignment(idx) = mod((0:numel(idx)-1)'+offset,K)+1;
    offset = mod(offset+numel(idx),K);
end
[ok,loc] = ismember(string(T.ConditionID),ids);
assert(all(ok),'Condition assignment is incomplete.');
fold = assignment(loc);
end
