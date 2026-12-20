function matrix=pmr_markov_matrix(cycles,rangeEdges,meanEdges,rangeRepresentatives,meanRepresentatives)
arguments
    cycles (:,:) double
    rangeEdges (1,:) double
    meanEdges (1,:) double
    rangeRepresentatives (1,:) double
    meanRepresentatives (1,:) double
end
assert(size(cycles,2)>=3 && all(isfinite(cycles(:,1:3)),'all'));
assert(all(cycles(:,1)>=0) && all(cycles(:,2)>=0));
assert(numel(rangeEdges)>1 && numel(meanEdges)>1 && all(diff(rangeEdges)>0) && all(diff(meanEdges)>0));
assert(rangeEdges(1)>=0 && all(isfinite([rangeEdges meanEdges])));
nr=numel(rangeEdges)-1;nm=numel(meanEdges)-1;
assert(numel(rangeRepresentatives)==nr && numel(meanRepresentatives)==nm);
assert(all(rangeRepresentatives>=rangeEdges(1:end-1) & rangeRepresentatives<=rangeEdges(2:end)));
assert(all(meanRepresentatives>=meanEdges(1:end-1) & meanRepresentatives<=meanEdges(2:end)));
j=discretize(cycles(:,2),rangeEdges);i=discretize(cycles(:,3),meanEdges);
assert(all(isfinite(i)) && all(isfinite(j)),'Explicit edges must contain every cycle.');
counts=sparse(i,j,cycles(:,1),nm,nr);
total=sum(cycles(:,1));assert(abs(sum(counts,'all')-total)<1e-12*max(1,total));
matrix=struct('Counts',counts,'RangeEdges',rangeEdges,'MeanEdges',meanEdges, ...
    'RangeRepresentatives',rangeRepresentatives,'MeanRepresentatives',meanRepresentatives, ...
    'TotalCycleCount',total,'NInputRecords',size(cycles,1),'RowQuantity',"Cycle mean", ...
    'ColumnQuantity',"Full peak-to-peak range (Sa in TWS Fig.8(g))", ...
    'EdgeConvention',"[left,right), final bin includes right endpoint", ...
    'ConfigurationStatus',"Caller-specified; not inferred as original archived settings");
end
