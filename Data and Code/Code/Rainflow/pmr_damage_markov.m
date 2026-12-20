function [totalDamage,details]=pmr_damage_markov(matrix,transferFactor,cfg)
[i,j,n]=find(matrix.Counts);
r=reshape(matrix.RangeRepresentatives(j),[],1);m=reshape(matrix.MeanRepresentatives(i),[],1);
[totalDamage,details]=pmr_damage_cycles(n,r,m,transferFactor,cfg);
details.MeanBin=i;details.RangeBin=j;
end
