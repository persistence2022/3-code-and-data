function values = pmr_goodman_examples()
material = struct('UltimateStrength',100,'Thickness',1,'ReferenceThickness',1, ...
    'ThicknessExponent',0.25,'SlopeHigh',3,'SlopeLow',5,'CutoffStressRange',0);
n = [0.5; 1; 1; 0.5; 0.5; 1; 0];
r = [20; 20; 20; 40; 40; 0; 1];
u = [-30; 0; 30; 60; -60; 10; 0];
expected = [20; 20; 20/0.7; 40/0.4; 40; 0; 1];
families = ["TC","DB","CB"];
results = cell(numel(families),1);
for j = 1:numel(families)
    [d,a,cfg] = pmr_study_damage(n,r,u,1,families(j),material);
    adjusted = a.StressFullRange .* a.MeanCorrectionFactor;
    assert(all(abs(adjusted-expected) < 1e-12));
    assert(isequal(a.StressMean,u) && a.Damage(6)==0 && a.Damage(7)==0);
    assert(abs(adjusted(4)/(2*adjusted(3))-1.75)<1e-12);
    [ds,b] = pmr_study_damage(n,r,-u,-1,families(j),material);
    assert(isequal(a.StressFullRange,b.StressFullRange) && isequal(a.StressMean,b.StressMean) && d==ds);
    [dr,c] = pmr_study_damage(n,r,u,-1,families(j),material);
    assert(d > dr);
    assert(all(c.StressMean == -u) && c.MeanCorrectionFactor(1)>1 && c.MeanCorrectionFactor(3)==1);
    [dz,z] = pmr_study_damage(n,r,u,0,families(j),material);
    assert(dz==0 && all(z.Damage==0) && all(isinf(z.AllowableCycles)));
    [du,converted] = pmr_study_damage(n,r*1000,u*1000,0.001,families(j),material);
    assert(abs(d-du)<=1e-12*d && max(abs(converted.StressFullRange-a.StressFullRange))<1e-12);
    ref = [71,45,45];
    assert(cfg.FAT == ref(j) && cfg.ReferenceCycles == 2e6 && cfg.KneeCycles == 1e7);
    knee = ref(j)/5^(1/3);
    range = [ref(j);knee;knee/2];
    x = range/(1.15*1.1);
    [dc,dd] = pmr_study_damage([1;1;0.5],x,[0;0;0],1,families(j),material);
    assert(max(abs(dd.AllowableCycles./[2e6;1e7;32e7]-1))<1e-12);
    assert(abs(dc/(1/2e6+1/1e7+0.5/32e7)-1)<1e-12);
    crossing = [0.8;1.6]*knee/(1.15*1.1);
    [~,cross] = pmr_study_damage([1;1],crossing,[0;0],1,families(j),material);
    relativeToCubic = cross.Damage(2)/(2^3*cross.Damage(1));
    assert(abs(relativeToCubic-1.5625)<1e-12);
    assert(max(abs(cross.Damage./([0.8^5;1.6^3]*1e-7)-1))<1e-12);
    thicker=material;
    thicker.Thickness=16;
    [~,th] = pmr_study_damage(1,1,0,1,families(j),thicker);
    assert(th.ThicknessFactor==2);
    matrix = pmr_markov_matrix([n r u],[0 0.5 5 30 45],[-80 -45 -15 5 15 45 80], ...
        [0 1 20 40],[-60 -30 0 10 30 60]);
    [dm,~] = pmr_damage_markov(matrix,1,cfg);
    assert(abs(dm/d-1)<1e-12);
    results{j} = table(families(j),cfg.FAT,adjusted(1),adjusted(2),adjusted(3),adjusted(4), ...
        d,dr,dc,relativeToCubic,'VariableNames',{'Family','FAT','CompressiveRange','ZeroMeanRange', ...
        'TensileRange','SecondTensileRange','Damage','ReversedDamage','KneeExample','CrossingRatio'});
end
rejected=false;
try
    pmr_study_damage(1,1,100,1,"TC",material);
catch err
    rejected=contains(err.message,'Goodman');
end
assert(rejected);
values=vertcat(results{:});
end
