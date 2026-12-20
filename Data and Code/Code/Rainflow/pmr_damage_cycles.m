function [totalDamage,details]=pmr_damage_cycles(count,loadRange,loadMean,transferFactor,cfg)
arguments
    count (:,1) double
    loadRange (:,1) double
    loadMean (:,1) double
    transferFactor (1,1) double
    cfg (1,1) struct
end
needed={'LoadUnitScale','GammaN','GammaM','Thickness','ReferenceThickness','ThicknessExponent', ...
    'MeanStressCorrection','UltimateStrength','FAT','ReferenceCycles','KneeCycles', ...
    'SlopeHigh','SlopeLow','CutoffStressRange'};
assert(all(isfield(cfg,needed)),'All physical and S-N settings must be explicitly supplied.');
assert(numel(count)==numel(loadRange) && numel(count)==numel(loadMean));
assert(all(isfinite([count loadRange loadMean]),'all') && all(count>=0) && all(loadRange>=0));
assert(isreal(transferFactor) && isfinite(transferFactor) && cfg.LoadUnitScale>0);
assert(all(isfinite([cfg.LoadUnitScale,cfg.GammaN,cfg.GammaM,cfg.Thickness,cfg.ReferenceThickness,cfg.ThicknessExponent,cfg.FAT,cfg.ReferenceCycles,cfg.KneeCycles,cfg.SlopeHigh,cfg.SlopeLow,cfg.CutoffStressRange])));
assert(cfg.GammaN>0 && cfg.GammaM>0 && cfg.Thickness>0 && cfg.ReferenceThickness>0 && cfg.ThicknessExponent>=0);
assert(cfg.FAT>0 && cfg.ReferenceCycles>0 && cfg.KneeCycles>=cfg.ReferenceCycles && cfg.SlopeHigh>0 && cfg.SlopeLow>0 && cfg.CutoffStressRange>=0);
stressRange=abs(transferFactor)*cfg.LoadUnitScale*loadRange;
stressMean=transferFactor*cfg.LoadUnitScale*loadMean;
factor=ones(size(count));positive=stressMean>0 & count>0 & stressRange>0;
method=string(cfg.MeanStressCorrection);
switch method
    case "None"
    case "Gerber"
        assert(isfinite(cfg.UltimateStrength) && cfg.UltimateStrength>0);
        denominator=1-(stressMean(positive)/cfg.UltimateStrength).^2;
        assert(all(denominator>0),'Gerber positive-mean stress reaches/exceeds tensile strength.');factor(positive)=1./denominator;
    case "Goodman"
        assert(isfinite(cfg.UltimateStrength) && cfg.UltimateStrength>0);
        denominator=1-stressMean(positive)/cfg.UltimateStrength;
        assert(all(denominator>0),'Goodman positive-mean stress reaches/exceeds tensile strength.');factor(positive)=1./denominator;
    case "Soderberg"
        assert(isfield(cfg,'YieldStrength') && isfinite(cfg.YieldStrength) && cfg.YieldStrength>0);
        denominator=1-stressMean(positive)/cfg.YieldStrength;
        assert(all(denominator>0),'Soderberg positive-mean stress reaches/exceeds yield strength.');factor(positive)=1./denominator;
    otherwise,error('Unknown explicitly selected mean-stress correction.');
end
thicknessFactor=max(1,(cfg.Thickness/cfg.ReferenceThickness)^cfg.ThicknessExponent);
correctedRange=stressRange.*factor;
equivalentRange=correctedRange*cfg.GammaN*cfg.GammaM*thicknessFactor;
assert(all(isfinite([stressRange;stressMean;correctedRange;equivalentRange])),'Nonfinite stress.');
kneeRange=cfg.FAT*(cfg.ReferenceCycles/cfg.KneeCycles)^(1/cfg.SlopeHigh);
life=inf(size(count));active=equivalentRange>0 & equivalentRange>=cfg.CutoffStressRange;
high=active & equivalentRange>=kneeRange;low=active & ~high;
life(high)=cfg.ReferenceCycles*(cfg.FAT./equivalentRange(high)).^cfg.SlopeHigh;
life(low)=cfg.KneeCycles*(kneeRange./equivalentRange(low)).^cfg.SlopeLow;
damage=zeros(size(count));
used=active & count>0;
damage(used)=count(used)./life(used);
totalDamage=sum(damage);
assert(isfinite(totalDamage),'Nonfinite damage.');
details=table(count,loadRange,loadMean,stressRange,stressMean,factor,correctedRange, ...
    repmat(thicknessFactor,numel(count),1),equivalentRange,life,damage, ...
    'VariableNames',{'Count','LoadFullRange','LoadMean','StressFullRange','StressMean', ...
    'MeanCorrectionFactor','CorrectedFullRange','ThicknessFactor','DesignEquivalentFullRange','AllowableCycles','Damage'});
end
