function [damage,detail,cfg] = pmr_study_damage(count,rangeNm,meanNm,k,family,material)
arguments
    count (:,1) double
    rangeNm (:,1) double
    meanNm (:,1) double
    k (1,1) double {mustBeFinite}
    family (1,1) string {mustBeMember(family,["TC","DB","CB"])}
    material (1,1) struct
end
fields = ["UltimateStrength","Thickness","ReferenceThickness","ThicknessExponent", ...
          "SlopeHigh","SlopeLow","CutoffStressRange"];
cfg = struct;
for name = fields
    assert(isfield(material,name),'Specify %s.',name);
    value = material.(name);
    validateattributes(value,{'double'},{'real','scalar','finite'},mfilename,char(name));
    cfg.(name) = value;
end
cfg.LoadUnitScale = 1;
cfg.MeanStressCorrection = "Goodman";
cfg.GammaM = 1.15;
cfg.GammaN = 1.1;
cfg.ReferenceCycles = 2e6;
cfg.KneeCycles = 1e7;
if family == "TC"
    cfg.FAT = 71;
else
    cfg.FAT = 45;
end
[damage,detail] = pmr_damage_cycles(count,rangeNm,meanNm,k,cfg);
end
