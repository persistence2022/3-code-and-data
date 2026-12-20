function cfg = dt_config(mode)
if nargin<1, mode="full"; end
cfg=struct; cfg.Mode=string(mode); cfg.RandomSeed=20260908;
assert(ismember(cfg.Mode,["full","smoke"]),'Mode must be full or smoke');
cfg.PackageDir=fileparts(mfilename('fullpath'));
cfg.WorkspaceRoot=fileparts(fileparts(cfg.PackageDir));
cfg.SourceDataDir=fullfile(cfg.WorkspaceRoot,'Raw');
cfg.Workbook=fullfile(cfg.WorkspaceRoot,'Derived','Damage_Labels.xlsx');
cfg.LegacyRunDir=fullfile(cfg.WorkspaceRoot,'Derived');
cfg.OutputDir=fullfile(tempdir,'wind_support_study',char(mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))));
cfg.BootstrapReplicates=1000; cfg.OuterConditionFolds=5; cfg.InnerConditionFolds=3;
cfg.SeedIDs=1:6; cfg.BudgetRepeats=10; cfg.RunRawAudit=true;
cfg.RequireRelease="2024b"; cfg.UseParallel=false;
cfg.FigureWidthCM=18.3; cfg.FigureFont="Times New Roman"; cfg.FigureFontSize=7; cfg.FigureDPI=600;
if cfg.Mode=="smoke"
    cfg.BootstrapReplicates=100; cfg.OuterConditionFolds=2; cfg.InnerConditionFolds=2;
    cfg.SeedIDs=6; cfg.BudgetRepeats=1; cfg.RunRawAudit=false;
end
end
