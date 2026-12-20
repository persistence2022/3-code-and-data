function prepare_allocation(packageRoot,outputRoot)
source=string(fileparts(mfilename('fullpath')));deps=fullfile(source,'dependencies');addpath(deps,'-begin');
assert(~isfolder(outputRoot),'Use a new output directory.');mkdir(outputRoot);
for d=["protocol","shared","results","results/units","results/staging","logs","diagnostics"],mkdir(fullfile(outputRoot,d));end
copyfile(fullfile(source,'shared','*'),fullfile(outputRoot,'shared'));
copyfile(fullfile(source,'protocol','Task_Table.csv'),fullfile(outputRoot,'protocol','Task_Table.csv'));
files=[fullfile(packageRoot,'Derived','AllocationDesign.mat');fullfile(packageRoot,'Derived','StudyData.mat')];
for d=[source,deps,fullfile(outputRoot,'shared'),fullfile(outputRoot,'protocol')]
 f=dir(fullfile(d,'*'));for k=1:numel(f),if ~f(k).isdir,files(end+1)=fullfile(f(k).folder,f(k).name);end,end
end
T=table(files,strings(numel(files),1),'VariableNames',{'File','SHA256'});
for k=1:height(T),T.SHA256(k)=dt_sha256(T.File(k));end
writetable(T,fullfile(outputRoot,'protocol','Frozen_Identities.csv'));
F=jsondecode(fileread(fullfile(source,'protocol','Settings.json')));F.ExecutionIdentity=dt_sha256(fullfile(outputRoot,'protocol','Frozen_Identities.csv'));
f=fopen(fullfile(outputRoot,'protocol','Frozen.json'),'w');assert(f>=0);c=onCleanup(@()fclose(f));fprintf(f,'%s',jsonencode(F));
end
