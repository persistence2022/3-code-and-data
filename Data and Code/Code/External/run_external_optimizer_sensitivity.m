function run_external_optimizer_sensitivity(dataRoot,primaryRunRoot,outputRoot)
if ~isfolder(primaryRunRoot),error('Primary run directory does not exist.');end
required={'PROTOCOL.json','Schedule.json','ONSHORE_archive.mat','OFFSHORE_archive.mat'};
for k=1:numel(required)
 source=fullfile(dataRoot,required{k});dest=fullfile(primaryRunRoot,required{k});
 if ~strcmp(char(java.io.File(source).getCanonicalPath()),char(java.io.File(dest).getCanonicalPath())),copyfile(source,dest);end
end
run_optimizer_sensitivity(primaryRunRoot,outputRoot);
end
