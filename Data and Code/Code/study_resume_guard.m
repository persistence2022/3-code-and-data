function study_resume_guard(outputRoot,inputPaths)
outputRoot=string(outputRoot);source=string(fileparts(mfilename('fullpath')));
inputs=study_file_manifest([string(inputPaths(:));fullfile(source,'study_resume_guard.m');fullfile(source,'study_file_manifest.m')]);
gate=fullfile(outputRoot,'ResumeInputIdentity.json');
if isfile(gate)
 old=jsondecode(fileread(gate));
 assert(isequaln(old.Inputs,inputs),'Study:InputsChanged','Resume inputs or code changed. Choose a new output directory.');
else
 if isfolder(outputRoot)
  d=dir(fullfile(outputRoot,'**','*'));d=d(~[d.isdir]);
  assert(isempty(d),'Study:UnverifiedResume','Existing outputs have no verified input manifest. Choose a new output directory.');
 else,mkdir(outputRoot);end
 fid=fopen(gate,'w');assert(fid>=0);cleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s',jsonencode(struct('Inputs',inputs)));
end
end
