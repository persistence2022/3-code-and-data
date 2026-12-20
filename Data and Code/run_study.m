function run_study(mode,pythonExecutable,outputRoot)
arguments
 mode (1,1) string {mustBeMember(mode,["check","cycle","range","smoke","full","rainflow","baselines","supplement","allocation_reference","summaries","sensitivity","sensitivity_pilot","validation_tables"])}="check"
 pythonExecutable (1,1) string="python"
 outputRoot (1,1) string=""
end
packageRoot=string(fileparts(mfilename('fullpath')));
if outputRoot=="",outputRoot=fullfile(tempdir,'wind_support_study',string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));end
outputRoot=string(java.io.File(outputRoot).getCanonicalPath());packageRoot=string(java.io.File(packageRoot).getCanonicalPath());
assert(~startsWith(lower(outputRoot)+filesep,lower(packageRoot)+filesep),'Outputs must be outside the supplied package.');
assert(~isfolder(outputRoot)&&~isfile(outputRoot),'Choose a new output directory.');mkdir(outputRoot);
oldpath=path;c=onCleanup(@()path(oldpath));addpath(genpath(fullfile(packageRoot,'Code')));started=tic;
assert(strcmp(version('-release'),'2024b'),'MATLAB R2024b is required.');
writetable(pmr_goodman_examples(),fullfile(outputRoot,'GoodmanExamples.csv'));
pycall(pythonExecutable,fullfile(packageRoot,'Code','response_sources.py'),["--package",packageRoot]);
pycall(pythonExecutable,fullfile(packageRoot,'Code','check_data.py'),["--package",packageRoot,"--output",fullfile(outputRoot,'DataChecks.json')]);
pycall(pythonExecutable,fullfile(packageRoot,'Code','External','prepare_external.py'),["--raw-root",fullfile(packageRoot,'Raw','External'),"--output-root",fullfile(outputRoot,'ExternalInputs')]);
if ismember(mode,["sensitivity","sensitivity_pilot","validation_tables","full"])
 vdir=fullfile(packageRoot,'Code','Validation');
 vd=fullfile(outputRoot,'Validation');mkdir(vd);
 spectrum_example(packageRoot,vd);
 for script=["group_design","leave_group_design","support","paired_draws","channel_errors","moment_rates","reconstruct_moments","family_contrasts","leading_channels"]
  pycall(pythonExecutable,fullfile(vdir,script+".py"),vd);
 end
 if mode=="sensitivity_pilot"
  run_group_predictions(packageRoot,vd,"pilot");
  return;
 elseif mode=="validation_tables"
  source=fullfile(packageRoot,"Results","Validation");
  for dname=["archive","group","loo"]
   for tail=["_schedule.csv","_folds.csv"]
    assert(isequal(readtable(fullfile(vd,dname+tail)),readtable(fullfile(source,dname+tail))));
   end
   copyfile(fullfile(source,dname+"_scores.csv"),vd);
  end
 else
  run_group_predictions(packageRoot,vd,"study");
 end
 pycall(pythonExecutable,fullfile(vdir,'score_groups.py'),vd);
 if mode~="full",return;end
end
if mode=="range"
 d=fullfile(outputRoot,"RangeSensitivity");
 run_range_sensitivity(packageRoot,d);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','range_effects.py'),[d,fullfile(packageRoot,"Results","CycleContributions")]);
 return;
end
if ismember(mode,["cycle","full","supplement"])
 d=fullfile(outputRoot,'CycleContributions');
 run_cycle_contributions(packageRoot,d,"formal");
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','summarize_cycles.py'),d);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','speed_support.py'),d);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','offset_identity.py'),d);
 run_share_models(packageRoot,d,"study");
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','share_results.py'),d);
 run_joint_moments(packageRoot,d);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','joint_moments.py'),d);
 e=fullfile(outputRoot,"RangeSensitivity");
 run_range_sensitivity(packageRoot,e);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','range_effects.py'),[e,d]);
 if mode=="cycle"
  pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','reconstruct_cycle_predictions.py'),d);
  return;
 end
end
if ismember(mode,["allocation_reference","summaries"])
 args = ["--output",fullfile(outputRoot,"DesignStatistics")];
 if mode=="allocation_reference"
  pathRef=fullfile(outputRoot,"AllocationReference");
  run_allocation_reference("formal",packageRoot,pathRef);
  args=[args,"--predictions",pathRef];
 end
 pycall(pythonExecutable,fullfile(packageRoot,"Code","AllocationReference","summarize_design.py"),args);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','AllocationReference','source_groups.py'),["--package",packageRoot,"--output",fullfile(outputRoot,"SourceGroups")]);
 pycall(pythonExecutable,fullfile(packageRoot,"Code","Shape","assessment_tables.py"),["--shape",fullfile(packageRoot,"Results","Shape"),"--design",fullfile(outputRoot,"DesignStatistics"),"--output",fullfile(outputRoot,"AssessmentTables")]);
 return;
end
if mode=="supplement"
 run_finite_identity(packageRoot,fullfile(outputRoot,'FiniteArchive'));
 d=fullfile(outputRoot,'SpectrumDetails');run_spectrum_details(packageRoot,d);
 pycall(pythonExecutable,fullfile(packageRoot,"Code","SpectrumDetails","summarize_distributions.py"),["--package",packageRoot,"--output",d]);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','SpectrumDetails','analyze_spectrum_details.py'),["--package",packageRoot,"--output",d]);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','AllocationReference','analyze_anchor_information.py'),["--project-root",packageRoot,"--root",fullfile(outputRoot,'AnchorInformation')]);
 return;
end
if mode=="baselines"
 b=fullfile(outputRoot,"Baselines");
 run_baselines("formal",packageRoot,b);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','Benchmarks','compare_environment.py'),[b,"--fitted",b]);
 return;
end
if mode=="rainflow",run_rainflow(packageRoot,fullfile(outputRoot,'Rainflow'));return;end
if mode~="check"
 assert(license('test','Statistics_Toolbox')&&license('test','Optimization_Toolbox')&&license('test','Signal_Toolbox'),'Required MATLAB toolboxes are unavailable.');
 if mode=="smoke",stage="pilot";else,stage="formal";end
 if mode=="smoke",run_baselines("pilot",packageRoot,fullfile(outputRoot,"Baselines"));end
 run_spectrum(stage,packageRoot,fullfile(outputRoot,'Spectrum'));
 pycall(pythonExecutable,fullfile(packageRoot,'Code','check_spectrum.py'),["--package",packageRoot,"--output",fullfile(outputRoot,'Spectrum'),"--stage",stage]);
 pycall(pythonExecutable,fullfile(packageRoot,'Code','Spectrum','analyze_spectrum.py'),["--stage",stage,"--root",fullfile(outputRoot,'Spectrum'),"--project-root",packageRoot]);
 run_mechanical(packageRoot,fullfile(outputRoot,'Mechanical'));
 pycall(pythonExecutable,fullfile(packageRoot,'Code','Mechanical','analyze_mechanical.py'),["--input-root",packageRoot,"--output-root",fullfile(outputRoot,'Mechanical')]);
 run_shape(stage,packageRoot,fullfile(outputRoot,'Shape'));
 pycall(pythonExecutable,fullfile(packageRoot,'Code','Shape','check_shape.py'),[stage,"--root",fullfile(outputRoot,'Shape'),"--project-root",packageRoot]);
 if mode=="full"
  pycall(pythonExecutable,fullfile(packageRoot,'Code','Benchmarks','compare_environment.py'),fullfile(outputRoot,"Shape","Formal"));
  pycall(pythonExecutable,fullfile(packageRoot,"Code","Shape","assessment_tables.py"),["--shape",fullfile(outputRoot,"Shape","Formal"),"--output",fullfile(outputRoot,"AssessmentTables")]);
 end
 allocation=fullfile(outputRoot,'Allocation');prepare_allocation(packageRoot,allocation);
 if mode=="smoke",run_allocation(1,packageRoot,allocation,1);else,for worker=1:4,run_allocation(worker,packageRoot,allocation);end,end
 pycall(pythonExecutable,fullfile(packageRoot,'Code','Allocation','reconstruct_predictions.py'),["--output-root",allocation]);
 if mode=="full",pycall(pythonExecutable,fullfile(packageRoot,'Code','Allocation','summarize_predictions.py'),["--output-root",allocation]);end
 external=fullfile(packageRoot,'Code','External');extout=fullfile(outputRoot,'External');
 if mode=="smoke",run_external('pilot',external,extout);flag="--pilot";else,run_external('all',external,extout);flag=strings(1,0);end
 pycall(pythonExecutable,fullfile(external,'verify_external.py'),["--input-root",external,"--output-root",extout,flag]);
 if mode=="full"
  copyfile(fullfile(external,'PROTOCOL.json'),fullfile(extout,'PROTOCOL.json'));
  pycall(pythonExecutable,fullfile(external,'report_external.py'),["--input-root",extout,"--output-root",extout]);
  sens=fullfile(outputRoot,'OptimizerSensitivity');run_external_optimizer_sensitivity(external,extout,sens);
  pycall(pythonExecutable,fullfile(external,'verify_external.py'),["--input-root",external,"--output-root",sens]);
  copyfile(fullfile(external,'PROTOCOL.json'),fullfile(sens,'PROTOCOL.json'));
  pycall(pythonExecutable,fullfile(external,'report_external.py'),["--input-root",sens,"--output-root",sens,"--sensitivity"]);
 end
 run_rainflow(packageRoot,fullfile(outputRoot,'Rainflow'),10);
end
r=struct('Passed',true,'Mode',mode,'MATLABRelease',version('-release'),'ElapsedSeconds',toc(started),'OutputRoot',outputRoot);
f=fopen(fullfile(outputRoot,'Run.json'),'w');fprintf(f,'%s',jsonencode(r));fclose(f);disp(r);
end
function pycall(py,script,args)
assert(all(~contains([py,script,args],'"')),'Quoted paths are unsupported.');cmd='"'+py+'" -B -X utf8 "'+script+'"';for k=1:numel(args),cmd=cmd+' "'+args(k)+'"';end
[status,message]=system(cmd);fprintf('%s',message);assert(status==0,'Python analysis failed: %s',script);
end
