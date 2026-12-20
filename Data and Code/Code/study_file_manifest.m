function records=study_file_manifest(paths)
paths=string(paths(:));files=strings(0,1);
for ii=1:numel(paths)
 p=paths(ii);
 if isfolder(p)
  d=dir(fullfile(p,'**','*'));d=d(~[d.isdir]);
  for jj=1:numel(d),files(end+1,1)=string(fullfile(d(jj).folder,d(jj).name));end
 else
  assert(isfile(p),'Study:MissingInput','Required file missing: %s',p);files(end+1,1)=p;
 end
end
for ii=1:numel(files),files(ii)=string(java.io.File(files(ii)).getCanonicalPath());end
files=sort(unique(files));records=repmat(struct('Path','','Bytes',0,'SHA256',''),numel(files),1);
for ii=1:numel(files)
 p=files(ii);fid=fopen(p,'rb');assert(fid>=0,'Study:ReadInput','Cannot read %s',p);
 cleanup=onCleanup(@()fclose(fid));md=java.security.MessageDigest.getInstance('SHA-256');
 while ~feof(fid),md.update(fread(fid,1048576,'*uint8'));end
 clear cleanup;d=dir(p);records(ii)=struct('Path',char(p),'Bytes',d.bytes,'SHA256',char(lower(join(compose('%02x',typecast(md.digest(),'uint8')),''))));
end
end
