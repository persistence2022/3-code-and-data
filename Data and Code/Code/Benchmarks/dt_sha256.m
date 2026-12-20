function h=dt_sha256(path)
fid=fopen(path,'rb'); assert(fid>=0,'Cannot read %s',path); c=onCleanup(@()fclose(fid));
md=java.security.MessageDigest.getInstance('SHA-256');
while true
    b=fread(fid,1048576,'*uint8'); if isempty(b),break;end
    md.update(typecast(b(:),'int8'));
end
v=typecast(md.digest(),'uint8'); h=string(lower(reshape(dec2hex(v,2)',1,[])));
end
