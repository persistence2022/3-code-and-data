function check_external_numerics
root=fileparts(mfilename('fullpath'));addpath(root);maxNumCompThreads(1);rng(9001);X=randn(14,3);y=randn(14,1);V=diag(.01+.04*rand(14,1));theta=[.1;-.2;.3;-.1;-2];a=ext_gp_core('evaluate',theta,X,y,V);g=zeros(5,1);step=1e-5;
for i=1:5,t=theta;t(i)=t(i)+step;b=ext_gp_core('evaluate',t,X,y,V);t(i)=t(i)-2*step;c=ext_gp_core('evaluate',t,X,y,V);g(i)=(b.NLL-c.NLL)/(2*step);end
err=max(abs(g-a.Gradient));assert(err<1e-5);cfg=struct('MaxIterations',500,'MaxFunctionEvaluations',5000);f=ext_gp_core('fit',X,y,V,cfg);p=ext_gp_core('predict',f,X);assert(all(isfinite(p.Mean))&&all(p.LatentVariance>=0));
S=struct('Passed',true,'MaximumGradientDifference',err,'Gradient',a.Gradient,'FiniteDifferenceGradient',g,'FitExitFlag',f.ExitFlag,'KKTStationarityInf',f.KKTStationarityInf);
fid=fopen(fullfile(root,'Numerical_Module_Check.json'),'w');fprintf(fid,'%s',jsonencode(S));fclose(fid);disp(S);
end
