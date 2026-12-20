function report=h2_verify_modules(outputRoot)
rng(2026101301,'twister');X=randn(7,3);y=randn(7,1);A=randn(7,2);V=.015*(A*A')+.03*eye(7);
theta=[.1;-.2;.3;log(1.2);log(.11)];E=h2_gp_core('evaluate',theta,X,y,V);
h=1e-5;fd=zeros(size(theta));
for k=1:numel(theta),a=theta;a(k)=a(k)+h;b=theta;b(k)=b(k)-h;
    ea=h2_gp_core('evaluate',a,X,y,V);eb=h2_gp_core('evaluate',b,X,y,V);fd(k)=(ea.NLL-eb.NLL)/(2*h);
end
gradientError=max(abs(fd-E.Gradient));assert(gradientError<1e-5);
xs=randn(9,3);M=struct('X',X,'Theta',theta,'Beta',E.Beta,'Alpha',E.Alpha,'L',E.L,...
    'InvCOne',E.InvCOne,'OneInvCOne',E.OneInvCOne);
P=h2_gp_core('predict',M,xs);K=h2_gp_core('kernel',theta,X,xs);
one=ones(7,1);beta=(one'*(E.C\y))/(one'*(E.C\one));denseMean=beta+K'*(E.C\(y-beta));
denseVar=exp(2*theta(end-1))-diag(K'*(E.C\K))+(1-K'*(E.C\one)).^2/(one'*(E.C\one));
meanError=max(abs(P.Mean-denseMean));varianceError=max(abs(P.LatentVariance-denseVar));
assert(meanError<1e-10&&varianceError<1e-10&&all(P.LatentVariance>=0));
equalV=.07;Et=h2_gp_core('evaluate',theta,X,y,equalV*eye(7));
th=theta;th(end)=.5*log(exp(2*theta(end))+equalV);Eh=h2_gp_core('evaluate',th,X,y,zeros(7));
equalNoiseError=max([abs(Et.NLL-Eh.NLL);abs(Et.Alpha-Eh.Alpha)]);assert(equalNoiseError<1e-9);
Y=[1 3 4 7 8 9;2 4 3 8 5 11;-3 0 1 4 -2 5];population=cov(Y',0);finiteError=0;unbiasedError=0;
for r=[2 3 4 6]
    sub=nchoosek(1:6,r);means=zeros(size(sub,1),3);covMean=zeros(3);
    for k=1:size(sub,1),means(k,:)=mean(Y(:,sub(k,:)),2)';covMean=covMean+cov(Y(:,sub(k,:))',0)/size(sub,1);end
    actual=(means-mean(Y,2)')'*(means-mean(Y,2)')/size(sub,1);
    finiteError=max(finiteError,max(abs(actual-(1/r-1/6)*population),[],'all'));
    unbiasedError=max(unbiasedError,max(abs(covMean-population),[],'all'));
end
assert(finiteError<1e-10&&unbiasedError<1e-10);
report=struct('Passed',true,'GradientMaximumAbsoluteError',gradientError,...
    'IndependentDenseMeanError',meanError,'IndependentDenseVarianceError',varianceError,...
    'EqualNoiseReductionError',equalNoiseError,'FiniteSixCovarianceEnumerationError',finiteError,...
    'SampleCovarianceUnbiasedEnumerationError',unbiasedError,'MinimumLatentVariance',min(P.LatentVariance),...
    'Scope','Constructed covariance-kernel, derivative, and prediction cases.');
writeJSON(fullfile(outputRoot,'Module_Verification.json'),report);
end
function writeJSON(path,obj)
fid=fopen(path,'w','n','UTF-8');assert(fid>=0);c=onCleanup(@()fclose(fid));fprintf(fid,'%s',jsonencode(obj,'PrettyPrint',true));
end
