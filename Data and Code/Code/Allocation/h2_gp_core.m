function out = h2_gp_core(action,varargin)
switch string(action)
    case "evaluate"
        out=evaluate(varargin{:});
    case "fit"
        X=varargin{1};y=varargin{2};V=varargin{3};cfg=varargin{4};
        n=size(X,1);p=size(X,2);assert(numel(y)==n&&isequal(size(V),[n n]));
        assert(norm(V-V','fro')<1e-10&&min(eig((V+V')/2))>-1e-9);
        theta0=[zeros(p,1);0;log(.08)];
        lower=[repmat(log(1e-3),p,1);log(1e-4);log(1e-8)];
        upper=[repmat(log(1e4),p,1);log(1e3);log(10)];
        opt=optimoptions('fmincon','Algorithm','sqp','SpecifyObjectiveGradient',true,...
            'MaxIterations',cfg.MaxIterations,'MaxFunctionEvaluations',cfg.MaxFunctionEvaluations,...
            'OptimalityTolerance',1e-6,'StepTolerance',1e-10,'ConstraintTolerance',1e-10,'Display','off');
        timer=tic;[theta,fval,exitflag,optimization,multipliers]=fmincon(@objective,theta0,[],[],[],[],lower,upper,[],opt);
        E=evaluate(theta,X,y,V);
        atLower=theta-lower<1e-5;atUpper=upper-theta<1e-5;projected=E.Gradient;
        projected(atLower)=min(projected(atLower),0);projected(atUpper)=max(projected(atUpper),0);
        stationarity=E.Gradient-multipliers.lower+multipliers.upper;
        out=struct('X',X,'Y',y,'AddedCovariance',V,'Theta',theta,'Beta',E.Beta,...
            'Alpha',E.Alpha,'L',E.L,'InvCOne',E.InvCOne,'OneInvCOne',E.OneInvCOne,...
            'NLL',fval,'ExitFlag',exitflag,'Optimization',optimization,'ElapsedSeconds',toc(timer),...
            'Start',theta0,'NoiseFloorSD',1e-5,'JitterVariance',1e-10*(1+exp(2*theta(end-1))),'LowerBounds',lower,'UpperBounds',upper,...
            'Gradient',E.Gradient,'ProjectedGradientInf',norm(projected,Inf),'KKTStationarityInf',norm(stationarity,Inf),...
            'ActiveLower',atLower,'ActiveUpper',atUpper,'Multipliers',multipliers);
    case "predict"
        model=varargin{1};Xstar=varargin{2};
        Kstar=kernel(model.Theta,model.X,Xstar);
        mu=model.Beta+Kstar'*model.Alpha;
        W=model.L\Kstar;
        rawvar=exp(2*model.Theta(end-1))-sum(W.^2,1)'+...
            (1-Kstar'*model.InvCOne).^2/model.OneInvCOne;
        assert(all(rawvar>=-1e-7),'H2:Variance','Latent predictive variance is materially negative.');
        out=struct('Mean',mu,'LatentVariance',max(rawvar,0),'MinimumRawVariance',min(rawvar));
    case "kernel"
        out=kernel(varargin{:});
    otherwise
        error('H2:Action','Unknown action.');
end
    function [value,gradient]=objective(th)
        E0=evaluate(th,X,y,V);value=E0.NLL;gradient=E0.Gradient;
    end
end
function E=evaluate(theta,X,y,V)
n=size(X,1);p=size(X,2);theta=theta(:);y=y(:);
K=kernel(theta,X,X);tau2=1e-10+exp(2*theta(p+2));
C=K+(V+V')/2+(tau2+1e-10*(1+exp(2*theta(p+1))))*eye(n);[L,flag]=chol(C,'lower');
assert(flag==0,'H2:Cholesky','Covariance is not positive definite.');
u=L'\(L\ones(n,1));den=sum(u);beta=(u'*y)/den;
r=y-beta;alpha=L'\(L\r);Cinv=L'\(L\eye(n));W=Cinv-alpha*alpha';
gradient=zeros(p+2,1);
for d=1:p
    delta=(X(:,d)-X(:,d)').^2/exp(2*theta(d));
    gradient(d)=.5*sum(W.*K.*delta,'all');
end
gradient(p+1)=sum(W.*K,'all')+1e-10*exp(2*theta(p+1))*trace(W);gradient(p+2)=exp(2*theta(p+2))*trace(W);
E=struct('NLL',.5*(r'*alpha)+sum(log(diag(L)))+.5*n*log(2*pi),...
    'Gradient',gradient,'Beta',beta,'Alpha',alpha,'L',L,'C',C,'K',K,...
    'InvCOne',u,'OneInvCOne',den);
end
function K=kernel(theta,A,B)
p=size(A,2);D=zeros(size(A,1),size(B,1));
for d=1:p,D=D+(A(:,d)-B(:,d)').^2/exp(2*theta(d));end
K=exp(2*theta(p+1))*exp(-.5*D);
end
