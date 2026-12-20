function m=h2_formal_fit(X,y,V,cfg)
m=h2_gp_core('fit',X,y,V,cfg);m.InitialExit=m.ExitFlag;m.InitialNLL=m.NLL;
m.InitialProjectedGradient=m.ProjectedGradientInf;m.OptimizerCalls=1;m.ContinuationAccepted=false;
it=m.Optimization.iterations;fe=m.Optimization.funcCount;
if (m.ExitFlag<=0||max(m.ProjectedGradientInf,m.KKTStationarityInf)>1e-3)&&it<cfg.MaxIterations-2&&fe<cfg.MaxFunctionEvaluations-10
    opt=optimoptions('fmincon','Algorithm','sqp','SpecifyObjectiveGradient',true,'Display','off',...
        'MaxIterations',cfg.MaxIterations-it,'MaxFunctionEvaluations',cfg.MaxFunctionEvaluations-fe,...
        'OptimalityTolerance',1e-6,'StepTolerance',1e-10,'ConstraintTolerance',1e-10);
    t=tic;[th,f,exitflag,o,lambda]=fmincon(@objective,m.Theta,[],[],[],[],m.LowerBounds,m.UpperBounds,[],opt);
    m.ElapsedSeconds=m.ElapsedSeconds+toc(t);m.OptimizerCalls=2;it=it+o.iterations;fe=fe+o.funcCount;
    if isfinite(f)&&f<=m.NLL+1e-10
        E=h2_gp_core('evaluate',th,X,y,V);m.Theta=th;m.Beta=E.Beta;m.Alpha=E.Alpha;m.L=E.L;
        m.InvCOne=E.InvCOne;m.OneInvCOne=E.OneInvCOne;m.NLL=f;m.ExitFlag=exitflag;m.Gradient=E.Gradient;
        m.ActiveLower=th-m.LowerBounds<1e-5;m.ActiveUpper=m.UpperBounds-th<1e-5;pg=E.Gradient;
        pg(m.ActiveLower)=min(pg(m.ActiveLower),0);pg(m.ActiveUpper)=max(pg(m.ActiveUpper),0);
        m.ProjectedGradientInf=norm(pg,Inf);m.KKTStationarityInf=norm(E.Gradient-lambda.lower+lambda.upper,Inf);
        m.Multipliers=lambda;m.ContinuationAccepted=true;m.Optimization=o;
    end
end
m.TotalIterations=it;m.TotalEvaluations=fe;m.NumericalWarning=m.ExitFlag<=0||max(m.ProjectedGradientInf,m.KKTStationarityInf)>1e-3;
    function [f,g]=objective(th)
        E=h2_gp_core('evaluate',th,X,y,V);f=E.NLL;g=E.Gradient;
    end
end
