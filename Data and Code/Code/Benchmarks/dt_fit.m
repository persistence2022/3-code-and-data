function model=dt_fit(T,method,params,cfg)
if nargin<3||isempty(params),params=struct;end
if nargin<4,cfg=struct('RandomSeed',20260908);end
method=string(method); assert(~isempty(T)&&all(isfinite(T.LogDamage)));
S=dt_state_matrix(T); model=struct('Method',method,'Parameters',params,'State',S);
model.TrainingCases=unique(T.CaseID); model.TrainingConditions=S.Conditions;
model.Locations=S.Locations; model.TrainingRows=height(T); model.TargetScale="log10_damage";
model.LocationRegistry=S.LocationRegistry;
model.ImplementationID=dt_sha256([mfilename('fullpath') '.m'])+"_"+dt_sha256(which('dt_predict'))+"_"+dt_sha256(which('dt_state_matrix'))+"_"+dt_sha256(which('dt_validate_physical_table'));
rows=string(T.CaseID)+";"+string(T.ConditionID)+";"+string(T.LocationID)+";"+string(T.DLC)+";"+string(T.Member);
for name=["Seed","WindSpeed","InflowAngle","Height","Azimuth","LogDamage"]
    rows=rows+";"+compose('%.17g',T.(name));
end
meta=char(method+"|"+model.ImplementationID+"|seed"+string(cfg.RandomSeed)+"|"+string(version('-release'))+"|"+string(jsonencode(params))+"|"+join(sort(rows),newline));
md=java.security.MessageDigest.getInstance('SHA-256');md.update(unicode2native(meta,'UTF-8'));
digest=typecast(md.digest(),'uint8');model.ModelID=method+"_"+string(lower(reshape(dec2hex(digest(1:10),2)',1,[])));
rng(cfg.RandomSeed,'twister');
switch method
    case {"LookupMean","LookupMedian"}
        if method=="LookupMedian"
            [~,ic]=ismember(T.ConditionID,S.Conditions);[~,il]=ismember(T.LocationID,S.Locations);
            model.State.Y=accumarray([ic il],T.LogDamage,size(S.Y),@median);
        end
    case "StateInterpolation"
        model.NumNeighbors=pval(params,'NumNeighbors',3);model.Power=pval(params,'Power',2);
        model.EnvScale=[range(T.WindSpeed),range(T.InflowAngle)];
        if string(pval(params,'DistanceScaling','range'))=="std"
            model.EnvScale=std([S.Environment.WindSpeed S.Environment.InflowAngle],0,1);
        end
        model.EnvScale(model.EnvScale<eps)=1;
    case "LSBoost"
        key=T.ConditionID+"|"+T.LocationID;[~,ia,g]=unique(key,'sorted');
        A=T(ia,:);y=splitapply(@mean,T.LogDamage,g);weights=splitapply(@numel,T.LogDamage,g);
        X=treeTable(A); model.DLCLevels=categories(X.DLC);model.MemberLevels=categories(X.Member);
        learner=templateTree('MaxNumSplits',pval(params,'MaxNumSplits',127), ...
            'MinLeafSize',pval(params,'MinLeafSize',5),'Reproducible',true);
        model.Core=fitrensemble(X,y,'Method','LSBoost','Learners',learner, ...
            'NumLearningCycles',pval(params,'NumLearningCycles',200), ...
            'LearnRate',pval(params,'LearnRate',0.08),'Weights',weights, ...
            'Options',statset('UseParallel',false));
        model.Aggregation="Training conditional means weighted by number of observed cases; MinLeafSize counts unique predictor rows";
    case "LowRankGP"
        assert(S.BalancedConditionCounts,'DTotal:UnbalancedLowRankGPTraining', ...
            'LowRankGP requires equal training case counts per condition; unbalanced weighting is not specified.');
        model.Center=mean(S.Y,1); Z=S.Y-model.Center;
        [~,~,V]=svd(Z,'econ');r=min([pval(params,'Rank',4),size(V,2),size(Z,1)-1]);
        assert(r>=1);model.Basis=V(:,1:r);scores=Z*model.Basis;
        [X,levels]=envMatrix(S.Environment,[]);model.DLCLevels=levels;
        model.ScoreScale=std(scores,0,1);model.ScoreScale(model.ScoreScale<1e-9)=1;
        model.GP=cell(r,1);opts=statset('fitrgp');opts.MaxIter=500;
        for j=1:r
            y=scores(:,j)/model.ScoreScale(j);
            if std(y)<1e-9
                model.GP{j}=mean(y);
            else
                model.GP{j}=fitrgp(X,y,'KernelFunction','ardsquaredexponential', ...
                    'BasisFunction','constant','FitMethod','exact','PredictMethod','exact', ...
                    'Standardize',true,'Sigma',max(0.03,std(y)*0.08), ...
                    'SigmaLowerBound',1e-5,'Optimizer','quasinewton','OptimizerOptions',opts);
            end
        end
        model.Rank=r; model.Aggregation="SVD of training condition means across response channels with GP models for the latent scores";
    otherwise,error('Unknown method %s',method);
end
end
function v=pval(s,name,default)
v=default;f=fieldnames(s);i=find(strcmpi(f,name),1);if ~isempty(i),v=s.(f{i});end
end
function X=treeTable(T)
X=table(categorical(T.DLC),T.InflowAngle,T.WindSpeed,T.Height,categorical(T.Member),T.Azimuth, ...
    'VariableNames',{'DLC','InflowAngle','WindSpeed','Height','Member','Azimuth'});
end
function [X,levels]=envMatrix(T,levels)
if isempty(levels),levels=unique(string(T.DLC),'sorted');end
X=[T.WindSpeed T.InflowAngle];
for j=1:numel(levels),X=[X double(string(T.DLC)==levels(j))];end
end
