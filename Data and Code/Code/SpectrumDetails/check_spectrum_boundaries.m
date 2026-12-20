function check_spectrum_boundaries(root)
arguments,root (1,1) string="",end
if strlength(root)==0,root=fileparts(fileparts(mfilename('fullpath')));end
rows={};
for m=[3 5]
 a=summary([],[],60,0,m);
 rows{end+1}=row("Empty cycle set",m,a.J==0&&isnan(a.P)&&~a.LogEligible,0);
 a=summary([1;.5],[0;0],60,0,m);
 rows{end+1}=row("Zero-range spectrum",m,a.J==0&&isnan(a.P)&&~a.LogEligible,0);
 a=summary([1;.5],[2;4],60,4,m);
 exact=(2^m+.5*4^m)/60;
 rows{end+1}=row("Half-cycle weighting",m,abs(a.J-exact)<1e-12,abs(a.J-exact));
 rows{end+1}=row("Positive-spectrum logarithmic eligibility",m,a.LogEligible&&isfinite(log10(a.P))&&a.P>0,0);
 ranges=[20;40;80];counts=[1;.5;1];C=1e12;D=sum(counts./(C*ranges.^(-m)));
 for scale=[.5 2]
  scaled=scale*ranges;assert(all(ranges>=5&ranges<=500)&&all(scaled>=5&scaled<=500));
  Ds=sum(counts./(C*scaled.^(-m)));err=abs(Ds/(scale^m*D)-1);
  rows{end+1}=row("Same-branch fixed-C scaling at a="+scale,m,err<1e-12,err);
 end
end
branchDamage=@(r)1e-7*((r<=100).*(r/100).^5+(r>100).*(r/100).^3);
assert(abs(branchDamage(100)-1e-7)<1e-20);
ratio=branchDamage(160)/(2^3*branchDamage(80));expected=1.5625;
rows{end+1}=row("Crossing the knee gives 1.5625 times the cubic prediction",3,abs(ratio-expected)<1e-12,abs(ratio-expected));
effective=@(range,mean)range./(1-max(mean,0)/100);ratio=effective(40,60)/(2*effective(20,30));
rows{end+1}=row("Goodman correction gives a range ratio of 1.75 relative to linear scaling",0,abs(ratio-1.75)<1e-12,abs(ratio-1.75));
bad=false;try,summary(1,1,0,1,3);catch,bad=true;end
rows{end+1}=row("Zero duration rejected",0,bad,0);
bad=false;try,summary(-1,1,60,1,3);catch,bad=true;end
rows{end+1}=row("Negative count rejected",0,bad,0);
T=vertcat(rows{:});assert(all(T.Passed));
writetable(T,fullfile(root,'SpectrumBoundaryChecks.csv'));
end
function x=summary(n,r,T,R,m)
assert(T>0&&R>=0&&numel(n)==numel(r)&&all(n>=0)&&all(r>=0));
x.N=sum(n);x.J=sum(n.*r.^m)/T;x.P=nan;x.LogEligible=x.N>0&&R>0&&x.J>0;
if x.LogEligible,x.P=sum(n.*(r/R).^m)/x.N;end
end
function t=row(name,order,passed,error)
t=table(string(name),order,error,logical(passed),'VariableNames',{'Check','Order','Error','Passed'});
end
