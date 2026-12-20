function check_signed_transfer(root)
rows={};range=[12;28;63;91];count=[1;.5;2;1];duration=120;C=2e12;
for m=[3,5]
 for k=[-2,-.3,0,.3,2]
  sigmaRange=abs(k).*range;
  direct=sum(count.*sigmaRange.^m/C)/duration;
  J=sum(count.*range.^m)/duration;factorized=abs(k)^m*J/C;
  err=abs(direct-factorized)/max(abs(direct),realmin);
  rows{end+1}=table("Signed constant transfer preserves nonnegative stress ranges",m,k,direct,factorized,err,err<1e-12,...
   'VariableNames',{'Check','Order','TransferCoefficient','DirectRate','FactorizedRate','RelativeError','Passed'});
 end
 for s=[1e-3,1e3]
  k=-.7;direct=sum(count.*(abs(k).*range).^m/C)/duration;
  factorized=abs(k/s)^m*sum(count.*(s*range).^m)/duration/C;
  err=abs(direct-factorized)/abs(direct);
  rows{end+1}=table("Reciprocal coefficient conversion preserves damage rate",m,k,direct,factorized,err,err<1e-12,...
   'VariableNames',{'Check','Order','TransferCoefficient','DirectRate','FactorizedRate','RelativeError','Passed'});
 end
end
T=vertcat(rows{:});assert(all(T.Passed));writetable(T,fullfile(root,'SignedTransferChecks.csv'));
end
