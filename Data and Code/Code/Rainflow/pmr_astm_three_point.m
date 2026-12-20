function cycles = pmr_astm_three_point(x)
x=double(x(:));assert(all(isfinite(x)),'All samples must be finite.');
cycles=zeros(0,5);
if numel(x)<2,return;end
ix=[1;find(diff(x)~=0)+1];
if numel(ix)<2,return;end
y=x(ix);turn=[1;find(diff(sign(diff(y)))~=0)+1;numel(y)];
ix=ix(turn);stack=zeros(numel(ix),1);top=0;cycles=zeros(2*numel(ix),5);nc=0;
for j=1:numel(ix)
    top=top+1;stack(top)=ix(j);
    while top>=3
        newest=abs(x(stack(top))-x(stack(top-1)));
        previous=abs(x(stack(top-1))-x(stack(top-2)));
        if newest<previous,break;end
        if top==3
            nc=nc+1;cycles(nc,:)=[.5,previous,(x(stack(1))+x(stack(2)))/2,stack(1),stack(2)];
            stack(1:2)=stack(2:3);top=2;
        else
            nc=nc+1;cycles(nc,:)=[1,previous,(x(stack(top-2))+x(stack(top-1)))/2,stack(top-2),stack(top-1)];
            stack(top-2)=stack(top);top=top-2;
        end
    end
end
for j=1:top-1
    a=stack(j);b=stack(j+1);r=abs(x(b)-x(a));
    if r==0,continue;end
    nc=nc+1;cycles(nc,:)=[.5,r,(x(a)+x(b))/2,a,b];
end
cycles=cycles(1:nc,:);
end
