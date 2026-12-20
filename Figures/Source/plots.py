from artwork import *
import pandas as pd
import string,hashlib,itertools
PLOTS={}
WORKS=[]
def read(file,**kw):
    p=DATA/(file if file.startswith(('Derived/','Additional/','Diagnostics/')) else 'Results/'+file)
    rel=p.relative_to(DATA).as_posix()
    if rel not in WORKS:WORKS.append(rel)
    return pd.read_csv(p,low_memory=False,float_precision='round_trip',**kw)
def build(n):
    WORKS.clear()
    g=PLOTS[n]()
    assert g.n==n and ''.join(a for a,_,_ in g.panel_log)==string.ascii_lowercase[:len(g.panel_log)]
    g.src=WORKS.copy()
    g.save()
    print(n,len(g.panel_log),len(g.ops),flush=True)
def plot(n):
    def decorator(fn):
        PLOTS[n]=fn
        return fn
    return decorator
def take(df,**pairs):
    ix=np.ones(len(df),bool)
    for k,v in pairs.items():ix&=df[k].to_numpy()==v
    r=df.loc[ix]
    assert len(r)>0,pairs
    return r
def one(df,**pairs):
    r=take(df,**pairs);assert len(r)==1,(pairs,len(r))
    return r.iloc[0]
def seq(n):return list(range(n))
def ecdf(z):
    x=np.sort(np.asarray(z));n=len(x)
    return np.repeat(x,2),np.repeat(np.arange(n+1)/n,2)[1:-1]
dl=['DLC12','DLC24A','DLC24B','DLC24C','DLC64']
dlab=['1.2','2.4A','2.4B','2.4C','6.4']
family=['Tower','Brace','Horizontal']
flab=['Column','Diagonal','Horizontal']
tgt=['My','Mz'];tc=[BEND,TOR];tname=['Bending','Torsion'];tm=['o','^']
scales=['PeakToPeak','CycleRMS']
pa=['P1','P2','P3'];pc=[P1,P2,P3];pm=['o','s','^']
models=['L1_A1','C1_A1_Cubic','L2_A2_3','C2_A2_Quadratic','C3_A1_CubicPlusP3']
amods=['A0','A1','A2_3','A2_5']
alab=['A0','A1',['A2',sub(3)],['A2',sub(5)]]
prleg=[('P1',P1,'o'),('P2',P2,'s')]
prline=[('P1',P1,'o',(),True),('P2',P2,'s',DASH,True)]
mlab=[('Bending',BEND,'bar'),('Torsion',TOR,'bar')]
dlleg=[(lab,col,m)for lab,col,m in zip(dlab,DLC,DLCM)]
GACC='Gain from coverage (%)'
LR='logRMSE (decades)'
ERR='Reduction in logRMSE (%)'
BUD='Simulations / partition'
def place_legend(a,items,**kw):

    loc={
        '04':dict(a='tr',b='tr',d='br',e='br'),
        '05':dict(a='tr',b='tr',c='tr',d='tr',e='tl'),
        '06':dict(a='tr',b='tr',c='tl',d='tr',e='tr',f='tl'),
        '07':dict.fromkeys('abcd','br'),
        '12':dict.fromkeys('abcd','tr'),
        '14':dict.fromkeys('cd','bl'),
        'S5':dict.fromkeys('abcd','bm'),
        'S7':dict.fromkeys('abcd','br'),
        'S8':dict.fromkeys('cd','tr'),
    }.get(a.f.n,{}).get(a.f.g[-1],'ar')
    if a.f.n=='S5':kw['dy']=-13
    if loc!='ar':kw['dx']=0
    a.legend(items,loc,**kw)
def shade(v):return diverge(v/100)
@plot('02')
def archive():
    d=read('Derived/Spectra/AnalysisRows.csv')
    c=d.drop_duplicates('ConditionID')
    assert len(c)==56 and len(d)==21168
    f=Figure('02',680)
    a=Ax(f,'a',(77,40,397,235),(0,25),(-46,46),range(0,26,5),range(-40,41,20),'Wind speed (m/s)','Inflow angle (°)',yoff=54)

    for i in [0,1,2,3,4]:
        for r in take(c,DLC=dl[i]).itertuples():
            x,y=a.xy(r.WindSpeed,r.InflowAngle)
            f.dot(x,y,DLC[i],DLCM[i],[6.6,4.1,2.15,5.6,5.1][i],i!=2,1.85)
    place_legend(a,[(lab,col,m,None,i!=2)for i,(lab,col,m)in enumerate(dlleg)],dx=0,s=16.6)
    b=Ax(f,'b',(574,40,407,235),(-.52,4.52),(0,31),seq(5),range(0,31,5),'DLC','Number of conditions',xtxt=dlab,yoff=51,gy=False)
    for i,name in enumerate(dl):
        z=take(c,DLC=name);h=len(z)
        assert z.Duration_s.nunique()==1
        b.bar(i,h,.60,DLC[i])
        f.text(b.X(i),b.Y(h)-14,'%d s'%z.Duration_s.iloc[0])
    a=Ax(f,'c',(77,379,397,241),(0,1.59),(0,1.025),[0,.3,.6,.9,1.2,1.5],np.arange(0,1.01,.2),'SD of log damage (decades)','Cumulative probability',yoff=56)
    b=Ax(f,'d',(574,379,407,241),(.8,6.2),(-.012,.515),range(1,7),np.arange(0,.51,.1),'Realizations per condition','RMSE in log damage (decades)',yoff=53)
    for j,t in enumerate(tgt):
        z=take(d,Target=t).groupby(['ConditionID','LocationID']).LogDamage
        assert np.all(z.size()==6)
        sd=z.std(ddof=1).to_numpy()
        f.group('Panel c')
        a.trace(*ecdf(sd),tc[j],2.5,DASH if j else None)
        m=np.mean(sd**2)
        f.group('Panel d')
        rr=np.arange(1,7)
        b.trace(rr,np.sqrt(m*(1/rr-1/6)),tc[j],2.25,None,'o',4.0,True)
        b.trace(rr[:-1],np.sqrt(m*(1/rr[:-1]+1)),tc[j],2.25,DASH,'s',4.0,True)
    f.group('Panel c')
    a.legend([('Bending',BEND,None,()),('Torsion',TOR,None,DASH)],'br',cols=1,dy=-22)
    f.group('Panel d')
    b.legend([('Bending, mean',BEND,'o',(),True),('Bending, unused',BEND,'s',DASH,True),('Torsion, mean',TOR,'o',(),True),('Torsion, unused',TOR,'s',DASH,True)],'tr',cols=2,s=16.3,dy=3)
    return f
@plot('03')
def spectra():
    d=read('Derived/Spectra/SpectrumDescriptors.csv')
    f=Figure('03',705)
    labs=[['log',sub(10),' (',var('R'),' / ',var('R'),sub(0),')'],['log',sub(10),' (',var('ν'),' / ',var('ν'),sub(0),')'],['log',sub(10),' ',var('P'),sub(3)]]
    yr=[(5.1,8.6),(-.66,.86),(-3.35,-1.15),(-.005,.35),(-.005,.22),(-.005,.35)]
    yt=[np.arange(5.5,8.6,.5),np.arange(-.6,.81,.2),np.arange(-3,-1.1,.5),np.arange(0,.351,.05),np.arange(0,.21,.05),np.arange(0,.351,.05)]
    for i in range(6):
        row,j=divmod(i,3)
        a=Ax(f,'abcdef'[i],(73+331*j,40+349*row,248,254),(-.5,4.5),yr[i],seq(5),yt[i],'DLC',labs[j] if row==0 else 'Within-condition SD (decades)',xtxt=dlab,yoff=57,sx=16.2)
        place_legend(a,mlab,s=16.6)
        for u,t in enumerate(tgt):
            for k,name in enumerate(dl):
                ss=take(d,LoadComponent=t,DLC=name)
                z=np.log10(ss[['PeakToPeak','CycleRate','P3'][j]])
                if row:z=z.groupby([ss.ConditionID,ss.StationIndex]).std(ddof=1)
                assert min(z)>yr[i][0] and max(z)<yr[i][1]
                a.box(k+(u-.5)*.33,z,tc[u],12.8,1.3)
    return f

def parts4(d,tab):
    return [one(d,Model=m).RMSE for m in tab]
@plot('04')
def addition():
    d=read('SpectrumDetails/ModelMetrics.csv')
    p=take(read('SpectrumDetails/PairedEffects_Summary.csv'),Scale='PeakToPeak',Contrast='A2_3-A1')
    f=Figure('04',806)
    for j,t in enumerate(tgt):
        ax=Ax(f,'ab'[j],(86+497*j,40,394,178),(-.30,3.3),(.025,.26) if j==0 else (.025,.17),seq(4),np.arange(.05,.26 if not j else .16,.05),None,LR,xtxt=alab,yoff=65)
        for i in range(2):
            ys=parts4(take(d,Target=t,Partition=i+1,Stratum='All',Scale='PeakToPeak'),amods)
            ax.trace(seq(4),ys,pc[i],2.5,() if not i else DASH,pm[i],5 if not i else 3.8,i==0)
        place_legend(ax,[('P1',P1,'o',(),True),('P2',P2,'s',DASH)])
    for j in range(3):
        x=86+497*(j%2);y=299 if j<2 else 571
        ax=Ax(f,'cde'[j],(x,y,394,174),(-.5,2.5 if not j else 4.5),(0,80),seq(3 if not j else 5),[0,20,40,60,80],'Member family' if not j else 'DLC',ERR,xtxt=flab if not j else dlab,yoff=53,sylab=17.5,gy=j!=0)
        for i,t in enumerate(tgt):
            if j and i!=j-1:continue
            for q in range(2):
                for k,member in enumerate(family if not j else dl):
                    z=one(p,Target=t,Partition=q+1,StratumValue=member)
                    pos=k+(i-.5)*.35+(q-.5)*.115 if not j else k+(q-.5)*.16
                    ax.vci(pos,100*z.RelativeGain,100*z.GainLow95,100*z.GainHigh95,tc[i],pm[q],4.2,3.7,1.8,q==0)
        lg=[(tname[u]+' P'+str(q+1),tc[u],pm[q],None,q==0) for u in range(2) for q in range(2)]
        if j:place_legend(ax,lg[(j-1)*2:j*2],dx=4)
        else:ax.legend(lg,'bm',cols=2,dy=-28)
    ax=Ax(f,'f',(583,571,394,174),(-.5,3.5),(-.16,.01),seq(4),[-.15,-.1,-.05,0],None,'ΔlogRMSE (decades)',xtxt=['Bending P1','Bending P2','Torsion P1','Torsion P2'],yoff=65,yzero=True)
    for i,t in enumerate(tgt):
        for q in range(2):
            z=one(p,Target=t,Partition=q+1,Stratum='All')
            ax.vci(i*2+q,z.DeltaRMSE,z.DeltaLow95,z.DeltaHigh95,tc[i],pm[q],4.8,5,2,q==0)
    return f
@plot('05')
def flexibility():
    d=read('Spectrum/ModelMetrics.csv')
    p=take(read('Spectrum/PairedEffects_Summary.csv'),BaseModel=models[1])
    meta=read('Spectrum/AllFitMetadata.csv')
    f=Figure('05',1026)
    for i in range(4):
        j,u=divmod(i,2);t=tgt[u];scale=scales[j]
        a=Ax(f,'abcd'[i],(87+496*u,39+219*j,394,147),(-.35,4.35),(0,.40),seq(5),np.arange(0,.41,.1),None,'logRMSE (decades)',xtxt=[s[:2]for s in models],yoff=55,sylab=17.3)
        for q in range(2):
            vs=parts4(take(d,Scale=scale,Target=t,Partition=q+1,Stratum='All'),models)
            a.trace(seq(5),vs,pc[q],2.25,DASH if q else None,pm[q],4.8 if not q else 3.9,not q)
        place_legend(a,[('P1',P1,'o',(),True),('P2',P2,'s',DASH)])
    series=[(s,t,q) for s in scales for t in tgt for q in [1,2]]
    labs=[['Peak ' if s==scales[0] else 'RMS ',var('M'),sub(t[-1],'i'),' P'+str(q)] for s,t,q in series]
    e=Ax(f,'e',(119,477,363,181),(-2,102),(-.55,7.55),range(0,101,20),list(range(7,-1,-1)),'Reduction relative to C1 (%)',None,ytxt=labs,sy=15.8,gy=False,gx=True)
    for i,(s,t,q) in enumerate(series):
        for r in [0,1]:
            z=one(p,Target=t,Scale=s,Partition=q,Stratum='All',NewModel=models[3+r])
            e.hci(z.RelativeGain*100,7-i+.19-r*.38,z.GainLow95*100,z.GainHigh95*100,[COVER,FIVE][r],['o','d'][r],3.75,2.5,1.7,r==0)
    place_legend(e,[('C2',COVER,'o',None,True),('C3',FIVE,'d')])
    a=Ax(f,'f',(582,477,395,181),(-.5,4.5),(0,10.7),seq(5),range(0,11,2),'Model','Effective degrees of freedom',xtxt=[s[:2]for s in models],yoff=48,sylab=17.2)
    for i,name in enumerate(models):
        v=take(meta,Model=name).ContinuousEffectiveDF
        assert len(v)==1260 and v.min()>=0 and v.max()<10.7
        a.box(i,v,[P1,PLAIN,INDEP,COVER,FIVE][i],29,1.15)
    for q in range(2):
        x=114+496*q;y=751
        f.panel('gh'[q],x-18,y-23)
        arr=np.array([[100*one(p,Target=t,Scale=s,Partition=pt,StratumValue=n,NewModel=models[3+q]).RelativeGain for n in dl]for s,t,pt in series])
        heat(f,x,y,371,177,arr,shade,15.7)
        for i,lab in enumerate(labs):f.text(x-8,y+(i+.5)*177/8,lab,15.8,a='r')
        for i,l in enumerate(dlab):f.text(x+(i+.5)*371/5,y+194,l,17)
        f.text(x+185.5,y+215,'DLC',18)

    keybar(f,418,989,362,10,lambda z:diverge(1.25*z-.25),[0,.2,.6,1],['−25','0','50','100'])
    f.text(399,994,'Reduction in logRMSE (%)',17,a='r')
    return f


@plot('06')
def calibrate():
    d=pd.concat([read('Mechanical/Figure_H1_Strong_References_Data.csv'),read('Validation/fifth_rate_levels.csv')],ignore_index=True)
    e=take(read('Mechanical/Paired_Effects_All_Strata.csv'),Stratum='All',NewModel='J3J5_FreeSlope_DLC')
    methods=['J3_FixedSlope_Global','J3_FixedSlope_DLC','J3_FreeSlope_DLC','J5_FreeSlope_DLC','J3J5_FreeSlope_DLC']+[models[j] for j in [0,2,1,3,4]]
    labs=['R0','RD','R3','R5','R35','L1','L2','C1','C2','C3']
    f=Figure('06',875)
    for h,t in enumerate(tgt):
        y=42+h*302
        for i,m in enumerate(['LogRMSE','DamageWAPE']):
            a=Ax(f,'abcdef'[h*3+i],(72+i*315,y,256,216),(-.55,9.55),(0,1 if not i else .68),seq(10),np.arange(0,1.05 if not i else .61,.2),None,LR if not i else 'WAPE',xtxt=labs,yoff=52,sx=15.25)
            for j,name in enumerate(methods):
                for q in range(2):
                    o=one(d,Model=name,Target=t,Partition=q+1)
                    a.vci(j+(q-.5)*.35,o[m],o[m+'_Low'],o[m+'_High'],pc[q],pm[q],3.55,3.1,1.65)
            place_legend(a,prleg)
        a=Ax(f,'cf'[h],(765,y,223,216),(-298,54) if not h else (-390,82),(-.55,3.55),[-250,-150,-50,0] if not h else [-300,-200,-100,0,75],[3,2,1,0],'Error reduction (%)',None,ytxt=['C2 · logRMSE','C2 · WAPE','C3 · logRMSE','C3 · WAPE'],sy=16.2,gx=True,gy=False,xzero=True)
        for k,(c,m) in enumerate(itertools.product(models[3:5],('LogRMSE','DamageWAPE'))):
            for q in range(2):
                o=one(e,Target=t,Partition=q+1,Comparator=c,Metric=m)
                a.hci(100*o.Gain,3-k+.115-.23*q,100*o.GainLow,100*o.GainHigh,pc[q],pm[q],3.7,3,1.75)
        place_legend(a,prleg)
    c=take(read('CycleContributions/Contrasts.csv'),Metric='logRMSE')
    for h,t in enumerate(tgt):
        a=Ax(f,'gh'[h],(79+309*h,645,245+6*h,173),(-.5,2.5),(-.026,.011),seq(3),[-.02,-.01,0,.01],None,'Change in logRMSE' if h==0 else None,xtxt=['RD','L2','C3'],yoff=62,yzero=True)
        for i,(u,v) in enumerate([('RDUpper05','RD'),('L2Upper05','L2'),('Upper05','C3')]):
            for q in range(2):
                w=one(c,Partition=pa[q],Target=t,Model=u,Reference=v)
                a.vci(i+(q-.5)*.26,w.Difference,w.Lower,w.Upper,pc[q],pm[q],3.8,3.6)
        a.legend(prleg,'ar')
    a=Ax(f,'i',(765,645,223,173),(-.26,.014),(-.49,1.5),[-.25,-.15,-.05,0],[1,0],'Change in logRMSE',None,ytxt=['Bending','Torsion'],gx=True,gy=False,xzero=True)
    for h,t in enumerate(tgt):
        for q in range(2):
            w=one(c,Partition=pa[q],Target=t,Model='Upper05',Reference='Rest95')
            a.hci(w.Difference,1-h+.105-.21*q,w.Lower,w.Upper,pc[q],pm[q],4,3.5)
    a.legend(prleg,'ar')

    return f
@plot('07')
def residuals():
    df=take(read('SpectrumDetails/WithinConditionCenteredRows.csv'),Scale=scales[0])
    assoc=take(read('SpectrumDetails/WithinConditionPartialAssociation.csv'),Scale=scales[0],Order=3)
    cov=take(read('SpectrumDetails/LogMomentVarianceDecomposition.csv'),Scale=scales[0],Member='All')
    f=Figure('07',839)
    for i,t in enumerate(tgt):
        a=Ax(f,'ab'[i],(81+499*i,41,397,195),(-.4,.3) if not i else (-.3,.3),(-.72,.43) if not i else (-.4,.35),np.arange(-.4 if not i else -.3,.31,.1),np.arange(-.6,.41,.2) if not i else np.arange(-.4,.31,.1),['Residual log',sub(10),' ',var('P'),sub(3),' (decades)'],'Log damage rate residual (decades)',yoff=60,sylab=17.1,gy=False)
        z=take(df,Target=t)
        Z=z[['CenteredLogR','CenteredLogNu']].values
        A=z[['CenteredLogP3','CenteredLogRate']].values
        U=A-Z@np.linalg.lstsq(Z,A,rcond=None)[0]
        est=one(assoc,Target=t,Member='All')
        assert abs(np.corrcoef(U.T)[0,1]-est.PartialCorrelation)<1e-10
        for x,y in U:f.dot(*a.xy(x,y),pale(tc[i],.51),'o',1.42)
        lo,hi=U[:,0].min(),U[:,0].max()
        a.line(lo,lo*est.PartialSlope,hi,hi*est.PartialSlope,tc[i],2.9)
        place_legend(a,[('Residuals',pale(tc[i],.51),'o'),('Linear fit',tc[i],None,())])
    leg=[(m,c,k)for m,c,k in zip(tname,tc,tm)]
    for j in range(2):
        a=Ax(f,'cd'[j],(81+499*j,327,397,176),(-.5,2.5),(.7,.96) if not j else (57,87),seq(3),np.arange(.7,.96,.05) if not j else range(60,86,5),'Member family','Partial correlation' if not j else 'Residual variance explained (%)',xtxt=flab,yoff=60,sylab=17.2)
        for u,t in enumerate(tgt):
            z=[one(assoc,Target=t,Member=v) for v in family]
            if not j:
                for i,o in enumerate(z):
                    a.vci(i+(u-.5)*.21,o.PartialCorrelation,o.PartialCorrelationLow95,o.PartialCorrelationHigh95,tc[u],tm[u],4.6,4.2)
            else:
                for i,o in enumerate(z):f.dot(*a.xy(i+(u-.5)*.18,100*o.IncrementalExplainedFractionOfA1Residual),tc[u],tm[u],5.4)
        place_legend(a,leg)
    for j,order in enumerate([3,5]):
        a=Ax(f,'ef'[j],(81+499*j,602,397,185),(-.5,2.5),(-.27,1.36),seq(3),[-.2,0,.3,.6,.9,1.2],None,'Signed variance share',xtxt=['Cycle rate','Range','Spectrum shape'],yoff=59,yzero=True)
        for u,t in enumerate(tgt):
            parts=[one(cov,Target=t,Order=order,Term=name).SignedCovarianceFraction for name in ['Cycle rate','Amplitude','Spectrum shape']]
            assert abs(sum(parts)-1)<1e-8
            for i,v in enumerate(parts):a.bar(i+(u-.5)*.28,v,.25,tc[u])
        place_legend(a,mlab)
    return f


bud=[72,108]
settings=list(itertools.product(tgt,bud))
bud_pr=list(itertools.product(bud,[1,2]))
blab=[f'{bu} / P{i}'for bu,i in bud_pr]
methodsGP=['IndependentLocationGP','LowRankGP','StateInterpolation']
MGP=['Independent GP','Shared GP','Interpolation']
MC=[INDEP,SHARED,INTERP]
MM=['o','s','^']
legendGP=list(zip(MGP,MC,MM))
partlabels=['Partition 1','Partition 2']
def ref(m='CommonAnchor',file='PairedEffects_AllRepetitions'):
    return read('AllocationReference/'+m+'/Summary/'+file+'.csv')
def representation(match,file):
    return read('RepresentationDetails/'+('CommonAnchor' if match else 'Original')+'Allocation/'+file+'.csv')
def spread(y,sep):
    pts=[]
    for i,v in enumerate(y):
        offsets=[0,-1,1,-2,2,-3,3,-4,4,-5,5]
        acceptable=[n for n in offsets if not any(x==n and abs(v-h)<sep for x,h in pts)]
        off=acceptable[0] if acceptable else (i%5)-2
        pts.append((off,v))
    return pts
@plot('09')
def sampling():
    d=take(ref(),Scope='All')
    chk=ref(file='PrimaryIndependentGP_Summary')
    f=Figure('09',643)
    for i,(t,bu) in enumerate(settings):
        v=take(d,Target=t,Budget=bu)
        limits=[(-.327,.083),(-.211,.068),(-.274,.17),(-.24,.085)][i]
        ticks=[np.arange(-.3,.06,.1),np.arange(-.2,.06,.05),np.arange(-.2,.15,.1),np.arange(-.2,.06,.05)][i]
        a=Ax(f,'abcd'[i],(85+494*(i%2),41+319*(i//2),400,235),(-.49,1.49),limits,[0,1],ticks,None,'ΔlogRMSE (decades)',xtxt=partlabels,yoff=62,yzero=True)
        for q in (0,1):
            for k,method in enumerate(methodsGP):
                pos=q+(k-1)*.265
                xx=take(v,Partition=q+1,Method=method).DeltaRMSE.to_numpy()
                assert len(xx)==(20 if bu==72 else 10)
                lo,hi=np.quantile(xx,[.25,.75])
                if k==0:
                    chk1=one(chk,Partition=q+1,Target=t,Budget=bu,Scope='All')
                    assert np.allclose([xx.mean(),lo,hi],[chk1.DeltaRMSE_Mean,chk1.DeltaRMSE_Q25,chk1.DeltaRMSE_Q75])
                points=spread(sorted(a.Y(y)for y in xx),6.3)
                mid=(max(x for x,y in points)+min(x for x,y in points))/2
                for x,y in points:f.dot(a.X(pos)-7+(x-mid)*6.1,y,pale(MC[k],.40),MM[k],3.15)
                a.vci(pos+.065,xx.mean(),lo,hi,MC[k],MM[k],5,5,2.5)
        place_legend(a,legendGP,s=16.2,dx=6)
    return f
def GP_uncertainty(n,metric):
    v=take(read('Allocation/Paired_Summary.csv'),Scope='ArchiveCase',Scale='Damage',Metric=metric)
    assert len(v)==40
    modelsGP=['ReferenceGP','HomoML','RepDiagPopulation','RepDiagFinite6','RepCovFinite6']
    labs=['Reference GP','Homoscedastic','Population diag.','Finite diag.','Finite cov.']
    f=Figure(n,630,mm=160 if n.startswith('S') else 166)
    for i,(t,bu) in enumerate(settings):
        isw=metric=='WAPE'
        limits=(-.16,.005) if isw else (-.14,.03)
        ticks=np.arange(-.16,.01,.04) if isw else [-.12,-.08,-.04,0,.02]
        xl='ΔWAPE (coverage − replication)' if isw else 'ΔlogRMSE (decades)'
        a=Ax(f,'abcd'[i],(128+499*(i%2),40+310*(i//2),349,215),limits,(-.5,4.5),ticks,[4,3,2,1,0],xl,None,ytxt=labs,sy=16.2,gy=False,gx=True,xzero=True)
        for j,m in enumerate(modelsGP):
            for q in [0,1]:
                r=one(v,Method=m,Target=t,Budget=bu,Partition=q+1)
                a.hci(r.MeanDelta,4-j+.115-.23*q,r.FixedFitLo,r.FixedFitHi,pc[q],pm[q],4.6,3.6,1.75)
        place_legend(a,[('Partition 1',P1,'o'),('Partition 2',P2,'s')])
    return f
@plot('10')
def covariance_log():
    return GP_uncertainty('10','LogRMSE')
@plot('S9')
def covariance_wape():
    return GP_uncertainty('S9','WAPE')
@plot('11')
def strata():
    d=ref()
    f=Figure('11',654)
    arrs=[]
    for t,bu in settings:
        v=take(d,Target=t,Budget=bu)
        arrs.append(np.array([[take(v,Partition=q,Method=m,Scope=s).DeltaRMSE.mean() for s in dl]for q in [1,2] for m in methodsGP]))
    limit=max(abs(v).max() for v in arrs)
    assert round(limit,4)==.1969
    for i,z in enumerate(arrs):
        x=143+500*(i%2);y=40+285*(i//2);w=347;h=190
        f.panel('abcd'[i],x-18,y-23)
        heat(f,x,y,w,h,z,lambda r:diverge(-r/.20),16.0)
        for j in range(6):
            f.text(x-8,y+(j+.5)*h/6,'P'+str(1+j//3)+'  '+['Indep. GP','Shared GP','Interpolation'][j%3],16.1,a='r')
        f.line(x,y+h/2,x+w,y+h/2,INK,1.5)
        for k,l in enumerate(dlab):f.text(x+w*(k+.5)/5,y+h+15,l)
        f.text(x+w/2,y+h+38,'DLC',17.6)
    keybar(f,216,607,568,13,lambda z:diverge(1-2*z),[0,.25,.5,.75,1],['−0.20','−0.10','0','0.10','0.20'],'ΔlogRMSE (coverage − replication), decades')
    f.text(197,614,'Favors coverage',16.7,'r',POS,'r')
    f.text(802,614,'Favors replication',16.7,'r',NEG,'l')
    return f
@plot('12')
def matched():
    data=[take(representation(q,'Primary_ConditionBootstrap'),Scope='ArchiveCase',Scale='Damage',Method=methodsGP[0]) for q in (0,1)]
    f=Figure('12',668)
    for i,(t,bu) in enumerate(settings):
        limits=[(-4,72),(-5,59),(-48,86),(-15,84)][i]
        step=10 if i<2 else 20
        ticks=range(-40 if i==2 else 0,limits[1],step)
        a=Ax(f,'abcd'[i],(76+i%2*498,42+i//2*329,402,223),(-.54,3.54),limits,seq(4),ticks,None,GACC,xtxt=['P1','P2']*2,yoff=52,yzero=True)
        for j in range(4):
            o=one(data[j//2],Target=t,Budget=bu,Partition=j%2+1)
            assert o.NBootstrap==2500
            for k,m in enumerate(['LogMSEGain','WAPEGain']):
                a.vci(j+(k-.5)*.215,100*o[m],100*o[m+'Lo'],100*o[m+'Hi'],[LOG,WAPE][k],['o','s'][k],4.85,5,2)
        place_legend(a,[('logMSE',LOG,'o'),('WAPE',WAPE,'s')])
        for j,label in enumerate(['Unmatched','Matched at 2 m/s']):
            f.line(a.X(2*j-.34),a.b+31,a.X(2*j+1.34),a.b+31,'#A1B3BC',1.1)
            f.text(a.X(2*j+.5),a.b+47,label,17,c=PLAIN if not j else MATCH)
    return f


@plot('13')
def ranking():
    d=read('Derived/Spectra/AnalysisRows.csv')
    r=read('RepresentationDetails/RankStructure/CaseRankStructure.csv')
    z=read('RepresentationDetails/RankStructure/TrueTopKSetFrequency.csv')
    f=Figure('13',1034)
    colors=['#16577F','#74416E']
    for i in range(4):
        j=i%2
        t=tgt[j]
        heights=sorted(d.Height.unique(),reverse=True)
        cats=list(itertools.product(family,[0,45] if not j else [0]))
        b=take(d,Target=t)
        k=5 if not j else 3
        y=40 if i<2 else 429
        x=78+496*j;w=402;h=266 if i<2 else 176
        f.panel('abcd'[i],x-18,y-23)
        vals=b.pivot(index='CaseID',columns='LocationID',values='Damage')
        rel=vals.div(vals.max(axis=1),axis=0)
        ctr=vals.rank(axis=1,ascending=False,method='min').le(k)
        assert (ctr.sum(axis=1)==k).all()
        freq=ctr.mean(axis=0)*100
        maxid=vals.idxmax(axis=1)
        assert maxid.nunique()==1 and maxid.iloc[0]==take(r,Target=t).TrueTop1Location.iloc[0]
        v=rel.median(axis=0) if i<2 else freq
        cw=w/len(cats);rh=h/7
        for row,hh in enumerate(heights):
            ypos=y+row*rh
            f.text(x-8,ypos+rh/2,fmt(hh),16,a='r')
            for col,(fam,az) in enumerate(cats):
                xpos=x+col*cw
                key=f'h{hh:.1f}|{fam}|az{az}'
                val=v[key];s=(1+math.log10(val)/16) if i<2 else val/100
                colr=mixed('#F7F9FB',colors[i//2],min(1,max(0,s)))
                ink=contrast(colr)
                f.rect(xpos,ypos,cw,rh,colr,WHITE,1.15,'cell')
                xx=xpos+cw/2;yy=ypos+rh/2
                if val>0 and val<.001:
                    lead,ex=f'{val:.3e}'.split('e')
                    if cw>100:f.text(xx,yy,[lead+' × 10',power(int(ex))],16,c=ink,role='value')
                    else:
                        f.text(xx,yy-9.2,lead,15.2,c=ink,role='value')
                        f.text(xx,yy+9.0,['×10',power(int(ex))],15.1,c=ink,role='value')
                else:f.text(xx,yy,(f'{val:.4f}' if i<2 else f'{val:.2f}'),16.0,c=ink,role='value')
                if key==maxid.iloc[0]:
                    f.rect(xpos+1.6,ypos+1.6,cw-3.2,rh-3.2,None,'#FFCE64',2.7,'maximum')
        f.text(x-57,y+h/2,'Elevation (m)',18,rot=-90,role='axis')
        for col,(fam,az) in enumerate(cats):
            f.text(x+cw*(col+.5),y+h+14,{'Tower':'TC','Brace':'DB','Horizontal':'CB'}[fam]+('' if j else '/'+str(az)+'°'),16.5)
        f.text(x+w/2,y+h+36,'Member family' if j else 'Member family / loading direction',17.4)
        if i in [1,3]:
            barY=y+h+57
            keybar(f,412,barY,376,11,lambda u:mixed('#F7F9FB',colors[i//2],u),[0,.25,.5,.75,1],[['10',power(e)] for e in (-16,-12,-8,-4,0)] if i==1 else ['0','25','50','75','100'])
            f.text(380,barY+6,'Median relative damage' if i==1 else 'Top-set frequency (%)',17.4,a='r')
    a=Ax(f,'e',(81,739,400,221),(.00055,1),(-.02,1.025),[.001,.01,.1,1],np.arange(0,1.01,.2),'Relative gap at the cutoff','Cumulative probability',xtxt=[['10',power(i)]for i in range(-3,1)],logx=True,yoff=54,xoff=47)
    for j,t in enumerate(tgt):
        u=take(r,Target=t)
        a.trace(*ecdf(u.TopKBoundaryRelativeGap),tc[j],2.55,DASH if j else None)
    place_legend(a,[('Bending',BEND,None,()),('Torsion',TOR,None,DASH)])
    a=Ax(f,'f',(573,739,405,221),(-.6,4.6),(0,113),seq(5),[0,25,50,75,100],None,'Fraction of cases (%)',xtxt=list('ABCAB'),yoff=57,gy=False)
    k=0
    for j,t in enumerate(tgt):
        rows=take(z,Target=t).sort_values('CaseCount',ascending=False)
        assert sum(rows.CaseCount)==336
        for rr in rows.itertuples():
            freq=rr.CaseCount/336*100
            a.bar(k,freq,.56,tc[j])
            f.text(a.X(k),a.Y(freq)-13,f'{freq:.2f}',16.6)
            k+=1
    for j,m0 in enumerate(['Bending','Torsion']):
        xx=(a.X(1) if not j else a.X(3.5))
        f.text(xx,a.b+42,m0,17,c=tc[j])
        f.line(a.X([-.37,2.63][j]),a.b+28,a.X([2.37,4.37][j]),a.b+28,pale(tc[j],.45),1)
    return f


@plot('14')
def profile():
    d=read('Shape/EndpointMetrics.csv')
    u=take(read('Shape/ConditionBootstrap.csv'),Reference='LowRankGP')
    f=Figure('14',898)
    parts=['Partition1','Partition2','Partition3']
    models=['IndependentLocationGP','LowRankGP','Rank1GP','GlobalShapeScalarGP','DLCShapeScalarGP']
    for j,t in enumerate(tgt):
        lim=.15 if not j else .037
        ax=Ax(f,'ab'[j],(90+497*j,40,391,190),(-.53,4.53),(0,lim),seq(5),[0,.05,.1,.15]if not j else [0,.01,.02,.03],None,'logMSE (decades²)',xtxt=['Indep.','Shared','Rank 1','Global','DLC'],yoff=59,sy=16.4)
        for m,key in enumerate(models):
            for q,l in enumerate(parts):
                v=one(d,PartitionLabel=l,Target=t,Method=key,Scope='ArchiveCase')
                assert abs(v.AmplitudeMSE+v.ShapeMSE-v.LogMSE)<1e-10
                x=m+(q-1)*.255
                ax.bar(x,v.AmplitudeMSE,.205,AMP)
                ax.bar(x,v.LogMSE,.205,PROF,base=v.AmplitudeMSE)
        place_legend(ax,[('Common shift',AMP,'bar'),('Spatial profile',PROF,'bar')])
    for j,t in enumerate(tgt):
        lim=(.00072,.22) if not j else (.000013,.0038)
        yt=[.001,.01,.1] if not j else [.0001,.001]
        ax=Ax(f,'cd'[j],(90+497*j,317,391,187),(-.54,4.54),lim,seq(5),yt,'DLC','Profile MSE (decades²)',xtxt=dlab,ytxt=[powers10(y)for y in yt],logy=True,yoff=59)
        for k,key in enumerate(['GlobalShapeOracle','DLCShapeOracle']):
            for m,case in enumerate(dl):
                for q,l in enumerate(parts):
                    v=one(d,PartitionLabel=l,Target=t,Method=key,Scope='DLC',DLC=case)
                    f.dot(*ax.xy(m+(q-1)*.128+(k-.5)*.44,v.ShapeMSE),[GLOBAL,LOCAL][k],pm[q],3.7,True,1.8)
        place_legend(ax,[('Global',GLOBAL,'bar'),('DLC',LOCAL,'bar')]+[(pa[k],INK,pm[k],None,True)for k in range(3)],s=16,dx=5)
    for j,t in enumerate(tgt):
        xl=89+497*j;y=615
        f.panel('ef'[j],xl-18,y-23)
        ranges=[(-2,23),(-38,248)] if not j else [(-1.7,8.1),(-7,115)]
        tick=[[0,5,10,15,20],[0,100,200]] if not j else [[0,2,4,6,8],[0,25,50,75,100]]
        for m,name in enumerate(['LogRMSERelativeChange','WAPERelativeChange']):
            x=xl+208*m;w=184;h=213
            lo,hi=ranges[m]
            X=lambda a:x+w*(a-lo)/(hi-lo)
            Y=lambda k:y+h*(k+.5)/6
            f.line(x,y+h,x+w,y+h,INK,1.6)
            for v in tick[m]:
                f.line(X(v),y,X(v),y+h,GREY if v==0 else GRID,1.3 if v==0 else .8,(5,4)if v==0 else None)
                f.line(X(v),y+h,X(v),y+h+4,INK,1.3)
                f.text(X(v),y+h+17,fmt(v),16.4)
            f.text(x+w/2,y+h+43,['ΔlogRMSE (%)','ΔWAPE (%)'][m],17.4)
            f.line(x,y+h/2,x+w,y+h/2,'#B3C1CB',1)
            for g,label in enumerate(models[-2:]):
                c=[GLOBAL,LOCAL][g]
                for q,l in enumerate(parts):
                    yy=Y(3*g+q)
                    r=one(u,PartitionLabel=l,Target=t,Method=label)
                    v0,v,v1=[100*r[name+key] for key in ['Lo','','Hi']]
                    assert lo<=v0<=v<=v1<=hi and r.NBootstrap==2500
                    f.line(X(v0),yy,X(v1),yy,c,2.1)
                    for bound in [v0,v1]:f.line(X(bound),yy-4,X(bound),yy+4,c,1.7)
                    f.dot(X(v),yy,c,pm[q],4.8,True,2.1)
                    if not m:f.text(x-6,yy,('Global ' if not g else 'DLC ')+pa[q],16,a='r')
        f.legend(xl+382,y-23,[('Global profile',GLOBAL,'bar'),('DLC profile',LOCAL,'bar')],anchor='r')
    return f
extmethods=['HomoML','RepDiagPopulation','RepDiagFinite300']
extcols=[HOMO,POP,FIN];extmarks=['o','s','^'];extnames=['Homo','Pop-diag','Fin-300']
extleg=list(zip(extnames,extcols,extmarks))
external=['TwrBsMyt','TwrBsMxt','TwrBsMzt']
scenarios=['ONSHORE','OFFSHORE']
@plot('15')
def external_load():
    d=take(read('External/Paired_Effects_All.csv'),Family='CoverageVsReplication',Endpoint='LogRMSE')
    assert len(d)==72
    f=Figure('15',636)
    lims=[(-1.5,36),(-7,24),(-32,27),(-20,25),(-14,14),(-5,35)]
    ticks=[[0,10,20,30],[-5,0,5,10,15,20],[-30,-20,-10,0,10,20],[-20,-10,0,10,20],[-10,-5,0,5,10],[0,10,20,30]]
    for i,(scn,t) in enumerate(itertools.product(scenarios,external)):
        x=66+333*(i%3);y=40+314*(i//3)
        a=Ax(f,'abcdef'[i],(x,y,254,216),(-.49,3.49),lims[i],seq(4),ticks[i],BUD,'Reduction in logRMSE (%)',xtxt=['72/P1','72/P2','108/P1','108/P2'],yoff=52,sx=15.6,sxlab=17.1,sylab=17.3,yzero=True)
        for j,(bu,q) in enumerate(bud_pr):
            for k,m in enumerate(extmethods):
                o=one(d,Scenario=scn,Target=t,Partition=q,Budget=bu,Method=m)
                a.vci(j+.205*(k-1),100*o.Gain,100*o.CI_Low,100*o.CI_High,extcols[k],extmarks[k],4.2,3.8,1.85)
        place_legend(a,extleg,s=15.5,dx=15)
    return f


@plot('S1')
def support():
    z=take(ref(file='ConditionPairedEffects'),Method=methodsGP[0]).copy()
    z['Distance']=z.CommonNearestNormalizedDistance_Coverage-z.CommonNearestNormalizedDistance_Replication
    d=z.groupby(['Partition','Target','Budget','DLC','ConditionID'])[['Distance','DeltaMSE']].mean().reset_index()
    f=Figure('S1',686,mm=160)
    yl=[(-.31,.11),(-.50,.26),(-.33,.83),(-.55,.55)]
    yt=[[-.3,-.2,-.1,0,.1],[-.4,-.2,0,.2],[-.2,0,.2,.4,.6,.8],[-.5,-.25,0,.25,.5]]
    for i,(t,bu) in enumerate(settings):
        a=Ax(f,'abcd'[i],(86+494*(i%2),40+341*(i//2),395,241),(-.82,.055),yl[i],[-.8,-.6,-.4,-.2,0],yt[i],'Δscaled distance','ΔlogMSE (decades²)',yoff=62,xzero=True,yzero=True)
        v=take(d,Target=t,Budget=bu)
        assert len(v)==112
        for k in range(5):
            for r in take(v,DLC=dl[k]).itertuples():
                f.dot(*a.xy(r.Distance,r.DeltaMSE),pale(DLC[k],.1),DLCM[k],3.1,False)
        place_legend(a,dlleg)
    return f
@plot('S2')
def normalisation():
    d=read('SpectrumDetails/ModelMetrics.csv')
    p=take(read('SpectrumDetails/PairedEffects_Summary.csv'),BaseModel='A1')
    f=Figure('S2',856,mm=160)
    sc=[SPECTRUM,LOCAL];lab=['Peak','RMS']
    for u,t in enumerate(tgt):
        ax=Ax(f,'ab'[u],(81+495*u,41,395,222),(-.23,3.23),(0,.33 if not u else .25),seq(4),np.arange(0,.32 if not u else .251,.05),None,LR,xtxt=alab,yoff=60,sylab=17.5,gy=False)
        for j,scale in enumerate(scales):
            for i in range(2):
                ys=parts4(take(d,Target=t,Partition=i+1,Stratum='All',Scale=scale),amods)
                ax.trace(seq(4),ys,sc[j],2.35,DASH if i else None,pm[i],5 if not i else 3.65,i==0)
        ax.legend([(lab[j]+' '+pa[l],sc[j],pm[l],DASH if l else (),not l)for j in range(2) for l in range(2)],'tr',cols=2,s=16,dy=1)
    ax=Ax(f,'c',(81,380,380,389),(-.51,3.51),(45,81),range(4),np.arange(45,81,5),None,'Reduction in logRMSE (%)',xtxt=['Bend. P1','Bend. P2','Tors. P1','Tors. P2'],yoff=51)
    pairs=list(itertools.product(tgt,[1,2]));order=list(itertools.product(scales,amods[2:]))
    for i,(t,q) in enumerate(pairs):
        for k,(scale,method) in enumerate(order):
            r=one(p,Target=t,Partition=q,Stratum='All',Scale=scale,NewModel=method)
            ax.vci(i+(k-1.5)*.175,r.RelativeGain*100,r.GainLow95*100,r.GainHigh95*100,sc[k//2],['o','d'][k%2],4,4,1.9,k%2==0)
    ax.legend([(lab[k//2]+' '+str(3+2*(k%2)),sc[k//2],['o','d'][k%2],None,k%2==0)for k in range(4)],'br',dx=0,s=16.5)
    xx=617;yy=380;ww=364;hh=394
    f.panel('d',xx-18,yy-23)
    out=[]
    for i,(t,name,q) in enumerate(itertools.product(tgt,dl,[1,2])):
        out.append([100*one(p,Target=t,Partition=q,StratumValue=name,Scale=s,NewModel=mod).RelativeGain for s,mod in order])
        f.text(xx-8,yy+hh*(i+.5)/20,['Bend.','Tors.'][i//10]+'  '+dlab[dl.index(name)]+'  P'+str(q),15.8,a='r')
    heat(f,xx,yy,ww,hh,np.array(out),shade,15.9,emphasis=lambda x,y,z:z<0)
    f.line(xx,yy+hh/2,xx+ww,yy+hh/2,INK,1.7)
    for k in range(4):f.text(xx+(k+.5)*ww/4,yy+hh+16,lab[k//2]+' '+str(3+2*(k%2)),16.4)
    f.text(424,820,'Reduction relative to A1 (%)',17,a='r')
    keybar(f,450,815,337,11,lambda z:diverge(1.25*z-.25),[0,.2,.6,1],['−25','0','50','100'])
    return f
@plot('S3')
def pairing():
    data=[take(ref(n),Scope='All',Method=methodsGP[0]) for n in ['Original','CommonAnchor']]
    f=Figure('S3',630,mm=160)
    for i,(t,bu) in enumerate(settings):
        a=Ax(f,'abcd'[i],(79+497*(i%2),42+313*(i//2),399,224),(-.45,1.45),(-.58,.091) if i<2 else (-1.26,.21),[0,1],np.arange(-.5,.01,.1) if i<2 else np.arange(-1.2,.201,.2),None,'ΔlogRMSE (decades)',xtxt=partlabels,yoff=60,yzero=True)
        for q in [0,1]:
            lines=[take(v,Target=t,Budget=bu,Partition=q+1).sort_values('Repetition')for v in data]
            assert (lines[0].Repetition.values==lines[1].Repetition.values).all()
            x=[q-.235,q+.235]
            A,B=[df.DeltaRMSE.to_numpy()for df in lines]
            for u,v in zip(A,B):a.line(x[0],u,x[1],v,'#BDCAD0',1.25)
            for r,m in enumerate([A,B]):
                for y in m:f.dot(*a.xy(x[r],y),[PLAIN,MATCH][r],['o','s'][r],3.25)
            a.trace(x,[A.mean(),B.mean()],INK,2.75,mark='d',r=5.5)
        place_legend(a,[('Unmatched',PLAIN,'o'),('Matched at 2 m/s',MATCH,'s'),('Mean',INK,'d',())],dx=4)
    return f


@plot('S4')
def loadcases():
    z=[take(representation(i,'DLCContributionSummary'),Scale='Damage',Method=methodsGP[0])for i in [0,1]]
    f=Figure('S4',852,mm=160)
    order=[(q,bu)for bu,q in bud_pr]
    for j,t in enumerate(tgt):
        y=42+395*j
        for i in [0,1]:
            x=76+358*i;ww=294;hh=284
            f.panel('abde'[2*j+i],x-18,y-23)
            mat=np.array([[100*one(z[i],Target=t,Partition=q,Budget=bu,DLC=load)[prefix+'SignedShareOfMeanReduction']for q,bu in order] for prefix in ['MSE','WAPE']for load in dl])
            assert np.allclose(mat.reshape(2,5,4).sum(axis=1),100) and abs(mat).max()<150
            heat(f,x,y,ww,hh,mat,lambda v:diverge(math.asinh(v/10)/math.asinh(15)),15.9)
            f.line(x,y+.5*hh,x+ww,y+.5*hh,INK,1.6)
            for k in range(10):f.text(x-6,y+hh*(k+.5)/10,dlab[k%5],16,a='r')
            for k in [0,1]:f.text(x-51,y+hh*(.25+.5*k),['logMSE','WAPE'][k],16.9,c=[LOG,WAPE][k],rot=-90)
            for k,(q,bu) in enumerate(order):f.text(x+ww*(k+.5)/4,y+hh+17,f'{bu}/P{q}',15.8)
            f.text(x+ww*.5,y+hh+41,BUD,17.5)
        a=Ax(f,'cf'[j],(788,y,197,284),(0,128),(-.5,4.5),[0,50,100],[4,3,2,1,0],'Damage share (%)',None,ytxt=dlab,gy=False,gx=False)
        for k,case in enumerate(dl):
            q=take(z[0],Target=t,DLC=case).DamageShare
            assert max(q)-min(q)<1e-10
            v=q.iloc[0]*100
            x=a.X(v)
            f.rect(a.x,a.Y(4-k)-13,x-a.x,26,DLC[k])
            f.text(x+5,a.Y(4-k),f'{v:.4f}',16.2,a='l')
    ticks=[-150,-100,-10,0,10,100,150]
    keybar(f,77,803,860,13,lambda r:diverge(2*r-1),[.5+.5*math.asinh(v/10)/math.asinh(15)for v in ticks],[fmt(v)for v in ticks],'Contribution to the mean error reduction (%)')
    return f
@plot('S5')
def rankgain():
    z=[take(representation(i,'PairedContrasts'),Scope='ArchiveCase',Scale='Damage',Method=methodsGP[0])for i in [0,1]]
    f=Figure('S5',655,mm=160)
    lg=[('Unmatched',PLAIN,'o',DASH),('Matched at 2 m/s',MATCH,'s',())]
    for i in range(4):
        j,k=divmod(i,2);t=tgt[j]
        a=Ax(f,'abcd'[i],(72+498*k,42+321*j,408,218),(-.2,3.2),(-.06,3.35) if i!=3 else (-.035,1.35),range(4),np.arange(0,3.1,.5) if i!=3 else np.arange(0,1.21,.2),BUD,['Gain in recall (pp)','Reduction in regret (pp)'][k],xtxt=blab,yoff=52,yzero=True)
        for m in (0,1):
            yy=[]
            for bu,q in bud_pr:
                v=take(z[m],Target=t,Budget=bu,Partition=q)
                assert len(v)==(20 if bu==72 else 10)
                yy.append(100*(v.CaseTopKRecallDeltaCovMinusRep.mean() if not k else -v.CaseTop1RegretDeltaCovMinusRep.mean()))
            a.trace(seq(4),yy,lg[m][1],2.4,lg[m][3],lg[m][2],4.75)
        place_legend(a,lg)
    return f
@plot('S6')
def comparisons():
    top=take(read('RepresentationDetails/EnvironmentalRepresentations/EndpointMetrics.csv'),Scope='ArchiveCase',Scale='Damage')
    fixed=read('RepresentationDetails/ConstantRanking/Summary.csv')
    f=Figure('S6',666,mm=160)
    methods=methodsGP[:2]+['Rank1GP']
    colors=[INDEP,SHARED,'#89458C'];shapes=['o','s','^']
    ranges=[((.316,.368),(.29,.92)),((97.34,98.70),(-.055,1.04)),((.172,.184),(.15,.23)),((96,100),(-.013,.255))]
    ticks=[(np.arange(.32,.366,.01),np.arange(.3,.91,.1)),(np.arange(97.4,98.61,.2),np.arange(0,1.01,.2)),(np.arange(.172,.1841,.002),np.arange(.15,.231,.02)),(np.arange(96,100.1,1),np.arange(0,.251,.05))]
    for i in range(4):
        j,k=divmod(i,2);t=tgt[j]
        a=Ax(f,'abcd'[i],(75+494*k,44+j*327,404,234),*ranges[i],*ticks[i],LR if not k else 'Recall (%)','WAPE' if not k else 'Top-rank regret (%)',yoff=57)
        for m,key in enumerate(methods):
            for q,label in enumerate(['Partition1','Partition2','Partition3']):
                d=one(top,Target=t,Method=key,PartitionLabel=label)
                x,y=(d.LogRMSE,d.WAPE) if not k else (100*d.CaseTopKRecall,100*d.CaseTop1Regret)
                if k and m>0:
                    refv=one(fixed,Target=t,PartitionLabel=label)
                    assert np.allclose([x,y],[100*refv.TopKRecall,100*refv.Top1Regret])
                    if m==1 and q==0:f.dot(*a.xy(x,y),INK,'+',7.6,sw=2.8)
                    continue
                X,Y=a.xy(x,y)
                f.dot(X,Y,colors[m],shapes[m],5)
                dx,dy=9,-6
                if (i,m,q) in [(0,2,0),(0,0,0),(2,0,1),(2,1,1)]:dx=-9 if i==0 and (m==2 or q==0) else 8;dy=-10 if m==2 else 8
                if (i,m,q)==(2,0,2):dx=-9;dy=-8
                if (i,m,q)==(0,2,1):dy=-10
                if (i,m,q)==(2,1,0):dy=-9
                if (i,m,q)==(2,1,1):dx=0;dy=-15
                f.text(X+dx,Y+dy,str(q+1),16.3,c=colors[m],a='r' if dx<0 else 'm' if dx==0 else 'l')
        if k:place_legend(a,[('Independent GP',INDEP,'o'),('Shared GPs and fixed ranking',INK,'+')],s=16.1,dx=14)
        else:place_legend(a,[('Independent GP',INDEP,'o'),('Shared GP',SHARED,'s'),('Rank-one GP',colors[2],'^')],s=16.2,dx=6)
    return f


def cross_band(f,X,L1,U1,L2,U2):

    top=[];bottom=[]
    def commit():
        if top:
            f.poly(top+list(reversed(bottom)),'#D0C8D9',role='overlapping interquartile bands')
            top.clear();bottom.clear()
    for i,x0 in enumerate(X[:-1]):
        x1=X[i+1]
        v0=np.array([L1[i],U1[i],L2[i],U2[i]])
        v1=np.array([L1[i+1],U1[i+1],L2[i+1],U2[i+1]])
        cuts=[0.,1.]
        for a,b in [(0,2),(1,3),(0,3),(2,1)]:
            v=v0[a]-v0[b];w=v1[a]-v1[b]
            if v*w<0:cuts.append(v/(v-w))
        cuts=sorted(set(cuts))
        for a,b in zip(cuts,cuts[1:]):
            s=v0+(v1-v0)*a;t=v0+(v1-v0)*b
            u=x0+(x1-x0)*a;v=x0+(x1-x0)*b
            lo=max(s[0],s[2]);hi=min(s[1],s[3])
            lo2=max(t[0],t[2]);hi2=min(t[1],t[3])
            if (hi-lo)+(hi2-lo2)>1e-6:
                if not top:top.append((u,lo));bottom.append((u,hi))
                top.append((v,lo2));bottom.append((v,hi2))
            else:commit()
    commit()
@plot('S7')
def tails():
    d=read('SpectrumDetails/TailConcentration/HistoryTailConcentration.csv')
    summary=read('SpectrumDetails/TailConcentration/CumulativeCurveSummary.csv')
    f=Figure('S7',853,mm=160)
    for i in range(6):
        j,u=divmod(i,2)
        x=71+497*u;y=41+j*282
        t=tgt[u]
        if j!=2:
            b=Ax(f,'abcdef'[i],(x,y,405,186),(-.50,4.50 if j==0 else 2.50),(0,105),seq(5 if not j else 3),range(0,101,20),'DLC' if not j else 'Largest cycles (% of count)','Share of the moment (%)',xtxt=dlab if j==0 else ['1','5','10'],yoff=52)
            for a,percent in enumerate([5]*5 if j==0 else [1,5,10]):
                z=take(d,LoadComponent=t,DLC=dl[a]) if j==0 else take(d,LoadComponent=t)
                for q,k in enumerate([3,5]):
                    val=z[f'Top{percent}Percent_J{k}']*100
                    b.box(a+(q-.5)*.31,val,[THREE,FIVE][q],21 if j==0 else 31,1.15)
            place_legend(b,[('Third moment',THREE,'bar'),('Fifth moment',FIVE,'bar')])
        else:
            b=Ax(f,'ef'[u],(x,y,405,186),(.1,100),(0,105),[.1,1,10,100],range(0,101,20),'Largest cycles (% of count)','Cumulative share (%)',logx=True,yoff=52)
            seqs=[]
            for q,k in enumerate([3,5]):
                z=take(summary,LoadComponent=t,Order=k,DLC='ALL')
                z=z.loc[z.EquivalentCycleFraction>=.001].sort_values('EquivalentCycleFraction')
                X=list(map(b.X,z.EquivalentCycleFraction*100))
                L=list(map(b.Y,z.Q75*100));U=list(map(b.Y,z.Q25*100))
                seqs.append((L,U,z))
                f.poly([*zip(X,L),*reversed(list(zip(X,U)))],pale([THREE,FIVE][q],.79),role='interquartile band')
            cross_band(f,X,*seqs[0][:2],*seqs[1][:2])
            for q,(L,U,z) in enumerate(seqs):
                b.trace(z.EquivalentCycleFraction*100,z.MedianFraction*100,[THREE,FIVE][q],2.45,DASH if q else None)
            xx=np.geomspace(.1,100,220);b.trace(xx,xx,GREY,2,DOT)
            place_legend(b,[('Third',THREE,None,()),('Fifth',FIVE,None,DASH),('Equal ranges',GREY,None,DOT)],s=16.6)
    return f
@plot('S8')
def anchors():
    v=read('AnchorInformation/FiniteArchiveVariance_Summary.csv')
    u=read('AnchorInformation/TrainingAnchorInformation_Summary.csv')
    z=take(read('AnchorInformation/TestGroupContributions_Summary.csv'),Method=methodsGP[0])
    f=Figure('S8',930,mm=160)
    cl=['#097465','#675285',TOR]
    lgs=['6.4 at 2 m/s','Other 6.4','Other DLCs']
    ls=[(),DASH,(8,3,2,3)]
    lnames=['U2, DLC64','Other DLC64','Other DLCs']
    for i in range(6):
        j,k=divmod(i,2)
        t=tgt[k]
        x=90+k*491;y=42+j*307
        if j==0:
            ax=Ax(f,'ab'[k],(x,y,397,202),(.8,6.2),(-.0025,.067) if not k else (-.001,.025),range(1,7),np.arange(0,.061,.01) if not k else np.arange(0,.021,.005),'Realizations per condition','MSE of mean (decades²)',yoff=68)
            for m,g in enumerate(lnames):
                data=take(v,Target=t,ArchiveGroup=g).sort_values('Realizations')
                ax.trace(data.Realizations,data.MeanVariance,cl[m],2.3,ls[m],pm[m],4.5,True)
            place_legend(ax,[(lgs[m],cl[m],pm[m],ls[m],True)for m in range(3)],s=16.0,dx=12)
        elif j==1:
            mult=1e3
            ax=Ax(f,'cd'[k],(x,y,397,202),(-.5,3.5),(-.06,1.13) if not k else (-.95,16.4),range(4),np.arange(0,1.05,.2) if not k else range(0,17,4),'Simulations / design',['MSE (10',power(-3),' decades²)'],xtxt=['72 / C','72 / R','108 / C','108 / R'],yoff=57)
            for a,(bu,arm) in enumerate(itertools.product(bud,['Coverage','Replication'])):
                r=one(u,Target=t,Budget=bu,Arm=arm)
                ax.bar(a,r.ActualMeanMSE*mult,.51,[COVER,REPL][a%2])
                ax.vci(a,r.ExpectedMeanMSE*mult,r.ActualQ25*mult,r.ActualQ75*mult,INK,'d',4.8,5,1.9,True)
            place_legend(ax,[('Coverage',COVER,'bar'),('Replication',REPL,'bar'),('Expected',INK,'d',None,True)])
        else:
            ax=Ax(f,'ef'[k],(x,y,397,202),(-.5,3.5),(-.085,.009) if not k else (-.058,.014),seq(4),np.arange(-.08,.01,.02) if not k else np.arange(-.05,.011,.01),BUD,'ΔMSE contribution (decades²)',xtxt=blab,yoff=67,sylab=17.2,yzero=True)
            for a,(bu,q) in enumerate(bud_pr):
                for m,g in enumerate(lnames):
                    r=one(z,Target=t,Budget=bu,Partition=q,TestGroup=('Test ' if not m else '')+g)
                    ax.vci(a+.205*(m-1),r.MeanContribution,r.Q25,r.Q75,cl[m],pm[m],4.5,4,1.8)
            place_legend(ax,[(lgs[m],cl[m],pm[m])for m in range(3)])
    return f


@plot('S10')
def sensitivity():
    subdir='External/OptimizerSensitivity/External_Optimizer_Sensitivity_'
    s=read(subdir+'All_Data.csv')
    primary=read(subdir+'Primary_Data.csv')
    signage=read(subdir+'SignChange_Data.csv')
    assert len(s)==504 and int(s.SignChanged.sum())==42 and len(primary)==24
    assert np.all(s.SignChanged==(s.Gain_Primary*s.Gain_Sensitivity<0))
    f=Figure('S10',965,mm=160)
    cols=[LOG,'#946700',WAPE]
    mets=['LogRMSE','MeanLogRMSE','DELWAPE'];labels=['Record logRMSE','Mean logRMSE','WAPE']
    lgs=list(zip(labels,cols,['o','d','s']))
    families=['CoverageVsReplication','MethodVsHomo']

    for j,group in enumerate(families):
        v=take(s,Family=group)
        assert len(v)==[216,288][j] and v.SignChanged.sum()==[15,27][j]
        fam=['Design','Model'][j]
        ticks=[-30,-15,0,15,30,45]
        ax=Ax(f,'ab'[j],(78+498*j,41,402,223),(-36,50),(-36,50),ticks,ticks,fam+' gain, one start (%)',fam+' gain, three starts (%)',yoff=54,xzero=True,yzero=True,gy=False)
        ax.line(-34,-34,48,48,GREY,1.6,DASH)
        for i,k in enumerate(mets):
            z=take(v,Endpoint=k)
            for q in z.itertuples():f.dot(*ax.xy(q.Gain_Primary*100,q.Gain_Sensitivity*100),pale(cols[i],.13),lgs[i][2],3.05)
        for q in v[v.SignChanged].itertuples():f.dot(*ax.xy(q.Gain_Primary*100,q.Gain_Sensitivity*100),'#B42D32','o',4.8,'empty',1.5)
        place_legend(ax,lgs,s=15.8,dx=11)
    for j,group in enumerate(families):
        v=take(s,Family=group)
        count=[24,32][j]
        ax=Ax(f,'cd'[j],(78+498*j,352,402,169),(-.50,2.50),(0,12),seq(3),range(0,13,2),'Tower-base moment','Sign reversals (of '+str(count)+')',xtxt=[[var('M'),sub(c,'i')]for c in ['y','x','z']],yoff=49,gy=True)
        for u,m in enumerate(mets):
            for k,t in enumerate(external):
                z=take(v,Endpoint=m,Target=t)
                check=one(signage,Endpoint=m,Target=t)
                both=take(s,Endpoint=m,Target=t)
                assert len(z)==count and check.SignChanges==both.SignChanged.sum() and len(both)==check.Contrasts==56
                xx=k+(u-1)*.235
                val=int(z.SignChanged.sum())
                if val:ax.bar(xx,val,.201,cols[u])
                f.text(ax.X(xx),ax.Y(val)-12,str(val),17)
        place_legend(ax,[(nm,c,'bar')for nm,c in zip(labels,cols)],s=15.8,dx=11)
    for j,scn in enumerate(scenarios):
        y=650
        a=Ax(f,'ef'[j],(78+498*j,y,402,247),(-.5,3.5),(-1,36) if not j else (-20,24),seq(4),range(0,36,5) if not j else range(-20,21,10),BUD,'Reduction in logRMSE (%)',xtxt=blab,yoff=56,yzero=True)
        for u,(bu,q) in enumerate(bud_pr):
            for k,m in enumerate(extmethods):
                o=one(primary,Scenario=scn,Partition=q,Budget=bu,Method=m)
                c=extcols[k];xx=u+.295*(k-1)
                a.line(xx-.059,100*o.Gain_Primary,xx+.059,100*o.Gain_Sensitivity,c,1.7)
                for st,label in enumerate(['_Primary','_Sensitivity']):
                    a.vci(xx+(st-.5)*.118,100*o['Gain'+label],100*o['CI_Low'+label],100*o['CI_High'+label],c,extmarks[k],3.72,3.2,1.55,not st)
        place_legend(a,extleg,s=16.6)
        a.legend([('One start',INK,'o',None,True),('Three starts',INK,'o')],'ar',dy=-22)
    return f
@plot('S11')
def tail_controls():
    d=read('CycleContributions/Errors.csv')
    e=read('CycleContributions/WithheldSpeeds.csv')
    f=Figure('S11',935)
    for h,t in enumerate(tgt):
        x=80+499*h
        a=Ax(f,'ab'[h],(x,43,404,205),(-.53,6.53),(0,.19 if not h else .34),seq(7),[0,.05,.1,.15] if not h else [0,.1,.2,.3],None,LR,xtxt=['1%','5%','10%','All','99%','95%','90%'],yoff=55)
        for q in range(2):
            values=[one(d,Target=t,Partition=pa[q],Model=k).logRMSE for k in ['Upper01','Upper05','Upper10','C3','Rest99','Rest95','Rest90']]
            for j,v in enumerate(values):
                a.bar(j+(q-.5)*.32,v,.29,pc[q])
        a.legend([('P1',P1,'bar'),('P2',P2,'bar')],'ar')
        for start,stop,s in [(-.32,2.32,'Largest ranges'),(3.68,6.32,'Remaining ranges')]:
            f.line(a.X(start),a.b+31,a.X(stop),a.b+31,GREY,1.25)
            f.text(a.X((start+stop)/2),a.b+45,s,16.8)
    for h,t in enumerate(tgt):
        x=80+499*h
        choices=[('RD','RDUpper05'),('L2','L2Upper05'),('C3','Upper05')]
        a=Ax(f,'cd'[h],(x,359,404,208),(-.53,2.53),(0,.675),seq(3),np.arange(0,.65,.1),None,LR,xtxt=['RD','L2','C3'],yoff=55)
        for j,pair in enumerate(choices):
            for i,model in enumerate(pair):
                v=one(d,Target=t,Partition='Speed',Model=model).logRMSE
                a.bar(j+(i-.5)*.295,v,.275,[PLAIN,THREE][i])
        a.legend([('Full spectrum',PLAIN,'bar'),('Upper 5%',THREE,'bar')],'ar')
    for h,t in enumerate(tgt):
        x=80+499*h
        a=Ax(f,'ef'[h],(x,656,404,218),(1.5,24.7),(.01,3.3),list(range(2,25,2)),[.01,.03,.1,.3,1,3],'Withheld wind speed (m/s)',LR,yoff=55,logy=True)
        for model,col,mark,dash in [('L2',INDEP,'o',None),('C3',FIVE,'d',DASH)]:
            v=take(e,Target=t,Model=model).sort_values('WindSpeed')
            a.trace(v.WindSpeed.to_numpy(),v.logRMSE.to_numpy(),col,2.1,dash,mark,4)
        a.legend([('L2',INDEP,'o',(),False),('C3',FIVE,'d',DASH,False)],'tr')
    return f

@plot('S12')
def share_calibration():
    slopes=read('CycleContributions/ShareCoefficients.csv')
    comp=read('CycleContributions/ShareContrasts.csv')
    f=Figure('S12',905)
    for h,t in enumerate(tgt):
        yr,yt=((-2.3,8.5),[-2,0,2,4,6,8]) if h==0 else ((-3.65,3.8),[-3,-2,-1,0,1,2,3])
        a=Ax(f,'ab'[h],(94+500*h,39,391,204),(-.57,1.57),yr,[0,1],yt,None,'Fitted slope on log share',xtxt=['RDH','R3H'],yzero=True,yoff=54)
        for j,m in enumerate(['RDShare','R3Share']):
            for q in range(2):
                x=j+(q-.5)*.364
                vals=take(slopes,Partition=pa[q],Target=t,Model=m).SlopeShare.to_numpy()
                for k,v in enumerate(np.sort(vals)):
                    jx=((k*.61803398875)%1-.5)*.183
                    f.dot(*a.xy(x-.078+jx,v),pale(pc[q],.36),pm[q],1.48)
                a.box(x+.091,vals,pc[q],18,1.8,pm[q])
        a.legend([('P1',P1,'o'),('P2',P2,'s')],'ar')
    for row,metric in enumerate(['logRMSE','WAPE']):
        for h,t in enumerate(tgt):
            if not row:
                bounds=((-0.051,.145),[-.04,0,.04,.08,.12]) if not h else ((-.065,.046),[-.06,-.04,-.02,0,.02,.04])
            else:
                bounds=((-0.066,.115),[-.05,0,.05,.1]) if not h else ((-.023,.032),[-.02,-.01,0,.01,.02,.03])
            a=Ax(f,'cdef'[h+2*row],(94+500*h,316+306*row,391,207),bounds[0],(-.59,2.59),bounds[1],[2,1,0],
                 'Change in logRMSE (decades)' if not row else 'Change in WAPE',None,
                 ytxt=['P1','P2','Speed'],gx=True,gy=False,xzero=True)
            for q,p in enumerate(['P1','P2','Speed']):
                for j,r in enumerate(['R3','R35']):
                    vals=one(comp,Partition=p,Target=t,Metric=metric,Model='R3Share',Reference=r)
                    a.hci(vals.Difference,2-q+(.5-j)*.32,vals.Lower,vals.Upper,[THREE,FIVE][j],['o','^'][j],4.8,4,1.9)
            a.legend([('R3H minus R3',THREE,'o'),('R3H minus R35',FIVE,'^')],'ar')
    return f

@plot('S13')
def range_sensitivity():
    points=read('RangeSensitivity/RangePredictions.csv')
    f=Figure('S13',905)
    for h,t in enumerate(tgt):
        z=take(points,Target=t)
        models=['L1','L2','Q','C2','C1','C3']
        x=85+500*h
        a=Ax(f,'ab'[h],(x,38,391,211),(-.54,5.54),(-32,13),seq(6),[-30,-20,-10,0,10],
             None,'Slope on log range',xtxt=models,yzero=True,yoff=53)
        for i,m in enumerate(models):
            row=take(z,Model=m)
            for j,v in enumerate([row.WindSpeed==2,row.WindSpeed>2]):
                vec=row.loc[v,'Slope'].to_numpy()
                a.vci(i+(j-.5)*.30,np.median(vec),vec.min(),vec.max(),[NEG,POS][j],['^','o'][j],4.4,5.6,1.9)
        a.legend([('2 m/s',NEG,'^'),('4 to 24 m/s',POS,'o')],'ar')
    for h,t in enumerate(tgt):
        x=85+500*h
        z=take(points,Target=t,WindSpeed=2).copy()
        z['Error']=z.PredLogDamage-z.LogDamage
        z['Absolute']=(10**z.PredLogDamage-10**z.LogDamage).abs()
        z['Squared']=z.Error**2
        c=take(z,Model='C3')
        lim=((-9,10.4),(-4,11),[-8,-4,0,4,8],[-3,0,3,6,9]) if not h else ((-10.5,3.5),(-.53,6),[-10,-8,-6,-4,-2,0,2],[0,1,2,3,4,5,6])
        a=Ax(f,'cd'[h],(x,317,391,219),*lim,'Slope on log range','Log error (decades)',xzero=True,yzero=True,yoff=53)
        for j,sel in enumerate([c.Extension<=0,c.Extension>0]):
            for row in c.loc[sel].itertuples():
                f.dot(*a.xy(row.Slope,row.Error),pale([POS,NEG][j],[.34,.10][j]),['o','^'][j],2.25 if not j else 3.05)
        a.legend([('No increase',POS,'o'),('Increase below minimum',NEG,'^')],'ar')
    for h,t in enumerate(tgt):
        x=85+500*h
        z=take(points,Target=t,WindSpeed=2).copy()
        z['Error']=z.PredLogDamage-z.LogDamage
        z['Absolute']=(10**z.PredLogDamage-10**z.LogDamage).abs()
        z['Squared']=z.Error**2
        a=Ax(f,'ef'[h],(x,629,391,214),(-.51,2.51),(0,105),[0,1,2],[0,20,40,60,80,100],
             None,'Share at negative slopes (%)',xtxt=['Responses','Squared log error','Absolute error'],yoff=54)
        for j,m in enumerate(['C1','C3']):
            d=take(z,Model=m)
            s=d[d.Slope<0]
            for k,v in enumerate([len(s)/len(d),s.Squared.sum()/d.Squared.sum(),s.Absolute.sum()/d.Absolute.sum()]):
                a.bar(k+(j-.5)*.30,100*v,.265,[PLAIN,FIVE][j])
        a.legend([('C1',PLAIN,'bar'),('C3',FIVE,'bar')],'ar')
    return f


@plot('S14')
def condition_errors():
    d=read('Validation/condition_components.csv')
    ci=read('Validation/shift_intervals.csv')
    sums=read('Validation/conditional_ranking.csv')
    f=Figure('S14',920)
    for j,t in enumerate(tgt):
        x=91+500*j
        rows=take(d,component=t)
        top=[.062,.024][j]
        ticks=np.arange(0,top+.0001,[.01,.004][j])
        ax=Ax(f,'ab'[j],(x,39,388,207),(-.55,3.55),(0,top),seq(4),ticks,None,
              ['logMSE (decades',power(2),')'],xtxt=['P1','P2','P3','Within'],yoff=66)
        for k in range(4):
            ss=take(rows,partition='Partition'+str(min(k+1,3)))
            assert len(ss)==56
            what='mean' if k<3 else 'scatter'
            c=ss[what+'_common_MSE'].mean()
            b=ss[what+'_profile_MSE'].mean()
            src=one(sums,component=t,partition='Partition'+str(min(k+1,3)),model='LowRankGP')
            assert np.isclose(c+b,(src.six_mean_MSE if k<3 else src.within_condition_MSE),rtol=1e-10,atol=1e-13)
            ax.bar(k,c,.56,AMP)
            ax.bar(k,c+b,.56,PROF,base=c)
        ax.legend([('Common shift',AMP,'bar'),('Profile',PROF,'bar')],'ar')
    for j,t in enumerate(tgt):
        x=91+500*j
        y=[(92,100.2),(96,100.1)][j]
        ax=Ax(f,'cd'[j],(x,325,388,208),(-.54,2.54),y,seq(3),list(range(92 if not j else 96,101,2 if not j else 1)),None,
              'Common share (%)',xtxt=pa,yoff=58)
        leg=[('All runs',PLAIN,'o'),('Means',AMP,'s'),('Within',COVER,'^')]
        for i,scale in enumerate(['AllRuns','ConditionMean','Within']):
            for k in range(3):
                c=one(ci,component=t,scale=scale,partition='Partition'+str(k+1))
                ax.vci(k+(i-1)*.235,100*c.share,100*c.p025,100*c.p975,leg[i][1],leg[i][2],4.8,5.0,1.95)
        ax.legend(leg,'ar')
    for j,t in enumerate(tgt):
        x=91+500*j
        rows=take(d,component=t)
        ticks=[.001,.01,.1,1]
        ax=Ax(f,'ef'[j],(x,617,388,233),(.00048,1.24),(.00048,1.24),ticks,ticks,
              'Absolute common shift (decades)','Profile RMSE (decades)',logx=True,logy=True,
              xtxt=[powers10(y)for y in ticks],ytxt=[powers10(y)for y in ticks],yoff=62,gx=True,xoff=44)
        ax.line(.00048,.00048,1.24,1.24,GREY,1.4,DASH)
        for k in range(3):
            subrows=take(rows,partition='Partition'+str(k+1))
            for a in subrows.itertuples():
                f.dot(*ax.xy(abs(a.mean_shift),a.mean_profile_MSE**.5),pc[k],pm[k],3.05,True,1.35)
        ax.legend([(lab,co,m,None,True)for lab,co,m in zip(pa,pc,pm)]+[('Equality',GREY,'',DASH)],'ar')
    return f

@plot('S15')
def moment_pair():
    d=read('Validation/moment_contrasts.csv')
    partitions=['P1','P2','Speed','Source17']
    label=['P1','P2','Speed','Group']
    f=Figure('S15',631)
    for q,metric in enumerate(['logRMSE','WAPE']):
        for j,t in enumerate(tgt):
            x=95+498*j
            offset=37+311*q
            bounds,ticks=([(-.095,.026),[-.08,-.06,-.04,-.02,0,.02]] if not q else [(-.119,.064),[-.10,-.05,0,.05]])
            ax=Ax(f,'abcd'[2*q+j],(x,offset,377,216),bounds,(-.5,3.5),ticks,seq(4),
                  'Change in logRMSE (decades)' if not q else 'Change in WAPE',None,
                  ytxt=label[::-1],xzero=True,gy=False,gx=True)
            for k,part in enumerate(partitions):
                for i,(m,b) in enumerate([('R35','R5'),('R35H','R3H')]):
                    z=one(d,component=t,validation=part,model=m,versus=b,loss=metric)
                    ax.hci(z.change,3-k+(.5-i)*.333,z.p025,z.p975,[THREE,FIVE][i],['o','^'][i],4.8,4.4,1.9)
            ax.legend([('R35 minus R5',THREE,'o'),('R35H minus R3H',FIVE,'^')],'ar')
    return f

@plot('S16')
def held_out_groups():
    d=take(read('Validation/block_results.csv'),scope='All47')
    distance=read('Validation/training_support.csv')
    order=[('archive',1),('archive',2),('group',1),('group',2),('loo',3)]
    label=['P1','P2','G1','G2','LOO']
    f=Figure('S16',945)
    for i,metric in enumerate(['logRMSE','WAPE']):
        for j,t in enumerate(tgt):
            x=85+500*j
            lim=(-.137,.138) if not i else (-.365,.105)
            ticks=[-.1,-.05,0,.05,.1] if not i else [-.3,-.2,-.1,0,.1]
            ax=Ax(f,'abcd'[i*2+j],(x,38+325*i,392,226),lim,(-.49,4.49),ticks,seq(5),
                  'Change in logRMSE (decades)' if not i else 'Change in WAPE',
                  None,ytxt=label[::-1],xzero=True,gy=False,gx=True)
            for k,(design,part) in enumerate(order):
                for h,b in enumerate([72,108]):
                    z=one(d,design=design,partition=part,component=t,budget=b,metric=metric)
                    ax.hci(z.delta,4-k+(.5-h)*.327,z.p025,z.p975,[LOG,PROF][h],['o','^'][h],4.55,4.05,1.95)
            ax.legend([('72 runs',LOG,'o'),('108 runs',PROF,'^')],'ar')
    design_names=['Conditions','Fivefold groups','One group out']
    for j in [0,1]:
        k='same_DLC_speed' if not j else 'nearest_speed'
        dsub=take(distance,dlc='DLC12')
        vmax=max(dsub[k])*(100 if not j else 1)
        ceiling=100 if not j else math.ceil(2.18*vmax)/2
        ax=Ax(f,'ef'[j],(85+500*j,688,392,195),(-.5,2.5),(0,ceiling),seq(3),
              list(range(0,101,20)) if not j else list(np.arange(0,ceiling+.01,.5)),
              None,'Speed match (%)' if not j else 'Nearest speed gap (m/s)',xtxt=design_names,yoff=58)
        for i,design in enumerate(['archive','group','loo']):
            for h,arm in enumerate(['Coverage','Replication']):
                z=one(dsub,design=design,arm=arm)[k]*(100 if not j else 1)
                ax.bar(i+(h-.5)*.305,z,.27,[COVER,REPL][h])
                if not z: f.text(ax.X(i+(h-.5)*.305),ax.Y(0)-12,'0',16,k='b',c=[COVER,REPL][h])
        ax.legend([('Coverage',COVER,'bar'),('Replication',REPL,'bar')],'ar')
    return f

@plot('S17')
def slopes_and_family_weights():
    base=read('Validation/moment_benchmarks.csv')
    fam=read('Validation/family_weighting.csv')
    order=['P1','P2','Speed','Source17']
    f=Figure('S17',922)
    for i in range(3):
        for j,t in enumerate(tgt):
            if i==0:
                lim=(-.128,.052) if j==0 else (-.082,.052)
                ticks=[-.12,-.08,-.04,0,.04] if j==0 else [-.08,-.04,0,.04]
            elif i==1:
                lim=(-.26,.122) if j==0 else (-.19,.064)
                ticks=[-.2,-.1,0,.1] if j==0 else [-.15,-.1,-.05,0,.05]
            else:
                lim=(-.202,.091) if j==0 else (-.061,.027)
                ticks=[-.2,-.15,-.1,-.05,0,.05] if j==0 else [-.06,-.04,-.02,0,.02]
            ax=Ax(f,'abcdef'[2*i+j],(90+495*j,38+306*i,390,210),lim,(-.49,3.49),ticks,seq(4),
                  'Change in logRMSE (decades)' if i==0 else 'Change in WAPE',None,
                  ytxt=['Group','Speed','P2','P1'],gx=True,gy=False,xzero=True)
            for k,part in enumerate(order):
                for h in range(2):
                    if i<2:
                        z=one(base,component=t,validation=part,model='R35',versus=['R3','RD5'][h],
                              metric=['logRMSE','WAPE'][i])
                        mid,lo,hi=z.difference,z.lower,z.upper
                        col=[THREE,FIVE][h]
                    else:
                        z=one(fam,component=t,validation=part)
                        rule=['pooled','equal'][h]
                        mid,lo,hi=(z[rule+'_'+key] for key in ['change','lower','upper'])
                        col=[LOG,PROF][h]
                    assert lim[0]<=lo<=mid<=hi<=lim[1],(part,t,i,lo,mid,hi,lim)
                    ax.hci(mid,3-k+(.5-h)*.342,lo,hi,col,['o','^'][h],4.7,4.55,1.95)
            ax.legend([('R35 minus R3',THREE,'o'),('R35 minus RD5',FIVE,'^')] if i<2 else
                      [('Pooled',LOG,'o'),('Equal family weights',PROF,'^')],'ar')
    return f


@plot('S18')
def magnitude_at_leader():
    data=read('Validation/leading_conditions.csv')
    f=Figure('S18',686)
    for j,t in enumerate(tgt):
        ax=Ax(f,'ab'[j],(102+493*j,38,377,242),(.215,4.65),(-.5,2.5),
              [.25,.5,1,2,4],seq(3),'Predicted / calculated damage',None,logx=True,ytxt=pa[::-1])
        for x in [.5,1,2]:
            ax.line(x,-.5,x,2.5,GREY,1.3,None if x==1 else (5,3))
        for k in range(3):
            d=take(data,component=t,partition='Partition'+str(k+1)).sort_values('ratio')
            assert len(d)==56
            used=[]
            for ratio in d.ratio.to_numpy():
                x=ax.X(ratio)
                assert ax.x<x<ax.r
                neighbors=[(v,math.sqrt(6.02**2-(x-u)**2)) for u,v in used if abs(x-u)<6.02]
                options=[0.]+[v+sign*dy for v,dy in neighbors for sign in (1,-1)]
                offset=min((y for y in options if all(abs(y-v)>=dy-1.e-9 for v,dy in neighbors)),key=abs)
                used.append((x,offset))
                f.dot(x,ax.Y(2-k)+offset,pc[k],pm[k],2.52,open=bool(.5<=ratio<=2),sw=1.03)
            assert max(abs(z[1]) for z in used)<=36,(j,k,max(abs(z[1]) for z in used))
        ax.legend([('Equality',GREY,'',(40,1)),('Factor of two',GREY,'',(5,3))],'ar')
    for j,t in enumerate(tgt):
        lim=(-.565,.676) if not j else (-.45,.45)
        ticks=[-.4,-.2,0,.2,.4,.6] if not j else [-.4,-.2,0,.2,.4]
        ax=Ax(f,'cd'[j],(102+493*j,378,377,242),lim,lim,ticks,ticks,
              'Common shift (decades)','Log error at leader (decades)',gx=True,yoff=62)
        ax.line(*[lim[0]]*2,*[lim[1]]*2,GREY,1.5)
        for y in (-math.log10(2),math.log10(2)):
            ax.line(lim[0],y,lim[1],y,GREY,1.35,(5,3))
        for k in range(3):
            d=take(data,component=t,partition='Partition'+str(k+1))
            assert len(d)==56
            for z in d.itertuples():
                assert lim[0]<z.common_shift<lim[1] and lim[0]<z.log_ratio<lim[1]
                f.dot(*ax.xy(z.common_shift,z.log_ratio),pc[k],pm[k],3.85,open=z.outside_band==0,sw=1.25)
        ax.legend([(part,c,m) for part,c,m in zip(pa,pc,pm)],'ar')
    return f

@plot('17')
def fractions_for_damage():
    data=read('Additional/Retention/retention_by_spectrum.csv')
    f=Figure('17',352)
    for j,target in enumerate(tgt):
        z=take(data,Target=target,goal=.95)
        assert len(z)==2352
        ax=Ax(f,'ab'[j],(82+502*j,39,393,249),(0,40),(-1,102),[0,5,10,15,20,25,30,35,40],[0,20,40,60,80,100],
              'Retained cycle count (%)','Spectra meeting target (%)',yoff=56)
        ax.line(5,0,5,100,GREY,1.4,(4,4))
        for col,c,ls,m in [('f5',FIVE,DASH,'^'),('fD_2',LOG,(3,4),'s'),('f3',THREE,None,'o')]:
            x,y=ecdf(z[col].values*100)
            ax.trace(np.r_[0.,x,40.],np.r_[0.,y*100,100.],c,2.45,ls)
            f.dot(*ax.xy(5,100*(z[col]<=.05).mean()),c,m,4.5,False,1.6)
        ax.legend([('Fifth moment',FIVE,'^',DASH),('Peak / knee = 2',LOG,'s',(3,4)),('Third moment',THREE,'o',())],'br',cols=1,dy=-47,s=16.8)
    return f




@plot('S19')
def member_ratios():
    d=read('Additional/Mechanics/paired_torsion.csv')
    f=Figure('S19',361)
    x=d.X_c.values
    for j,field in enumerate(['CB_DB_c','TC_CB_c']):
        scale=[1,1000][j]
        y=d[field].values*scale
        limit=[.226,5.3][j]
        yt=[[-.2,-.1,0,.1,.2],[-4,-2,0,2,4]][j]
        ax=Ax(f,'ab'[j],(87+500*j,41,392,253),(-.33,.33),(-limit,limit),[-.3,-.2,-.1,0,.1,.2,.3],yt,
              'Centered log moment ratio', ['Centered log damage ratio','Centered log damage ratio (× 10³)'][j],xzero=True,yzero=True,yoff=58)
        for a,b in zip(x,y):f.dot(*ax.xy(a,b),'#B36943','o',1.36,False,.5)
        k=(x@y)/(x@x)
        ax.line(x.min(),x.min()*k,x.max(),x.max()*k,LOG,2.4)
        ax.legend([('Station–record pair','#B36943','o'),('Linear fit',LOG,None,())],'ar')
    return f

@plot('S20')
def paired_leaders():
    d=read('Additional/GP/Output/gp_pairs.csv')
    f=Figure('S20',667)
    for i in range(4):
        j=i%2
        z=take(d,Target=tgt[j],Budget=(72 if i<2 else 108)).pivot(index=['Part','Draw'],columns='Metric',values='Delta')
        assert len(z)==80
        ticks=[-4,-1,-.25,-.05,0,.05,.25]
        x=np.arcsinh(z.mean_WAPE.values/.05)
        y=np.rint(z.leader_severe_fraction.values*47)
        assert max(abs(y))<=11
        ax=Ax(f,'abcd'[i],(80+j*501,42+(i//2)*330,402,228),(-5.35,3.12),(-12,12),np.arcsinh(np.array(ticks)/.05),[-10,-5,0,5,10],
               'Change in WAPE for mean damage','Change in count (of 47)',xtxt=['−4','−1','−0.25','−0.05','0','0.05','0.25'],xzero=True,yzero=True,yoff=52)
        for a,b in zip(x,y):f.dot(*ax.xy(a,b),tc[j],tm[j],3.7,True,1.35)
        f.dot(*ax.xy(np.arcsinh(z.mean_WAPE.mean()/.05),y.mean()),INK,'s',4.4,False,1.2)
        ax.legend([('Paired draw',tc[j],tm[j],None,True),('Mean',INK,'s')],'ar')
    return f

if __name__=='__main__':
    for n in sys.argv[1:] or sorted(PLOTS,key=lambda a:(a.startswith('S'),int(a.lstrip('S')))):build(n)
