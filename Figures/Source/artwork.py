from pathlib import Path
import os,math,struct,sys,json,html,re,functools
import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import uharfbuzz as hb
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('FIGURE_DIR',str(ROOT/'Figures')))
OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'Data and Code'
FONTDIR=Path(os.environ.get('TIMES_FONT_DIR','C:/Windows/Fonts'))
fonts={}
for key,ending in [('r',''),('i','i'),('b','bd'),('bi','bi')]:
    path=FONTDIR/('times'+ending+'.ttf')
    pdfmetrics.registerFont(TTFont('Times'+key,str(path)))
    fonts[key]=hb.Font(hb.Face(path.read_bytes()))
def width(t,s=17,k='r'):
    return pdfmetrics.stringWidth(str(t),'Times'+k,s)
INK='#172F42'
GREY='#4F6275'
GRID='#D9E3EA'
FAINT='#EBF1F3'
WHITE='#FFFFFF'
BEND='#2066A4'
TOR='#CE632B'
COVER='#00796F'
REPL='#CE632B'
P1='#214A69'
P2='#84458D'
P3='#96700B'
LOG='#344D79'
WAPE='#AC4C22'
POS='#076477'
NEG='#B04722'
AMP='#2066A4'
PROF='#CE632B'
THREE='#00796F'
FIVE='#A33773'
MATCH=COVER
PLAIN='#61717F'
SPECTRUM='#136589'
DLC=[BEND,TOR,COVER,'#974573','#545E6C']
DLCM=['o','s','^','d','v']
INDEP='#2066A4'
SHARED='#00796F'
INTERP='#CE632B'
GLOBAL='#78439A'
LOCAL='#00796F'
HOMO='#424F5B'
POP='#2066A4'
FIN='#CE632B'
DASH=(8,5)
DOT=(2,4)
def mixed(a,b,alpha):
    l=[round((1-alpha)*int(a[i:i+2],16)+alpha*int(b[i:i+2],16)) for i in [1,3,5]]
    return '#%02X%02X%02X'%tuple(l)
def pale(c,w=.60):return mixed(c,WHITE,w)
def contrast(c):
    rgb=np.array([int(c[i:i+2],16)/255 for i in (1,3,5)])
    Y=float(np.dot(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722]))
    return WHITE if Y<.179 else '#0A1923' if Y>.215 else '#030C12'
def diverge(r):
    return mixed('#F8FAFB',POS if r>=0 else NEG,min(1,abs(float(r))))
def flatpath(P,closed=False):
    return [('M' if i==0 else 'L',*pt) for i,pt in enumerate(P)]+([('Z',)] if closed else [])
def circpath(x,y,r):
    a=r*.552284749831
    return [('M',x+r,y),('C',x+r,y+a,x+a,y+r,x,y+r),('C',x-a,y+r,x-r,y+a,x-r,y),('C',x-r,y-a,x-a,y-r,x,y-r),('C',x+a,y-r,x+r,y-a,x+r,y),('Z',)]
def rectpath(x,y,w,h):
    return [('M',x,y),('L',x+w,y),('L',x+w,y+h),('L',x,y+h),('Z',)]
def splitline(points,dash):
    if not dash:yield points;return
    idx=0;r=dash[0]
    track=[]
    for a,b in zip(points,points[1:]):
        x,y=a
        dx=b[0]-x;dy=b[1]-y;l=math.hypot(dx,dy)
        if l<=1e-10:continue
        dx/=l;dy/=l
        while l>1e-8:
            d=min(r,l)
            if not idx%2:
                if not track:track.append((x,y))
                track.append((x+dx*d,y+dy*d))
            l-=d;r-=d;x+=dx*d;y+=dy*d
            if r<1e-8:
                if track:yield track;track=[]
                idx=(idx+1)%len(dash);r=dash[idx]
    if track:yield track
class Pen:
    def __init__(self):self.path=[]
    def moveTo(self,p):self.path.append(('M',*p));self.xy=p
    def lineTo(self,p):self.path.append(('L',*p));self.xy=p
    def qCurveTo(self,c,p):
        x,y=self.xy
        self.path.append(('C',(x+2*c[0])/3,(y+2*c[1])/3,(p[0]+2*c[0])/3,(p[1]+2*c[1])/3,*p))
        self.xy=p
    def curveTo(self,a,b,p):self.path.append(('C',*a,*b,*p));self.xy=p
    def closePath(self):self.path.append(('Z',))
    def endPath(self):pass
@functools.lru_cache(None)
def glyph(k,ch):
    pen=Pen()
    f=fonts[k]
    g=f.get_nominal_glyph(ord(ch))
    if g is None:raise ValueError('Missing glyph '+repr(ch))
    f.draw_glyph_with_pen(g,pen)
    return pen.path,f.get_glyph_h_advance(g)/f.face.upem
def outline(t,s,k,x,y,angle):
    a=math.radians(angle)
    u,v=math.cos(a),math.sin(a)
    ratio=s/fonts[k].face.upem
    path=[]
    for ch in t:
        ops,step=glyph(k,ch)
        for op,*p in ops:
            dst=[op]
            for ex,ey in zip(p[::2],p[1::2]):dst.extend((x+(u*ex+v*ey)*ratio,y+(v*ex-u*ey)*ratio))
            path.append(tuple(dst))
        x+=u*s*step;y+=v*s*step
    return path
class EMF:
    K=24
    def __init__(self,W,H,mm):
        self.W=W;self.H=H;self.mm=mm
        self.records=[];self.handles={};self.pen=0;self.brush=0
        self.ext=(0,0,self.n(W)-1,self.n(H)-1)
        self.record(18,1)
        self.record(19,2)
        self.record(17,1)
    def n(self,x):return int(round(x*self.K))
    def record(self,kind,*vals,payload=b''):
        b=struct.pack('<'+'i'*len(vals),*vals)+payload
        assert not len(b)%4
        self.records.append(struct.pack('<II',kind,8+len(b))+b)
    def select(self,c,ispen,sw=0):
        if not c:i=-2147483648+(8 if ispen else 5)
        else:
            key=(c,ispen,self.n(sw))
            if key not in self.handles:
                i=len(self.handles)+1;self.handles[key]=i
                val=sum(int(c[j:j+2],16)<<(4*(j-1)) for j in (1,3,5))
                if ispen:
                    self.record(95,i,0,0,0,0,65536,max(1,self.n(sw)),0,val,0,0)
                else:self.record(39,i,0,val,0)
            i=self.handles[key]
        if ispen and self.pen!=i:self.record(37,i);self.pen=i
        if not ispen and self.brush!=i:self.record(37,i);self.brush=i
    def draw(self,path,fill,stroke,sw):
        if not path:return
        self.select(stroke,True,sw);self.select(fill,False)
        if len(path)==2 and path[1][0]=='L' and not fill:
            self.record(27,*map(self.n,path[0][1:]));self.record(54,*map(self.n,path[1][1:]));return
        self.record(59)
        i=0
        while i<len(path):
            op,*coords=path[i];i+=1
            if op=='M':self.record(27,*map(self.n,coords))
            elif op in ('C','L'):
                while i<len(path) and path[i][0]==op and len(coords)<12000:coords.extend(path[i][1:]);i+=1
                self.record(5 if op=='C' else 6,*self.ext,len(coords)//2,payload=struct.pack('<'+'i'*len(coords),*map(self.n,coords)))
            elif op=='Z':self.record(61)
        self.record(60)
        self.record(63 if stroke and fill else 62 if fill else 64,*self.ext)
    def end(self,filename):
        self.record(14,0,0,20)
        size=108+sum(map(len,self.records))
        x,y=self.n(self.W),self.n(self.H)
        xm=round(100*self.mm);ym=round(xm*y/x)
        head=struct.pack('<II4i4i4IHH3I4i3I2i',1,108,*self.ext,0,0,xm,ym,0x464d4520,0x10000,size,1+len(self.records),len(self.handles)+1,0,0,0,0,x*100,y*100,xm,ym,0,0,0,xm*1000,ym*1000)
        filename.write_bytes(head+b''.join(self.records))
def fmt(v):
    if abs(v)<1e-11:return '0'
    return ('%g'%v).replace('-','−')
def pack(t,s=17,k='r'):
    if isinstance(t,str) or not isinstance(t,(list,tuple)):return [(str(t),s,k,0)]
    return [(i,s,k,0) if isinstance(i,str) else (str(i[0]),s*(i[2] if len(i)>2 else 1),i[1],s*(i[3] if len(i)>3 else 0)) for i in t]
def power(t):return (str(t).replace('-','−'),'r',.74,-.38)
def sub(t,k='r'):return(str(t),k,.76,.20)
def var(t):return(t,'i')
def measure(t,s=17,k='r'):return sum(width(a,b,c) for a,b,c,d in pack(t,s,k))
class Figure:
    def __init__(self,n,H,W=1000,mm=166):
        self.n=n;self.W=W;self.H=H;self.mm=mm;self.ops=[];self.g='';self.panel_log=[];self.labels=[];self.bound=[];self.src=[]
    def group(self,name):self.g=name
    def draw(self,p,f=None,c=None,sw=1.5,role='mark'):
        if not p:return
        if role=='line' and 1.55<=sw<=1.95:sw=1.8
        if role=='curve' and 2.1<=sw<=2.7:sw=2.4
        if role=='zero':sw=1.35
        if role=='cell':sw=1.1
        if role=='legend' and sw>=2:sw=2.2
        self.ops.append(['p',self.g,p,f,c,sw,role])
    def rect(self,x,y,w,h,fill=None,stroke=None,sw=1.4,role='bar'):
        self.draw(rectpath(x,y,w,h),fill,stroke,sw,role)
    def line(self,x,y,a,b,c=INK,sw=1.5,dash=None,role='line'):
        self.curve([(x,y),(a,b)],c,sw,dash,role)
    def curve(self,pts,c=INK,sw=2,dash=None,role='curve'):
        pts=list(pts)
        if len(pts)<2:return
        for part in splitline(pts,dash):self.draw(flatpath(part),None,c,sw,role)
    def poly(self,pts,f,c=None,sw=1.5,role='shape'):
        self.draw(flatpath(pts,True),f,c,sw,role)
    def dot(self,x,y,c,mark='o',r=4.2,open=False,sw=1.6,role='point'):
        if mark=='+':
            self.line(x-r,y,x+r,y,c,sw,role=role);self.line(x,y-r,x,y+r,c,sw,role=role);return
        if mark=='x':
            self.line(x-r,y-r,x+r,y+r,c,sw,role=role);self.line(x-r,y+r,x+r,y-r,c,sw,role=role);return
        if mark=='o':p=circpath(x,y,r)
        elif mark=='s':p=rectpath(x-.91*r,y-.91*r,1.82*r,1.82*r)
        elif mark=='d':p=flatpath([(x,y-r*1.26),(x+r,y),(x,y+r*1.26),(x-r,y)],True)
        elif mark in ['^','v']:
            a=1 if mark=='^' else -1
            p=flatpath([(x,y-1.22*r*a),(x+r*1.12,y+r*.86*a),(x-r*1.12,y+r*.86*a)],True)
        elif mark=='*':p=flatpath([(x+(r if not i%2 else r*.42)*math.sin(i*math.pi/5),y-(r if not i%2 else r*.42)*math.cos(i*math.pi/5))for i in range(10)],True)
        else:raise ValueError(mark)
        self.draw(p,WHITE if open is True else None if open=='empty' else c,c if open else None,sw,role)
    def text(self,x,y,t,s=17,k='r',c=INK,a='m',rot=0,role='text'):
        seg=pack(t,s,k);l=measure(t,s,k);ofs={'m':-.5,'l':0,'r':-1}[a]*l
        ang=math.radians(rot);u,v=math.cos(ang),math.sin(ang)
        top=min(z[3]-.76*z[1] for z in seg);base=max(z[3]+.22*z[1] for z in seg)
        pts=[(x+h*u-b*v,y+h*v+b*u)for h in [ofs,ofs+l]for b in [top+.29*s,base+.29*s]]
        label=''.join(z[0] for z in seg)
        self.labels.append([self.g,label,round(s,3),round(min(z[0]for z in pts),2),round(min(z[1]for z in pts),2),round(max(z[0]for z in pts),2),round(max(z[1]for z in pts),2),role])
        for st,sz,kind,dy in seg:
            if not st:continue
            h=dy+.29*s
            self.ops.append(['t',self.g,st,x+u*ofs-v*h,y+v*ofs+u*h,sz,kind,c,rot,role])
            ofs+=width(st,sz,kind)
    def panel(self,alpha,x,y,display=True):
        self.group('Panel '+alpha)
        self.panel_log.append((alpha,x,y))
        if display:self.text(x,y,'('+alpha+')',22,'b',INK,'l',role='panel')
    def legend(self,x,y,items,cols=None,s=16.8,dx=16,dy=21,anchor='l',inside=False):
        if cols is None:cols=len(items)
        widths=[0.0]*cols
        for j,(label,c,m,*etc) in enumerate(items):
            widths[j%cols]=max(widths[j%cols],measure(label,s)+(42 if etc and etc[0] is not None else 21))
        total=sum(widths)+dx*(cols-1)
        self.bound.append([self.g,'legend',x-total*{'l':0,'m':.5,'r':1}[anchor],y-10,total,dy*(math.ceil(len(items)/cols)-1)+20])
        if inside:
            _,_,x1,y1,ww,hh=self.bound[-1]
            self.rect(x1-2,y1-1,ww+4,hh+2,WHITE,role='legend field')
        for j,(label,c,m,*etc) in enumerate(items):
            ix=j%cols;iy=j//cols
            a=x-total*{'l':0,'m':.5,'r':1}[anchor]+sum(widths[:ix])+ix*dx;b=y+iy*dy
            ls=etc[0] if etc else None;op=etc[1] if len(etc)>1 else False
            if ls is not None:
                self.line(a,b,a+33,b,c,2.1,ls,role='legend')
                if m:self.dot(a+16.5,b,c,m,4.1,op,1.7,'legend')
                off=40
            else:
                if m=='bar':self.rect(a,b-5,14,10,c,role='legend')
                elif m:self.dot(a+7,b,c,m,4.8,op,1.7,'legend')
                off=20
            self.text(a+off,b,label,s,c=INK,a='l',role='legend')
        return total
    def save(self,files=('pdf','emf','svg'),out=OUT):
        name='Figure_'+self.n;scale=self.mm*72/25.4/self.W
        out=Path(out);out.mkdir(exist_ok=True,parents=True)
        if 'pdf' in files:
            cv=Canvas(str(out/(name+'.pdf')),pagesize=(self.W*scale,self.H*scale),pageCompression=0,invariant=1,initialFontName="Timesr")
            cv.setAuthor('');cv.setTitle('Figure '+self.n.lstrip('0'));cv.setCreator('Study figure source')
            cv.scale(scale,scale)
            cv.setLineCap(1);cv.setLineJoin(1)
        if 'svg' in files:
            xml=['<?xml version="1.0" encoding="utf-8"?>',f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.mm}mm" height="{self.H*self.mm/self.W:.7f}mm" viewBox="0 0 {self.W} {self.H}" stroke-linecap="round" stroke-linejoin="round" font-family="Times New Roman">']
            prev=None;count=0
        if 'emf' in files:em=EMF(self.W,self.H,self.mm)
        for typ,g,*vals in self.ops:
            if 'svg' in files and g!=prev:
                if prev!=None:xml.append('</g>')
                count+=1;xml.append(f'<g id="g{count}" aria-label="{html.escape(g)}">');prev=g
            if typ=='p':
                path,f,c,sw,role=vals
                if 'emf' in files:em.draw(path,f,c,sw)
                if 'pdf'in files:
                    if f:cv.setFillColor(HexColor(f))
                    if c:cv.setLineWidth(sw);cv.setStrokeColor(HexColor(c))
                    p=cv.beginPath()
                    for cmd,*z in path:
                        if cmd=='M':p.moveTo(z[0],self.H-z[1])
                        elif cmd=='L':p.lineTo(z[0],self.H-z[1])
                        elif cmd=='C':p.curveTo(z[0],self.H-z[1],z[2],self.H-z[3],z[4],self.H-z[5])
                        else:p.close()
                    cv.drawPath(p,int(bool(c)),int(bool(f)))
                if 'svg' in files:
                    d=''.join(str(a)+' '.join(f'{b:.4f}' for b in L)for a,*L in path)
                    xml.append(f'<path d="{d}" fill="{f or "none"}" stroke="{c or "none"}" stroke-width="{sw:.3f}"/>')
            elif typ=='t':
                t,x,y,s,k,c,ang,role=vals
                if 'emf' in files:em.draw(outline(t,s,k,x,y,ang),c,None,0)
                if 'pdf' in files:
                    cv.saveState();cv.translate(x,self.H-y);cv.rotate(-ang);cv.setFillColor(HexColor(c));cv.setFont('Times'+k,s);cv.drawString(0,0,t);cv.restoreState()
                if 'svg' in files:
                    fw='bold' if 'b' in k else 'normal';fs='italic' if 'i' in k else 'normal'
                    xml.append(f'<text xml:space="preserve" transform="translate({x:.4f},{y:.4f}) rotate({ang})" font-size="{s:.4f}" font-weight="{fw}" font-style="{fs}" fill="{c}">{html.escape(t)}</text>')
        if 'pdf' in files:cv.showPage();cv.save()
        if 'emf' in files:em.end(out/(name+'.emf'))
        if 'svg' in files:
            xml.append('</g></svg>')
            (out/(name+'.svg')).write_text('\n'.join(xml),encoding='utf-8')
        if os.environ.get('PLOT_AUDIT'):
            log=Path(os.environ['PLOT_AUDIT'])
            (log/(name+'.json')).write_text(json.dumps(dict(panels=self.panel_log,width=self.W,height=self.H,mm=self.mm,labels=self.labels,bounds=self.bound,operations=len(self.ops),sources=self.src),default=float,ensure_ascii=False),encoding='utf8')

def powers10(z):return ['10',power(int(round(math.log10(z))))]
def boxstats(values):
    v=np.asarray(values,dtype=float)
    q1,m,q3=np.quantile(v,[.25,.5,.75],method='hazen')
    iqr=q3-q1
    valid=v[(v>=q1-1.5*iqr)&(v<=q3+1.5*iqr)]
    return (min(valid),q1,m,q3,max(valid),v[(v<min(valid))|(v>max(valid))])
class Ax:
    def __init__(self,fig,letter,rect,xrange,yrange,xt,yt,xl=None,yl=None,**kw):
        self.f=fig
        self.x,self.y,self.w,self.h=rect
        self.r=self.x+self.w;self.b=self.y+self.h
        self.logx=kw.get('logx',False);self.logy=kw.get('logy',False)
        self.x0,self.x1=xrange;self.y0,self.y1=yrange
        self.xt=xt;self.yt=yt
        fig.panel(letter,self.x-18,self.y-23)
        tx=kw.get('xtxt',[fmt(i)for i in xt]);ty=kw.get('ytxt',[fmt(i)for i in yt])
        gx=kw.get('gx',False);gy=kw.get('gy',True)
        sx=kw.get('sx',16.8);sy=kw.get('sy',16.8)
        for i,v in enumerate(xt):
            x=self.X(v)
            if gx and self.x+.3<x<self.r-.3:fig.line(x,self.y,x,self.b,GRID,.85,role='grid')
            fig.line(x,self.b,x,self.b+4,INK,1.2,role='tick')
            fig.text(x,self.b+17,tx[i],sx,role='tick')
        for i,v in enumerate(yt):
            y=self.Y(v)
            if gy and self.y-.3<y<self.b-.3:fig.line(self.x,y,self.r,y,GRID,.85,role='grid')
            fig.line(self.x-4,y,self.x,y,INK,1.2,role='tick')
            fig.text(self.x-9,y,ty[i],sy,a='r',role='tick')
        if kw.get('xzero'):fig.line(self.X(0),self.y,self.X(0),self.b,GREY,1.35,(5,4),role='zero')
        if kw.get('yzero'):fig.line(self.x,self.Y(0),self.r,self.Y(0),GREY,1.35,(5,4),role='zero')
        fig.line(self.x,self.y,self.x,self.b,INK,1.5,role='axis')
        fig.line(self.x,self.b,self.r,self.b,INK,1.5,role='axis')
        if xl:fig.text(.5*(self.x+self.r),self.b+kw.get('xoff',41),xl,kw.get('sxlab',18),role='axis')
        if yl:fig.text(self.x-kw.get('yoff',58),.5*(self.y+self.b),yl,kw.get('sylab',18),rot=-90,role='axis')
    def X(self,v):
        return self.x+self.w*(math.log(v/self.x0)/math.log(self.x1/self.x0) if self.logx else (v-self.x0)/(self.x1-self.x0))
    def Y(self,v):
        return self.b-self.h*(math.log(v/self.y0)/math.log(self.y1/self.y0) if self.logy else (v-self.y0)/(self.y1-self.y0))
    def xy(self,x,y):
        a=self.X(x);b=self.Y(y)
        if not (self.x-.12<=a<=self.r+.12 and self.y-.12<=b<=self.b+.12):raise ArithmeticError(f'{self.f.n} {self.f.g}: point outside axes {x} {y} -> {a} {b}')
        return a,b
    def line(self,x,y,X,Y,c=INK,sw=2,dash=None):
        self.f.line(*self.xy(x,y),*self.xy(X,Y),c,sw,dash)
    def trace(self,xs,ys,c,sw=2.4,dash=None,mark=None,r=4,op=False):
        pts=[self.xy(x,y) for x,y in zip(xs,ys)]
        self.f.curve(pts,c,sw,dash)
        if mark:
            for x,y in pts:self.f.dot(x,y,c,mark,r,op,1.9)
    def bar(self,x,y,width,c,base=0):
        a,b=self.xy(x-width/2,base);x2,y2=self.xy(x+width/2,y)
        if y!=base:self.f.rect(a,min(b,y2),x2-a,abs(y2-b),c)
    def vci(self,x,y,lo,hi,c,mark='o',r=4.3,cap=4,sw=1.8,op=False):
        self.line(x,lo,x,hi,c,sw)
        if cap:
            for v in [lo,hi]:self.f.line(self.X(x)-cap,self.Y(v),self.X(x)+cap,self.Y(v),c,sw)
        if mark:self.f.dot(*self.xy(x,y),c,mark,r,op,1.65)
    def hci(self,x,y,lo,hi,c,mark='o',r=4.3,cap=4,sw=1.8,op=False):
        self.line(lo,y,hi,y,c,sw)
        if cap:
            for v in [lo,hi]:self.f.line(self.X(v),self.Y(y)-cap,self.X(v),self.Y(y)+cap,c,sw)
        if mark:self.f.dot(*self.xy(x,y),c,mark,r,op,1.65)
    def box(self,x,v,c,w=13,r=1.25,marker='o'):
        lo,q1,med,q3,hi,out=boxstats(v)
        x=self.X(x)
        for a,b in [(lo,q1),(q3,hi)]:
            self.f.line(x,self.Y(a),x,self.Y(b),c,1.55)
        for y in [lo,hi]:self.f.line(x-w*.31,self.Y(y),x+w*.31,self.Y(y),c,1.55)
        for y in sorted(out):self.f.dot(x,self.Y(y),pale(c,.28),marker,r)
        self.f.rect(x-w/2,self.Y(q3),w,self.Y(q1)-self.Y(q3),pale(c,.71),c,1.6)
        self.f.line(x-w/2,self.Y(med),x+w/2,self.Y(med),c,2.2)
    def legend(self,items,where='tr',dx=0,dy=0,**kw):
        self.f.legend(self.r-9+dx if where[1]=='r' else self.x+9+dx if where[1]=='l' else (self.x+self.r)/2+dx,self.y+(-23 if where[0]=='a' else 16)+dy if where[0]!='b' else self.b-17+dy,items,anchor=where[1],inside=where[0]!='a',**kw)
def heat(f,x,y,w,h,mat,colors,sz=15,pattern='{:.4f}',emphasis=None):
    ny,nx=np.shape(mat);cw=w/nx;ch=h/ny
    for j,row in enumerate(mat):
        for i,z in enumerate(row):
            c=colors(z)
            f.rect(x+i*cw,y+j*ch,cw,ch,c,WHITE,1.1,'cell')
            if emphasis and emphasis(i,j,z):f.rect(x+i*cw+1.2,y+j*ch+1.2,cw-2.4,ch-2.4,None,NEG,2,'emphasis')
            f.text(x+(i+.5)*cw,y+(j+.5)*ch,pattern.format(z).replace('-','−'),sz,c=contrast(c),role='value')
def keybar(f,x,y,w,h,scale,ticks,labels=None,units=None,steps=180):
    for i in range(steps):f.rect(x+w*i/steps,y,w/steps+.2,h,scale((i+.5)/steps),role='color scale')
    f.rect(x,y,w,h,None,'#9CAEB5',.65,'color scale')
    for i,r in enumerate(ticks):
        u=x+w*r
        f.line(u,y+h,u,y+h+4,GREY,1.3,role='scale')
        f.text(u,y+h+16,labels[i] if labels else fmt(r),16,role='scale')
    if units:f.text(x+w/2,y-15,units,17,role='scale')

