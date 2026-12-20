"""Write the two vector figures as portable TikZ inputs. Only the tikz package is used.
Run after scans.py. Coordinates are in TeX points. Model calculations use the full grids.
"""
from pathlib import Path
import math
import pandas as pd
import numpy as np
from collections import defaultdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
METHODS={'Pantheon+':'V00','SALT3':'V24','CSP':'V22','BayeSN':'V23'}
def n(v):
    r=f'{v:.3f}'.rstrip('0').rstrip('.')
    return '0' if r=='-0' else r
def xy(x,y):return '('+n(x)+','+n(y)+')'
def path(p,closed=False):
    a=[(r'\figMove ' if k==0 else r'\figLine ')+n(x)+','+n(y)+';' for k,(x,y) in enumerate(p)]
    if closed:a.append(r'\pgfpathclose')
    add('\n'.join(''.join(a[j:j+5]) for j in range(0,len(a),5)))
def line(x,y,a,b,s='axis'):
    add('\\draw['+s+'] '+xy(x,y)+'--'+xy(a,b)+';')
def label(x,y,t,k=''):
    add('\\node['+k+'] at '+xy(x,y)+' {'+t+'};')
def point(x,y,style,rad):
    add('\\path['+style+'] '+xy(x,y)+' circle[radius='+n(rad)+'pt];')
def add(s):tex.append(s)
def init(description):
    tex.clear()
    add('% '+description)
    add(r'''\begingroup
\definecolor{sea}{HTML}{006B64}
\definecolor{rust}{HTML}{A44516}
\definecolor{ink}{HTML}{172E44}
\definecolor{grid}{HTML}{CCD6D8}
\definecolor{slate}{HTML}{556274}
\def\figMove#1,#2;{\pgfpathmoveto{\pgfpoint{#1pt}{#2pt}}}
\def\figLine#1,#2;{\pgfpathlineto{\pgfpoint{#1pt}{#2pt}}}
\begin{tikzpicture}[x=1pt,y=1pt,
 every node/.style={inner sep=0pt,text=ink,font=\rmfamily\fontsize{8}{9}\selectfont},
 axis/.style={line width=.38pt,draw=slate},
 guide/.style={line width=.28pt,draw=grid},
 head/.style={font=\rmfamily\bfseries\fontsize{9}{10}\selectfont,anchor=west},
 small/.style={font=\rmfamily\fontsize{7}{8}\selectfont}]''')
def finish(f):
    add('\\end{tikzpicture}\n\\endgroup')
    (HERE/f).write_text('\n'.join(tex)+'\n',encoding='ascii')
def curve(p,c,wd,dash=False):
    add(r'\begin{scope}\pgfsetstrokecolor{'+c+r'}\pgfsetlinewidth{'+str(wd)+r'pt}\pgfsetroundjoin')
    if dash:add(r'\pgfsetdash{{2.45pt}{1.35pt}}{0pt}')
    path(p)
    add(r'\pgfusepath{stroke}\end{scope}')
tex=[]
def panels():
    init('Figure 2. V00 with and without NGC 5584, and rebuilt Cepheid block. No IDL. Steps follow the fitted partitions.')
    profile=pd.read_csv(HERE/'profiles.csv')
    o=pd.read_csv(HERE/'one.csv').query("method=='Pantheon+' and case=='V00'").iloc[0]
    tails=pd.read_csv(HERE/'tails.csv')
    compare=pd.DataFrame({'threshold':[o.gain,o.peak],'p':[o.p20,o.pscan]},index=['at_20','anywhere_ge_peak'])
    # 2 x 2 fixed-scale small multiples and a common Monte Carlo panel.
    wh,ht=139.,72.
    for ix,m in enumerate(METHODS):
        a,b=26+(ix%2)*155,24+(1-ix//2)*98
        p=profile.query("method==@m")
        left=p.lo.min();right=p.hi.max()
        X=lambda d:a+wh*math.log(d/left)/math.log(right/left)
        Y=lambda g:b+ht*g/18.
        label(a,b+ht+8,'('+chr(97+ix)+') '+m,'head')
        for q in [0,5,10,15]:
            line(a,Y(q),a+wh,Y(q),'guide')
            if ix%2==0:label(a-4,Y(q),str(q),'anchor=east')
        for d in [8,12,20,30,50,80]:
            line(X(d),b,X(d),b-2.5)
            if ix>=2:label(X(d),b-8,str(d))
        line(X(20),b,X(20),b+ht,'line width=.6pt,draw=slate,densely dotted')
        line(a,b,a,b+ht);line(a,b,a+wh,b)
        for case,col in [('rebuilt','ink'),('no5584','rust'),('V00','sea')]:
            data=p[p.case==case]
            assert np.allclose(data.lo.to_numpy()[1:],data.hi.to_numpy()[:-1])
            pts=[]
            for row in data.itertuples():
                pts.extend([(X(row.lo),Y(row.gain)),(X(row.hi),Y(row.gain))])
            curve(pts,col,{'rebuilt':.55,'no5584':.85,'V00':.93}[case],case=='no5584')
            if case=='V00':
                peak=data.loc[data.gain.idxmax()]
                peakx=X((peak.lo+peak.hi)/2);peaky=Y(peak.gain)
                point(peakx,peaky,'fill=sea,draw=white,line width=.45pt',2.)
                label(peakx+5,peaky+3,f'{peak.gain:.2f}','text=sea,anchor=west')
    label(6,109,r'Fit improvement $G(D_{\rm c})$','rotate=90')
    label(173,2,r'Trial distance $D_{\rm c}$ (Mpc)')
    line(20,217,34,217,'draw=ink,line width=.55pt')
    label(37,217,r'Refitted Cepheids','anchor=west')
    line(116,217,130,217,'draw=sea,line width=1.05pt')
    label(133,217,r'V00','anchor=west')
    line(161,217,175,217,'draw=rust,line width=.9pt,dashed')
    label(178,217,r'Without NGC 5584','anchor=west')
    line(270,213,270,221,'draw=slate,densely dotted,line width=.6pt')
    label(275,217,r'20 Mpc','anchor=west')
    line(330,-1,330,221,'guide')
    a,b,w,h=370.,24.,123.,170.
    x=lambda g:a+w*g/18
    y=lambda p:b+h*(math.log10(p)+5)/5
    label(351,217,'(e) Pantheon+ simulations','head')
    for q,t in zip(range(6),['0.001','0.01','0.1','1','10','100']):
        yy=y(10**(q-5))
        line(a,yy,a+w,yy,'guide')
        label(a-4,yy,t,'small,anchor=east')
    label(340,109,r'Fraction reaching $t$ (\%)','rotate=90')
    for t in (0,3,6,9,12,15,18):
        line(x(t),b,x(t),b-2.5)
        label(x(t),b-8,str(t))
    line(a,b,a,b+h);line(a,b,a+w,b)
    label(a+w/2,2,r'Gain threshold $t$')
    for case,c,match in [('at_20','slate','at_20'),('scan','sea','anywhere_ge_peak')]:
        u=tails[tails.test==case].query('gain<=18').iloc[::2]
        pts=[(x(r.gain),y(r.p)) for r in u.itertuples()]
        curve(pts,c,1.,case=='at_20')
        row=compare.loc[match]
        px,py=x(row.threshold),y(row.p)
        line(px,b,px,py,'draw='+c+',densely dotted,line width=.6pt')
        point(px,py,'fill='+c+',draw=white,line width=.4pt',2.1)
    label(x(14.4),y(.049),'Scan','text=sea')
    label(x(5.3),y(.00165),'Fixed at 20 Mpc','text=slate')
    label(x(15.9),132.014,r'$0.374\%$','text=sea')
    label(x(9.8),y(.00016),r'$0.076\%$','text=slate,anchor=east')
    line(x(9.95),y(.00018),x(11.25),y(.00066),'axis')
    finish('SH0ES_Profiles.tex')

def boundaries(arr):
    # Cancel shared sides. The remaining directed edges enclose the union of
    # whole cells, including holes. Collinear vertices can be discarded.
    edges=set()
    for i,j in zip(*np.where(arr)):
        loop=[(i,j),(i+1,j),(i+1,j+1),(i,j+1),(i,j)]
        for a,b in zip(loop,loop[1:]):
            if (b,a) in edges:edges.remove((b,a))
            else:edges.add((a,b))
    nxt=defaultdict(set)
    for a,b in edges:nxt[a].add(b)
    area=0; loops=[]
    while edges:
        st,e=min(edges);ring=[st];prev=st
        while True:
            nxt[prev].remove(e);edges.remove((prev,e))
            area+=prev[0]*e[1]-prev[1]*e[0]
            if e==st:break
            dx=e[0]-prev[0];dy=e[1]-prev[1]
            def turn(x):
                return dx*(x[1]-e[1])-dy*(x[0]-e[0])
            v=max(sorted(nxt[e]),key=turn)
            if turn(v)!=0:ring.append(e)
            prev,e=e,v
        loops.append(ring)
    assert area==2*int(arr.sum())
    # Check every original cell center with the same even-odd rule used in TeX.
    count=np.zeros(arr.shape,dtype=int)
    for ring in loops:
        for (x,y),(xx,yy) in zip(ring,ring[1:]+ring[:1]):
            if x==xx:count[:x,min(y,yy):max(y,yy)]+=1
            else:assert y==yy
    assert np.array_equal(count%2,arr)
    return loops

def contours():
    init('Figure 3. V00, no IDL. Exact cell contours checked against all 9972 fits.')
    mdata=np.load(HERE/'no_idl.npz')
    lev=[1.,2.30,4.,6.18,11.83]
    colors=['14385A','176985','4399A2','8BC7BE','CCE6DA','F2F4F0']
    for i,c in enumerate(colors):add(r'\definecolor{band'+str(i)+'}{HTML}{'+c+'}')
    # A full map and a horizontal magnification of the same cells in each pair.
    for i,(name,code) in enumerate(METHODS.items()):
        ex,ey,delta=[mdata[code+'_'+k] for k in ('eb','ew','gap')]
        ix,iy=np.unravel_index(delta.argmin(),delta.shape)
        B=np.mean(ex[ix:ix+2]);W=np.mean(ey[iy:iy+2])
        x0=28+239*(i%2);y0=44+137*(1-i//2)
        H=102.
        Y=lambda d:y0+H*(d-ey[0])/(ey[-1]-ey[0])
        label(x0,y0+H+9,'('+chr(97+i)+') '+name,'head')
        label(x0+219,y0+H+9,r'$18$--$26$ Mpc','anchor=east,text=slate')
        for zoom,a,width,lo,hi in [(False,x0,135.,ex[0],ex[-1]),(True,x0+145.,74.,18.,26.)]:
            X=lambda d:a+width*(d-lo)/(hi-lo)
            # Clip outer cells to the displayed x interval before computing paths.
            take=(ex[:-1]<hi)&(ex[1:]>lo)
            ed=np.clip(ex[np.where(take)[0][0]:np.where(take)[0][-1]+2],lo,hi)
            region=delta[take,:]
            add(r'\fill[band5] '+xy(a,y0)+' rectangle '+xy(a+width,y0+H)+';')
            for k in range(len(lev)-1,-1,-1):
                loops=boundaries(region<=lev[k])
                if not loops:continue
                add(r'\begin{scope}\pgfseteorule\pgfsetfillcolor{band'+str(k)+'}')
                for ring in loops:
                    path([(X(ed[l]),Y(ey[b])) for l,b in ring],True)
                add(r'\pgfusepath{fill}\end{scope}')
            # Trace selected levels on the true grid, omitting plot-frame segments.
            for k in [1,3,4]:
                arr=(region<=lev[k])
                add(r'\begin{scope}\pgfsetstrokecolor{ink}\pgfsetlinewidth{.32pt}')
                changes=0
                for orient in [0,1]:
                    prev=arr.T if orient else arr
                    for j in range(1,len(prev)):
                        cut=np.flatnonzero(np.diff(np.r_[False,prev[j]^prev[j-1],False]))
                        for p,q in cut.reshape(-1,2):
                            if orient:
                                path([(X(ed[p]),Y(ey[j])),(X(ed[q]),Y(ey[j]))])
                            else:path([(X(ed[j]),Y(ey[p])),(X(ed[j]),Y(ey[q]))])
                            changes+=1
                if changes:add(r'\pgfusepath{stroke}')
                add(r'\end{scope}')
            add(r'\draw[axis] '+xy(a,y0)+' rectangle '+xy(a+width,y0+H)+';')
            for d in [10,20,30,40,50,60,70,80]:
                line(a,Y(d),a-2,Y(d))
                if not zoom:label(a-4,Y(d),str(d),'small,anchor=east')
                line(a+width,Y(d),a+width-1.6,Y(d))
            for d in ([18,20,22,24,26] if zoom else [10,20,30,40,50,60,70,80]):
                line(X(d),y0,X(d),y0-2.0)
                label(X(d),y0-7.5,str(d),'small')
                line(X(d),y0+H,X(d),y0+H-1.5)
            if not zoom:
                # The two chevrons identify the enlarged interval.
                for d in [18,26]:
                    line(X(d),y0+H+.6,X(d),y0+H+3.6,'draw=rust,line width=.7pt')
                line(X(18),y0+H+3.6,X(26),y0+H+3.6,'draw=rust,line width=.7pt')
                cross(X(50),Y(23))
            point(X(B),Y(W),'fill=rust,draw=white,line width=.7pt',2.45)
    label(5.5,162,r'Cepheid transition distance $D_{\rm cW}$ (Mpc)','rotate=90')
    label(250,20,r'SN Ia transition distance $D_{\rm cB}$ (Mpc)')
    label(13,1,r'$\chi^2-\chi^2_{\min}$','anchor=west')
    for j,t in enumerate(['0--1','1--2.30','2.30--4','4--6.18','6.18--11.83','$>11.83$']):
        a=[59,106,155,205,256,312][j]
        add(r'\path[fill=band'+str(j)+',draw=slate,line width=.25pt] '+xy(a,-3)+' rectangle '+xy(a+10,5)+';')
        label(a+13,1,t,'anchor=west,small')
    point(370,1,'fill=rust,draw=white,line width=.4pt',2.8)
    label(377,1,'Best fit','anchor=west')
    cross(423,1);label(430,1,'$(50,23)$ Mpc','anchor=west')
    finish('SH0ES_Contours.tex')

def cross(x,y):
    for col,w in [('white',2.15),('ink',1.05)]:
        for r in [-1,1]:
            line(x-2.8,y-r*2.8,x+2.8,y+r*2.8,'draw='+col+',line width='+str(w)+'pt')
if __name__=='__main__':
    panels()
    contours()
