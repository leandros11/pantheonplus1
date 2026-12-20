"""Figure 5. Two distinct conditional Pantheon+ fits at the fixed 20 Mpc partition."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
def build(root):
    ff=pd.read_csv(root/'robustness/models.csv').query("method=='Pantheon+' and model=='reference'").iloc[0]
    ww=pd.read_csv(root/'revision/fixed20.csv').query("method=='Pantheon+' and case=='both'").iloc[0]
    q=[r'% Pantheon+ V00, two conditional fits. See draw_joint.py.',
       r'\begingroup',
       r'\definecolor{sea}{HTML}{006862}', r'\definecolor{amber}{HTML}{A44516}',
       r'\definecolor{violet}{HTML}{674593}',r'\definecolor{ink}{HTML}{182F43}',
       r'\definecolor{shade}{HTML}{CCD6DD}',r'\definecolor{slate}{HTML}{52647A}',
       r'\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=.3pt,text=ink,font=\rmfamily\fontsize{9}{10}\selectfont},',
       r'axis/.style={line width=.44pt,draw=slate}, gridline/.style={line width=.28pt,draw=shade},',
       r'header/.style={font=\rmfamily\bfseries\fontsize{9.5}{11}\selectfont,anchor=west},',
       r'tick/.style={font=\rmfamily\fontsize{8}{9}\selectfont}]']
    add=q.append
    def line(x1,y1,x2,y2,sty='axis'):
        add(r'\draw[%s] (%.3f,%.3f)--(%.3f,%.3f);'%(sty,x1,y1,x2,y2))
    def node(x,y,t,sty=''):
        add(r'\node[%s] at (%.3f,%.3f) {%s};'%(sty,x,y,t))
    def sq(x,y):
        add(r'\filldraw[fill=amber,draw=white,line width=.42pt] (%.3f,%.3f) rectangle (%.3f,%.3f);'%(x-2.85,y-2.85,x+2.85,y+2.85))
    def tri(x,y):
        add(r'\filldraw[fill=violet,draw=white,line width=.42pt] (%.3f,%.3f)--(%.3f,%.3f)--(%.3f,%.3f)--cycle;'%(x,y+4.0,x-3.95,y-3.1,x+3.95,y-3.1))
    for j in (0,1):
        left=45.+254*j
        right=left+191
        ylo,yhi=(-.32,.08) if j==0 else (-.10,.10)
        def x(t):return left+(t+.04)*191/.26
        def y(t):return 26+(t-ylo)*161/(yhi-ylo)
        if j==0:
            b,z,sb,sz,c=ff.b20,ff.F_given_step,ff.se20,ff.seF_given_step,ff['corr']
            title='(a) Distance and Fornax environment'
            ylabel='Fornax offset $f$ (mag)'
            ticks=[-.30,-.20,-.10,0]
        else:
            b,z,sb,sz,c=ww.b,ww.w,ww.sb,ww.sw,ww.corr_bw
            title='(b) Supernova and Cepheid luminosities'
            ylabel='Cepheid step $w$ (mag)'
            ticks=[-.10,-.05,0,.05,.10]
        node(left-36,220,title,'header')
        for dx in [0,.05,.10,.15,.20]:
            line(x(dx),26,x(dx),187,'gridline')
            line(x(dx),26,x(dx),23.5)
            node(x(dx),16,'$0$' if dx==0 else '$%.2f$'%dx,'tick')
        for dy in ticks:
            line(left,y(dy),right,y(dy),'gridline')
            line(left-2.5,y(dy),left,y(dy))
            node(left-5,y(dy),'$0$' if dy==0 else '$%.2f$'%dy,'tick,anchor=east')
        node(left-37,106,ylabel,'rotate=90')
        node((left+right)/2,-.8,'SN Ia step $b$ (mag)')
        cov=np.array([[sb**2,c*sb*sz],[c*sb*sz,sz**2]])
        t=np.linspace(0,2*np.pi,160,endpoint=False)
        for g,depth in [(6.18,10),(2.30,27)]:
            v=np.sqrt(g)*np.linalg.cholesky(cov)@np.array([np.cos(t),np.sin(t)])
            np.testing.assert_allclose((v*np.linalg.solve(cov,v)).sum(axis=0),g)
            xx,yy=x(b+v[0]),y(z+v[1])
            assert min(xx)>left and max(xx)<right and min(yy)>26 and max(yy)<187
            poly=['(%.3f,%.3f)'%a for a in zip(xx,yy)]
            add(r'\path[fill=sea!%d,draw=sea,line width=.64pt]'%depth)
            for i in range(0,len(poly),8):add('--'.join(poly[i:i+8])+'--')
            add('cycle;')
        line(x(0),26,x(0),187)
        line(left,y(0),right,y(0))
        if j==0:
            for b0,f0,g in [(ff.b_orig,0,ff.step_gain),(0,ff.F_offset,ff.F_gain),(0,0,0)]:
                d=np.array([b0-b,f0-z])
                assert abs(d@np.linalg.solve(cov,d)-(ff.both_gain-g))<1e-6
            sq(x(ff.b_orig),y(0))
            tri(x(0),y(ff.F_offset))
            sq(left+6,202)
            node(left+14,202,'Distance only','anchor=west')
            tri(left+112,202)
            node(left+120,202,'Fornax only','anchor=west')
        else:
            for m,clr,pos in [(-3.1,'amber',left+5),(3.1,'violet',left+110)]:
                sty='draw='+clr+',line width=1.05pt'+(',dashed' if m>0 else '')
                line(x(ylo/m),y(ylo),x(yhi/m),y(yhi),sty)
                line(pos,202,pos+21,202,sty)
                node(pos+26,202,'$n=+1$' if m<0 else '$n=-1$','anchor=west')
        for s in (-1,1):
            line(x(0)-2.7,y(0)-s*2.7,x(0)+2.7,y(0)+s*2.7,'draw=ink,line width=1.15pt')
        add(r'\filldraw[fill=sea,draw=white,line width=.45pt] (%.3f,%.3f) circle[radius=2.95pt];'%(x(b),y(z)))
        add(r'\draw[axis] (%.3f,26) rectangle (%.3f,187);'%(left,right))
    q.extend([r'\end{tikzpicture}',r'\endgroup'])
    return '\n'.join(q)+'\n'
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    root=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent
    (here/'Fig_Joint.tex').write_text(build(root),encoding='utf-8')
