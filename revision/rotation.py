"""Deterministic distance sensitivity. Move mass and membership together and leave quoted weights fixed."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
here=Path(__file__).resolve().parent
src=here.parent/'ancillary'/'btfr_galaxies.csv'
if not src.is_file():src=here.parents[1]/'transition_20Mpc/results/btfr_galaxies.csv'
t=pd.read_csv(src);assert len(t)==118
x,sx,y0,sy,d,sd=[t[k].to_numpy() for k in ('logV','slogV','logM','slogM','D','sD')]
rows=[]
for name,flag in [('Ursa',t.group_18.to_numpy()==1),('UGC7125',t.host.to_numpy()=='UGC07125')]:
    for j in [-1,0,1]:
        D=d+j*flag*sd
        y=y0+2*np.log10(D/d)
        for cut in [17.,17.01,20.,23.1]:
            far=(D>=cut).astype(float)
            def obj(s,step):
                w=1/(sy**2+(s*sx)**2+.077**2)
                r=y-s*x
                delta=np.average(r[far==1],weights=w[far==1])-np.average(r[far==0],weights=w[far==0]) if step else 0
                r-=delta*far
                return float(w@((r-np.average(r,weights=w))**2)),delta
            def fit(step):
                s=minimize_scalar(lambda z:obj(z,step)[0],bounds=(1.,7.),method='bounded',options={'xatol':1.e-10}).x
                return obj(s,step)
            chi0=fit(False)[0];chi,b=fit(True)
            rows.append(dict(group=name,move=j,cut=cut,new=D[flag][0],delta=b,gain=chi0-chi))
q=pd.DataFrame(rows)
print(q.query("cut==20").round(5).to_string(index=False))
q.to_csv(here/'rotation.csv',index=False)
