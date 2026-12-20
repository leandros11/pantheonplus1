"""Run python fornax_lightcurves/verify_points.py to repeat two 100000-draw tests."""
import os,sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.stats import norm,chi2
sys.dont_write_bytecode=True
sys.path[:0]=['extensions','validation']
from checks_v00 import get,scan
from overlap import code
from hostplot import data
g=data().query("category == 'Fornax'").set_index('host').sort_index()
print(g[['M','s_M']])
np.testing.assert_allclose(g[['M','s_M']],pd.read_csv("validation/hosts.csv").set_index('host').loc[g.index,['M','s_M']])
print('V99 released',chi2.sf(321.7222675,246))
for m in ('CSP','BayeSN','Pantheon+','SALT3'):
 r,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
 s = fg[(fg>d.min())&(fg<d.max())]
 print(m,len(np.unique(d))-1,len(s),len(np.unique(np.r_[d,s]))-1)
 assert len(np.unique(np.r_[d,s]))-1=={'CSP':114,'BayeSN':71,'Pantheon+':46,'SALT3':46}[m]
 if m=='BayeSN':
    e=pd.read_csv('full_H0DN/inputs/V00_V23_sn.csv')
    added=e[~e.host.isin(pd.read_csv('full_H0DN/inputs/previous_sn.csv').query("method==@m").host)]
    assert len(added)==8 and added.host.isin(['N1316','N1365','N1380','N1404']).sum()==5
    print(added[['SN','host']].to_string(index=False))
 if m in ('Pantheon+','SALT3'):
    c=pd.read_csv('revision/controls.csv').query("method==@m and case=='stellar'").iloc[0]
    print(c.pscan,norm.isf(c.pscan/2),norm.isf(.0116/2))
 if m=='Pantheon+':
    F=E@H@np.isin(hosts,['N1316','N1365','N1380','N1404'])
    for k,W in enumerate([np.c_[X,F],np.c_[X,E@H@C,E@H@T,F]]):
        row=scan(W,y,Z,d,J,fg,100000,784113+k)
        u=pd.read_csv('robustness/models.csv').iloc[k]
        print('Reproduced p',row['p20'],row['p'],row['peak'])
        np.testing.assert_allclose([row['peak'],row['g20']],[u.peak,u.g20])
        for p in ['p20','p']:
            assert abs(row[p]-u[p]) < 5*np.sqrt(2*u[p]*(1-u[p])/100000)
g=pd.read_csv('ancillary/btfr_galaxies.csv')
print(len(g),sum((g.D>=17)&(g.D<20)),sum(g.D==18),g[g.D==18].group_18.value_counts())

assert len(g)==118 and sum((g.D>=17)&(g.D<20))==29 and sum((g.D==18)&(g.group_18==1))==25
