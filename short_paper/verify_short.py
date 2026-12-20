"""Verify the short manuscript from the archived data and independently refit the two amplitude pairs.
From the repository root, run python short_paper/verify_short.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys,os,re
from draw_hosts import build as draw_hosts
from draw_joint import build as draw_joint
from numpy.testing import assert_allclose as close
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here.parent
os.chdir(root)
sys.path.insert(0,str(root/'extensions'))
from checks_v00 import get
import json
tables=json.loads((here/'table_rows.json').read_text('utf-8'))
def read(p):return pd.read_csv(root/(p+'.csv'))
def idx(p,by='case'):return read(p).set_index(['method',by])
def tex(k):return (here/('Fig_'+k+'.tex')).read_text(encoding='utf-8').strip()
def verify_source():
    assert tex('Hosts')==draw_hosts(root).strip()
    assert tex('Joint')==draw_joint(root).strip()
    for f in ('Profiles','Cohorts','Fornax'):
        assert tex(f)==(root/'revision'/('SH0ES_'+f+'.tex')).read_text(encoding='utf-8').strip()
    print('Five figure inputs verified.')
verify_source()
def lines(k):return tables[k]
stats=[]
def check(line,values):
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?',line.split('&',1)[1])
    assert len(nums)==len(values),(line,values)
    for num,v in zip(nums,values):
        width=len(num.split('.')[-1]) if '.' in num else 0
        assert abs(float(num)-v)<.50001*10**(-width),(line,num,v)
    stats.extend(nums)
methods=['Pantheon+','SALT3','CSP','BayeSN']
one=idx('revision/one')
ctl=idx('revision/controls')
fix=idx('revision/fixed20')
groups=idx('robustness/models','model')
for name in ['scan','fornax']:
    assert [l.split('&')[0].strip() for l in lines(name)]==methods
for i,m in enumerate(methods):
    z=one.loc[m,'V00']
    c=ctl.loc[m,'stellar']
    for u in [z,c]:
        close((u.kscan+1)/(u.n+1),u.pscan)
        close((u.k20+1)/(u.n+1),u.p20)
    check(lines('scan')[i],[z.b,z.se,z.gain,z.peak,100*z.p20,100*z.pscan,c.b,c.se,c.peak,100*c.pscan])
    r=groups.loc[m,'reference']
    rc=groups.loc[m,'coverage']
    check(lines('fornax')[i],[r.step_gain,r.F_gain,r.both_gain,r.b20,r.se20,r.F_given_step,r.seF_given_step,r.peak,100*r.p,100*rc.p])
hub=idx('fornax_lightcurves/hubble')
modelrows=['common','fornax','physical','calibrator_bias','mixed']
rowtitles=['One mean','Fornax offset only','Persistent change','Distant calibrator bias','Both contributions free']
assert [l.split('&')[0].strip() for l in lines('hubble')]==rowtitles
assert len(hub)==20
for case,line in zip(modelrows,lines('hubble')):
    values=[]
    for m in methods:
        v=hub.loc[m,case]
        close(v.H0,10**v.eta,atol=2e-8)
        close(v.sH0,v.H0*np.expm1(np.log(10)*v.s_eta),atol=2e-8)
        close(v.T_planck,abs(v.H0-67.4)/np.hypot(v.sH0,0.5),atol=2e-8)
        close(v['shift'],v.H0-hub.loc[(m,'common'),'H0'],atol=2e-8)
        values.extend([v.H0,v.sH0,v.T_planck])
    check(line,values)
pp='Pantheon+'
c2=idx('extensions/scan_checks','test')
cf=read('validation/cluster_check').query("method=='Pantheon+' and group=='four_hosts'").set_index('test')
sh=read('validation/covariance_check').query("method=='Pantheon+' and model=='R22_joint'").iloc[0]
rows=lines('checks')
assert len(rows)==9
for line,x in zip(rows[:3],[one.loc[pp,k] for k in ('V00','rebuilt','no5584')]):
    check(line,[x.b,x.se,x.peak,100*x.pscan])
check(rows[3],[sh.b20,sh.se20,sh.Gmax,100*sh.pscan])
z=ctl.loc[pp,'V99']
check(rows[4],[z.b,z.se,z.peak,100*z.pscan])
for i,name in enumerate(['dual_hosts','coverage']):
    x=c2.loc[pp,name]
    check(rows[i+5],[x.b20,x.se20,x.peak,100*x.p])
for i,name in enumerate(['tau_0.05','omit_SN']):
    x=cf.loc[name]
    check(rows[i+7],[x.b20,x.se20,x.Gmax,100*x.pscan])
lf=read("fornax_lightcurves/fits").set_index("model")
assert len(lines("stretch"))==4
for line,name in zip(lines("stretch"),["with_properties","covariates","x1_squared","x1_broken"]):
    f=lf.loc[name]
    assert f.n==49 and f.near==17 and f.n_F==7
    check(line,[f.joint_b,f.se_joint_b,f.joint_f,f.se_joint_f])
    close([f.b_only,f.se_b_only],fix.loc[pp,name][["b","sb"]].astype(float).to_numpy(),atol=1.e-8)
print('All %d numerical entries in five tables agree to the precision shown.'%len(stats))

# Directly remove the nuisance subspace by QR, recompute both profiles and the contamination coefficient.
for m in methods:
    rel,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    inF=np.isin(hosts,['N1316','N1365','N1380','N1404'])
    f=E@H@inF
    step=Z@(np.r_[d,fg]<20.)
    assert np.all(d[inF]<20)
    assert set(hosts[(d>=20)&(d<23.1)])=={'N7250','N3972','N4038','N3982','N4639'}
    assert not np.any((C|T)[(d>=20)&(d<23.1)])
    for tag,A in [('reference',X),('coverage',np.column_stack([X,E@H@C,E@H@T]))]:
        g=groups.loc[m,tag]
        Q=np.linalg.qr(A,mode='reduced')[0]
        def P(v):return v-Q@(Q.T@v)
        t,u,r=P(step),P(f),P(y)
        bb=t@r/(t@t)
        K=t@u/(t@t)
        B=np.column_stack([t,u])
        est=np.linalg.lstsq(B,r,rcond=None)[0]
        V=np.linalg.inv(B.T@B)
        sig=np.sqrt(np.diag(V))
        close([bb,est[0],est[1],sig[0],sig[1],V[0,1]/sig.prod()],[g.b_orig,g.b20,g.F_given_step,g.se20,g.seF_given_step,g['corr']],atol=2e-8)
        close(bb,est[0]+K*est[1],atol=1.e-10)
        close([g.step_gain,g.F_gain,g.both_gain],[(t@r)**2/(t@t),(u@r)**2/(u@u),np.sum((B@est)**2)],atol=1.e-7)
        close(g.p,(g.hits+1)/(g.n+1))
        if tag=='reference':
            print('%-10s K = %+.5f  K*f = %+.5f mag   step = %+.5f mag  joint b = %+.5f mag'%(m,K,K*est[1],bb,est[0]))
            if m==pp:
                assert round(K,3)==-.306 and round(K*est[1],3)==.040 and round(100*K*est[1]/bb)==36
                B2=np.column_stack([t,P(w)])
                e2=np.linalg.lstsq(B2,r,rcond=None)[0]
                v2=np.linalg.inv(B2.T@B2)
                b2=fix.loc[m,'both']
                close(e2,[b2.b,b2.w],atol=1e-8)
                close(np.sqrt(np.diag(v2)),[b2.sb,b2.sw],atol=1e-8)
                close(v2[0,1]/np.sqrt(v2.diagonal().prod()),b2.corr_bw,atol=1e-8)
# Incremental profile at fixed membership and paired estimates against the same distant sample.
I=idx('extensions/information')
D=idx('extensions/cohort_checks')
for m in methods[:2]:
    for case in ['all','omit_three_TRGB_Fornax']:
        u=I.loc[m,case];i0=1/u.se_orig**2;i1=1/u.se_all**2
        close([(i1-i0)/i1,(i1*u.b_all-i0*u.b_orig)/(i1-i0),1/np.sqrt(i1-i0)],[u.fraction_information_added,u.b_inc,u.se_inc])
    for name in ['added_Fornax minus added_field','catalogued minus absent']:
        n1,n2=name.split(' minus ')
        z=D.loc[m,name];l=D.loc[m,n1];r=D.loc[m,n2]
        close([z.contrast,z.se],[l.contrast-r.contrast,np.sqrt(l.se**2+r.se**2-2*z.rho*l.se*r.se)])
print('Joint fits, projections, incremental information and paired differences passed.')
