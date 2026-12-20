"""Check all five numerical tables in Supplement.tex and selected textual statements."""
from pathlib import Path
import numpy as np
import pandas as pd
import re
from scipy.stats import norm
root=Path(__file__).resolve().parents[1]
def frame(name):
    return pd.read_csv(root/(name+'.csv'))
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=5.e-8)
import json
tables=json.loads((root/'short_paper/table_rows.json').read_text('utf-8'))
def table(name):
    return [[x.strip() for x in t.strip().rstrip(chr(92)).split('&')] for t in tables[name]]
def numbers(text,values):
    ls=re.findall(r'[-+]?\d+(?:\.\d+)?',text)
    assert len(ls)==len(values),(ls,values)
    for num,v in zip(ls,values):
        k=len(num.partition('.')[2])
        assert abs(float(num)-v)<0.50000001*10**(-k),(v,num)
h=frame('validation/hosts').query("category=='Fornax'").set_index("host")
cal=frame('revision/coverage_v00').set_index('host')
assert len(h)==len(table("S1"))==4
for row in table("S1"):
    host='N'+row[0]
    z=h.loc[host]
    assert set(row[1].replace(',','').split())==set(z.events.split())
    numbers(" ".join(row[2:4]),[z.Dorder,z.s_D,z.M,z.s_M])
    j=cal.loc[host]
    assert j.trgb_hst+j.trgb_jwst>0 and (row[4]=='Both')==(j.ceph_hst+j.ceph_jwst>0)
P=frame("fornax_lightcurves/populations").set_index("group")
assert len(table('S2'))==3
for group,row in zip(('Fornax','other_near','far'),table('S2')):
    v=P.loc[group]
    numbers(" ".join(row[1:]),[v.hosts,v.n,v.mean_x1,v.median_x1,v.mean_c,v.n_x1_below_minus1,v.n])
L=frame('fornax_lightcurves/fits').set_index("model")
assert len(table('S3'))==4
for model,row in zip(['with_properties','covariates','x1_squared','x1_broken'],table('S3')):
    a=L.loc[model]
    numbers(" ".join(row[1:]),[a.b_only,a.se_b_only,a.f_only,a.se_f_only,a.joint_b,a.se_joint_b,a.joint_f,a.se_joint_f,a['corr']])
for key,vals in [('catalogue48',[-0.133,.066,.090,.042]),('z0MGS48',[-.128,.065,.103,.045])]:
    a=L.loc[key]
    np.testing.assert_allclose([a.joint_f,a.se_joint_f,a.joint_b,a.se_joint_b],vals,rtol=0,atol=.00050001)
one=frame('revision/one').query("case=='V00'").set_index("method")
r=one.loc['Pantheon+']
C=frame("extensions/scan_checks").query("method=='Pantheon+' and test=='coverage'").iloc[0]
F=frame("robustness/models").query("method=='Pantheon+'").set_index('model')
rows=table('S4')
assert len(rows)==4
numbers(" ".join(rows[0][1:]),[r.gain,100*r.p20,r.peak,100*r.pscan,r.kscan,r.n,r.seed])
for row,z in zip(rows[1:],[C,F.loc['reference'],F.loc['coverage']]):
    numbers(" ".join(row[1:]),[z.g20,100*z.p20,z.peak,100*z.p,z.hits,z.n,z.seed])
    check(z.p,(z.hits+1)/(z.n+1))
for model,target in [('reference',1.346),('coverage',0.892)]:
    assert round(norm.isf(F.loc[model].p/2),3)==target
assert round(F.loc["reference"].p20*100001-1)==6525
events=frame('fornax_lightcurves/events')
assert set(events[~events.included].SN)=={'1989B','1998bu','ASASSN-14lp','2020nvb','2021J','2021rhu'}
assert events.loc[events.included & events.logmass_z.isna(),'SN'].tolist()==['2007A']
assert events[events.population=='Fornax'].high_z.eq(1).all()
operators=np.load(root/'paper_plan/operators.npz')
comb=pd.Series(10**((operators['W']@operators['y']-25.)/5),index=operators['host'])
paired=frame("matched22/hosts").set_index("host")
a=cal.loc[paired.index,'D']
b=comb.loc[paired.index]
assert list(a.index[(a<20)!=(b<20)])==['N2442']
assert (a.lt(20).sum(),b.lt(20).sum())==(8,7)
assert round(b.N2442,2)==20.43 and round(a.N2442,2)==19.45
m=frame('validation/membership_check').query("method=='Pantheon+' and tag=='SN20'").iloc[0]
assert m.switched=='N2442' and round(m.near_max_fit,2)==20.18
rec=frame('validation/recovery').query("method=='Pantheon+'").set_index('tag')
assert round(rec.loc['SN23'].true_partition_scan*100000)==15925
assert tuple(np.round(rec.loc['gravity20',['mean_b_joint','mean_w_joint']].astype(float),3))==(.047,-.169)
sub=frame('robustness/subsets').query("method=='Pantheon+' and set=='all_4'").iloc[0]
assert (sub.nsets,sub.hits_at_F,sub.hits_at_best,sub.N)==(3060,47222,21230,50000)
trip=frame('revision/groups').query("method=='Pantheon+'").iloc[0]
assert (round(trip.matched_b,4),round(trip.matched_abs*100,3),trip.n)==(.0391,6.932,50000)
j=frame('revision/joint_tests').query("method=='Pantheon+' and test=='add_W_to_B'").iloc[0]
assert (j.exceed,j.draws,round(j.observed,2))==(41445,50000,2.08)
i=frame("extensions/information").query("method=='Pantheon+'").set_index('case')
assert tuple(round(100*i.loc[c].fraction_information_added,1) for c in ('all','omit_three_TRGB_Fornax'))==(33.6,17.2)
v=frame("full_H0DN/inputs/released").query("method=='Pantheon+' and network=='V99'").iloc[0]
assert round(v.chi2,2)==321.72 and v.dof==246
for name in ('Profiles','Fornax'):
    f=(root/('short_paper/Fig_'+name+'.tex')).read_text(encoding='utf-8')
    assert r'Trial distance $D_{\rm c}$' in f and r'Fit improvement $G(D_{\rm c})$' in f
hub=frame('fornax_lightcurves/hubble').set_index(['method','case'])
assert len(table('S5'))==4
for m,row in zip(['Pantheon+','SALT3','CSP','BayeSN'],table('S5')):
    assert row[0]==m
    v=hub.loc[m,'fornax']
    a=hub.loc[m,'common']
    numbers(" ".join(row[1:]),[v.n_F,v.f,v.se_f,v.delta_M,v.k_eta,v.rho_eta_f,v['shift']])
    check(v.eta-a.eta,v.k_eta*v.f)
    check(v['shift'],a.H0*np.expm1(np.log(10)*v.k_eta*v.f))
    check(v.rho_eta_f,v.k_eta*v.se_f/v.s_eta)
    if m=='Pantheon+':
        np.testing.assert_allclose([v.eta-a.eta,a.T_planck,v.T_planck],[.0018145367,6.41385,6.68906],rtol=0,atol=.00001)
print('Tables S1 to S5, light curves, coverage, recovery, conditional tests and Hubble constant shifts passed.')
