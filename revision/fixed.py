"""Section IV. Released V00. No IDL. All boundaries fixed at 20 Mpc.
Run from the audit directory with python revision/fixed.py.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la
from numpy.testing import assert_allclose as check
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'host3'))
from fit import events as original,orders,off,whiten,maskflow,qr,METH,source
from scipy.optimize import minimize_scalar,brentq
def events(m):
    t=original(m).copy();t['D']=t.host.map(orders('V00')['cut']);return t
SPLIT=20.
NEAR=['N1316','N1365','N1404']
FAR=['N5468','N5584','N2525']
features=pd.read_csv(ROOT/'sn23/event_table.csv').set_index('id')
selection=pd.read_csv(ROOT/'low_extinction/calibrator_selection.csv').set_index('id')
def system(m):
    r,h,s,hf,R,f=source('V00',m)
    X,Y,C=[R[k].copy() for k in ('A','y','C')]
    take=np.ones(len(Y),bool)
    t=events(m)
    sn=r.ieq_sn1a_start+np.arange(len(t))
    check(t.m0_Bi,Y[sn]);check(C[sn,sn],t.sigma**2)
    assert np.count_nonzero(C[sn])==len(t)
    take[r.ieq_h0_m1a]=False
    tr=np.zeros(len(Y));tr[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
    Y+=off.loc[m,'paired_offset']*tr
    C+=off.loc[m,'offset_se']**2*np.outer(tr,tr)
    W=whiten(C[np.ix_(take,take)])
    iw=np.zeros(len(Y))
    iw[h.index]=(h.method.str.startswith('ceph') & h.host.map(orders('V00')['cut']).ge(SPLIT)).astype(float)
    cal=np.zeros((len(Y),len(t)));cal[sn]=np.eye(len(sn))
    af=maskflow(hf,'native',74.)
    L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
    F=np.zeros((sum(af),X.shape[1]));F[:,r.ihub]=1;F[:,r.iabs]=-.2
    fd=f['U'][af]/74.
    M=la.solve_triangular(L,np.column_stack([F,f['alpha'][af]+5.,.2*(fd<SPLIT)]),lower=True)
    A=np.vstack([W@X[take],M[:,:-2]]);y=np.r_[W@Y[take],M[:,-2]]
    E=np.vstack([W@cal[take],np.zeros((sum(af),len(sn)))])
    check(E.T@E,np.diag(t.sigma.to_numpy()**-2),atol=1.e-7)
    w=np.r_[W@iw[take],np.zeros(sum(af))]
    b=-E@(t.D<SPLIT).astype(float).to_numpy()+np.r_[np.zeros(len(W)),M[:,-1]]
    bias=E@(t.D>=SPLIT).astype(float).to_numpy()
    it=np.zeros(len(Y))
    it[h.index]=(h.method.str.startswith('trgb')&h.host.map(orders('V00')['cut']).ge(SPLIT)).astype(float)
    trgb=np.r_[W@it[take],np.zeros(sum(af))]
    return r,t,A,y,E,b,bias,w,int(sum(fd<SPLIT)),trgb
def calc(m):
    r,t,A,y,E,b,bias,w,nflow,trgb=system(m)
    cat=features.loc[t.index];sel=selection.reindex(t.index)
    assert cat.host.equals(t.host) and t.host.loc[selection.index].equals(selection.host)
    assert set(selection.index)==set(events('BayeSN').index)
    assert np.array_equal(cat.D>=20,t.D>=20)
    rows=[]
    def test(name,steps=None,keep=None,nuis=None):
        if steps is None:steps={'b':b}
        if keep is None:keep=np.ones(len(t),bool)
        keep=np.asarray(keep,bool)
        # One free dummy per excluded calibrator removes its uncorrelated SN row exactly.
        # Distances and the other network links of that host remain in the fit.
        B=np.column_stack([A,E[:,~keep]])
        if nuis is not None:
            v=np.asarray(nuis,float).reshape(len(t),-1)[keep]
            assert np.isfinite(v).all()
            B=np.column_stack([B,E[:,keep]@(v-v.mean(axis=0))])
        C=np.column_stack([B,*steps.values()])
        q,V,chi,Q,T=qr(C,y)
        chi0=qr(B,y)[2] if steps else chi
        H=10**q[r.ihub];sH=H*(10**np.sqrt(V[r.ihub,r.ihub])-1)
        res=dict(method=m,case=name,n=int(keep.sum()),near=int(sum(keep&(t.D<SPLIT))),flow_inside=nflow,H0=H,sH0=sH,chi2=chi,gain=chi0-chi)
        for k,key in enumerate(steps,start=B.shape[1]):
            res[key]=q[k];res['s'+key]=V[k,k]**.5
        if list(steps)==['b','w']:
            res['corr_bw']=V[-1,-2]/np.sqrt(V[-1,-1]*V[-2,-2])
        if list(steps)==['b','fn','fd']:
            res['gain_step_given_groups']=qr(np.column_stack([B,*list(steps.values())[1:]]),y)[2]-chi
        if name in ['common','physical','calibrator_bias','both','groups','covariates']:
            # Compare an independent direct SVD and its covariance to the QR solve.
            u,s,v=la.svd(C,full_matrices=False)
            check(v.T@((u.T@y)/s),q,rtol=0.,atol=1.e-7)
            check((v.T/s**2)@v,V,rtol=0.,atol=1.e-7)
        rows.append(res)
        return res
    z=test('common',{});p=test('physical');a=test('calibrator_bias',{'b':bias})
    c=test('cepheid_only',{'w':w});bw=test('both',{'b':b,'w':w})
    check(bw['gain']-p['gain'],(bw['w']/bw['sw'])**2,atol=1.e-7)
    check(bw['gain']-c['gain'],(bw['b']/bw['sb'])**2,atol=1.e-7)
    # Restrict the joint model to the period-only Cepheid response aP/2
    # and L_std proportional to M_Ch^n. This is a toy prescription.
    for n in [1,-1]:
        k=-3.30*2/(15*n)
        fit=test('toy_'+str(n),{'b':b+k*w})
        l=bw['w']-k*bw['b']
        ss=np.sqrt(bw['sw']**2+k**2*bw['sb']**2-2*k*bw['sw']*bw['sb']*bw['corr_bw'])
        fit.update(k=k,perp=l,serr=ss,constraint_cost=(l/ss)**2,ratio_G=10**(fit['b']/(3.75*n)))
        check(bw['gain']-fit['gain'],(l/ss)**2,atol=1.e-7)
    # Matched responses at fixed 20 Mpc. Optional TRGB term follows Eqs 7-8 of 2512.14814.
    for n in (1,-1):
        for Bcoef in (0.,3.46,4.,4.52):
            wb=-2.5*(.65+Bcoef)
            hline=3.75*n*b+wb*w
            test('gravity_'+str(n)+'_'+str(Bcoef),{'gamma':hline})
            if Bcoef==4.:
                Q=qr(A,y)[3];P=lambda z:z-Q@(Q.T@z)
                e=P(y);l=P(hline);u=P(trgb)
                def loss(x):
                    # log of g is x. True minus published TRGB correction enters with minus sign.
                    tw=-2.5*np.log10((1.-.04663*10**(8.389*x))/(1.-.04663))
                    v=e-l*x-u*tw
                    return v@v
                res=minimize_scalar(loss,bounds=(-.06,.06),method='bounded',options={'xatol':1.e-11})
                lim=lambda x:loss(x)-res.fun-1
                rows.append(dict(method=m,case='gravity_TRGB_'+str(n),gamma=res.x,gain=e@e-res.fun,
                    low=brentq(lim,-.06,res.x),high=brentq(lim,res.x,.06)))
    near=t.host.isin(NEAR);far=t.host.isin(FAR)
    orig=t.original.to_numpy(dtype=bool)
    assert sum(orig)==42 and sum(orig&(t.D>=SPLIT))==32 and (t.loc[~orig,'D']<SPLIT).all()
    test('original42',keep=orig)
    new=test('new_offset',{'b':b,'new':E@(~orig).astype(float)})
    check(new['gain']-p['gain'],(new['new']/new['snew'])**2,atol=1.e-7)
    fn=E@near.to_numpy(dtype=float);fd=E@far.to_numpy(dtype=float)
    test('Fornax',{'b':b,'fn':fn})
    test('far3',{'b':b,'fd':fd})
    g=test('groups',{'b':b,'fn':fn,'fd':fd})
    check(g['gain_step_given_groups'],(g['b']/g['sb'])**2,atol=1.e-7)
    test('omit_six',keep=~(near|far))
    test('omit_FN',keep=~near)
    test('omit_far3',keep=~far)
    test('omit_new_FN',keep=~(near&~orig))
    for name in ['common50','measured','low']:
        keep=sel.common50.eq(True) & sel[name].eq(True)
        assert sum(keep)=={'common50':50,'measured':33,'low':24}[name]
        test(name,keep=keep)
        if name=='low':test('low_FN',{'b':b,'fn':fn},keep)
    for mass,suffix in [('mass10',''),('mass10_clean','_clean')]:
        v=cat[['c','x1',mass]]
        keep=v.notna().all(axis=1)
        test('with_properties'+suffix,keep=keep)
        test('covariates'+suffix,keep=keep,nuis=v)
        if not suffix:
            test('x1_squared',keep=keep,nuis=v.assign(x12=cat.x1**2))
            test('x1_broken',keep=keep,nuis=v.assign(hinge=np.maximum(cat.x1+1.,0.)))
    test('omit5584event',keep=t.host.ne('N5584'))
    for host in sorted(t.host.unique()):
        test('omit_'+host,keep=t.host.ne(host))
    return rows
def paired():
    t=events('Pantheon+').loc[events('BayeSN').index].copy()
    t['group']=np.select([t.D>=SPLIT,t.original],['far','near'],'additional')
    rows=[]
    for a in METH[1:]:
        q=events(a).loc[t.index]
        assert q.host.equals(t.host)
        t['diff']=t.mag-q.mag
        g=t.groupby(['host','group'])['diff'].mean().reset_index()
        for a1,a2 in [('far','near'),('far','additional'),('additional','near')]:
            x=g[g.group==a1]['diff'];y=g[g.group==a2]['diff']
            rows.append(dict(Pantheon_minus=a,group=a1,reference=a2,nh=len(x),nh_ref=len(y),
                  diff=x.mean()-y.mean(),se=np.hypot(x.sem(),y.sem())))
    pd.DataFrame(rows).to_csv(HERE/'paired_hosts.csv',index=False,float_format='%.13g')
if __name__=='__main__':
    paired()
    data=pd.DataFrame([row for m in METH for row in calc(m)])
    data.to_csv(HERE/'fixed20.csv',index=False,float_format='%.13g')
    print(data[data.case.isin(['common','physical','calibrator_bias','both','groups'])][['method','case','b','sb','w','sw','H0','sH0','gain']].round(4).to_string(index=False))
