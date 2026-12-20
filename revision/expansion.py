"""Refit the full and restricted H0 solutions at a common 20 Mpc cut. No inverse ladder."""
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.optimize import linear_sum_assignment
from scipy import linalg as la, stats
from numpy.testing import assert_allclose as check
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'null20'),str(HERE.parent/'referee')]
from network_fit import source,orders,whiten,verify
import checks as ref
def correction():
    base=HERE/'pantheon'
    if not base.exists():base=HERE.parents[1]/'references/Pantheon2026'
    a,b=[pd.read_csv(x,sep=r'\s+') for x in [base/'Pantheon+SH0ES.dat',base/'Pantheon+SH0ES_HoytFixLowZbiasCorr.dat']]
    assert a.CID.replace({'1994DRichmond':'1994D','2005df_ANU':'2005df','2008fv_comb':'2008fv'}).equals(b.CID)
    assert np.allclose(a.zHEL,b.zHEL) and np.array_equal(a.IDSURVEY,b.IDSURVEY)
    d=b.m_b_corr.to_numpy()-a.m_b_corr.to_numpy()
    r,h,t,hf,R,f=source('V00','Pantheon+')
    I,J=linear_sum_assignment(abs(hf.mb.values[:,None]-a.m_b_corr.values)+1e3*(hf.name.to_numpy()[:,None]!=a.CID.to_numpy()))
    assert np.array_equal(hf.name.to_numpy(),a.CID.to_numpy()[J])
    assert np.max(abs(hf.mb.values-a.m_b_corr.values[J]))<.000501
    assert (d!=0).sum()==114 and np.count_nonzero(d[J])==52 and not np.any(d[a.IS_CALIBRATOR==1])
    ci=la.inv(f['C']).sum(0)
    check(R['y'][r.ieq_h0_m1a]-5,ci@f['alpha']/ci.sum())
    pd.DataFrame(dict(CID=hf.name,table_row0=J,shift=d[J],weight=ci/ci.sum())).to_csv(HERE/'mass.csv',index=False)
    return ci@d[J]/ci.sum()
def study(code,update,dm,method='Pantheon+'):
    r,h,t,X,Y,C,R=ref.config(code,method,update)
    sn=r.ieq_sn1a_start+np.arange(len(t)); hf=r.ieq_h0_m1a
    near=t.host.map(orders(code)['cut']).lt(20).to_numpy()
    bias=np.zeros(len(Y));bias[sn]=1.-near.astype(float)
    step=np.zeros(len(Y));step[sn]=-near.astype(float)
    nf=4 if code=='V99' else 3 if code=='V99a' else 2
    groups={'SBF':[hf+nf-1],'maser':list(range(hf+nf,hf+nf+5))}
    if code!='V00':
        groups['II']=[hf+1];groups['EPM']=list(range(hf+nf+5,hf+nf+19))
        groups['Coma']=list(range(r.ieq_coma_start,r.ieq_coma_start+15))
        if code=='V99':groups['TF']=[hf+2]
    all_links=sum(groups.values(),[])
    variants={'all':[],**groups,'no_external':all_links}
    if 'Coma' in groups:variants['only_Coma']=[i for i in all_links if i not in groups['Coma']]
    if code=='V99':
        variants['merge_aliases']=[];variants['merge_drop_A21']=h.index[h.host.isin(['N3368','N3627'])].tolist()
        assert np.array_equal(np.flatnonzero(X[:,59]),[356]) and np.isclose(Y[356],29.63)
    if code=='V00' and method=='Pantheon+':variants['mass']=[]
    for label,delete in variants.items():
        keep=~np.isin(np.arange(len(Y)),delete)
        A=X.copy();y=Y.copy()
        if label.startswith('merge'):
            for one,two in [('M66','N3627'),('M96','N3368')]:
                i,j=[X[h.index[h.host.eq(v)][0]].argmax() for v in [one,two]]
                A[:,i]+=A[:,j];A[:,j]=0
        if label=='mass':y[hf]-=dm/5.
        W=whiten(C[np.ix_(keep,keep)])
        Z=W@A[keep];u=W@y[keep]
        q,sv,vt=la.svd(Z,full_matrices=False)
        good=sv>1e-8
        proj=q[:,good];e=u-proj@(proj.T@u)
        vals={}
        for name,B in [('base',None),('step',step),('bias',bias)]:
            P=Z if B is None else np.column_stack([Z,W@B[keep]])
            qq,ss,vv=la.svd(P,full_matrices=False);ok=ss>1.e-8
            T=(vv[ok].T/ss[ok])@qq[:,ok].T;fit=T@u
            HH=10**fit[r.ihub]
            V=T@T.T
            chi=np.linalg.norm(u-P@fit)**2
            vals[name]=e@e-chi;vals['H_'+name]=HH
            vals['sH_'+name]=HH*(10**V[r.ihub,r.ihub]**.5-1)
            if B is not None:
                vals['b_'+name]=fit[-1];vals['sb_'+name]=V[-1,-1]**.5
                d=W@B[keep];p=d-proj@(proj.T@d)
                check((p@e)**2/(p@p),vals[name],atol=1.e-7)
        if label=='no_external':check(vals['step'],vals['bias'],atol=1.e-7)
        yield dict(network=code,updated=update,method=method,omit=label,contrast=vals['step']-vals['bias'],**vals)
if __name__=='__main__':
    verify();dm=correction();print('Mean flow magnitude shift',dm)
    a=pd.DataFrame([row for code in ('V00','V99a','V99') for flag in ([False,True] if code!='V00' else [False]) for method in ('Pantheon+','SALT3') for row in study(code,flag,dm,method)])
    a.to_csv(HERE/'expansion.csv',index=False,float_format='%.13g')
    print(a.query("method=='Pantheon+'").pivot_table(index='omit',columns=['network','updated'],values='contrast').round(3).to_string())
    print(a.query("method=='Pantheon+' and omit in ['all','mass']")[['network','updated','omit','step','bias','b_step','b_bias','H_base','H_step','H_bias']].round(5).to_string(index=False))
