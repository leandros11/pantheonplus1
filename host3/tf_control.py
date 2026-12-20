"""V99, V99a Pantheon+ check, with or without the three-host JAGB update.

Run from SH0ES_audit as python host3/tf_control.py. Both models use exactly
the same stellar partition. We hold the sharp boundary at 20 Mpc for the
quoted parameters. The maximum over all partitions is a separate diagnostic.
No external scale prior. Reported errors are conditional GLS errors.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg as la
from fit import P, source, orders, whiten, off, jagb, inside_edges, idx

def solve(code,updated):
    m='Pantheon+'
    r,h,s,hf,R,f=source(code,m)
    X,Y,C=[R[k].copy() for k in ('A','y','C')]
    d=s.host.map(orders('V99')['cut']).to_numpy()
    assert np.allclose(d,s.host.map(orders(code)['cut']).to_numpy())
    assert len(d)==55 and s.host.nunique()==47 and sum(d<20)==23
    # The release flow compression is exact for these sharp steps. Coma and
    # all Hubble-flow SNe are treated as far, without overlapping calibrators.
    assert not (hf.in_cal|hf.in_coma).any() and np.min(f['U']/74.)>max(d)
    assert off.loc[m,'paired_offset']==off.loc[m,'offset_se']==0.
    i=r.ieq_sn1a_start+np.arange(len(s))
    assert np.allclose(Y[i],s.m0_Bi) and np.allclose(X[i,r.iabs],1)
    if updated:
        # Same non-maser common mode and anchor as host3/fit.py, case li_all.
        jref=jagb.query("kind=='JAGB2'").set_index('host')
        old=h.index[(h.method=='jagb_jwst')&(h.source=='SH0ES')].to_numpy()
        j=h.index[h.host.eq('N5584') & h.method.eq('jagb_jwst')].item()
        assert j in old and abs(Y[j]-jref.loc['N5584','mu'])<1e-10
        C[j,j]=.032**2+jref.loc['N5584','sigma']**2
        for k,name in enumerate(['N5468','N2525']):
            assert not h.loc[old,'host'].eq(name).any()
            j=h.index[h.host.eq(name)&h.anchor.eq('N4258')&h.method.eq('ceph_hst')].item()
            v=np.zeros(len(Y))
            v[h.index[h.anchor.eq('N4258')]]=.032**2
            v[old]+=.05**2
            if k:v[-k:]=.032**2+.05**2
            var=.032**2+jref.loc[name,'sigma']**2
            C=np.block([[C,v[:,None]],[v[None,:],np.array([[var]])]])
            Y=np.r_[Y,jref.loc[name,'mu']]
            X=np.vstack([X,X[j]])
    W=whiten(C);A=W@X;y=W@Y
    # Independent SVD rather than the QR implementation used in the scans.
    U,S,Vt=la.svd(A,full_matrices=False)
    assert S[-1]>1.e-9*S[0]
    L=(Vt.T/S)@U.T;theta=L@y
    resid=y-A@theta;chi=resid@resid
    e=inside_edges(d);j=idx(e,20.)
    records=[]
    for hypothesis in ['common','physical','calibrator_bias']:
        info=dict(network=code,update='li_all' if updated else 'original',
                  model=hypothesis,calibrators=len(s),hosts=s.host.nunique(),tf_rows=r.ntf,
                  n_eq=len(C),rank=len(W),dof0=len(y)-len(theta))
        if hypothesis=='common':
            q=theta;var=L[r.ihub]@L[r.ihub]
        else:
            z=np.zeros((len(Y),len(e)-1))
            z[i]=-(d[:,None]<e[None,1:]).astype(float)
            if hypothesis=='calibrator_bias':z[i]+=1.
            B=W@z
            Bp=B-U@(U.T@B)
            I=(Bp*Bp).sum(0)
            b=(resid@Bp)/I
            gain=b*b*I
            g=gain.argmax()
            # Refit the 20 Mpc case directly and compare with score projection.
            Z=np.column_stack([A,B[:,j]])
            q=la.lstsq(Z,y,lapack_driver='gelsy')[0]
            cov=la.inv(Z.T@Z)
            var=cov[r.ihub,r.ihub]
            assert abs(chi-np.linalg.norm(y-Z@q)**2-gain[j])<1.e-8
            assert np.allclose([q[-1],cov[-1,-1]],[b[j],1./I[j]])
            info.update(step20=b[j],se20=1./np.sqrt(I[j]),gain20=gain[j],
                        best_lo=e[g],best_hi=e[g+1],best_gain=gain[g],best_b=b[g],best_se=I[g]**(-.5))
            if hypothesis=='physical':
                # Exploratory offsets on the SN rows only. Groups were selected
                # after looking at residuals. The conditional SE ignores selection.
                G=np.zeros((len(Y),2))
                G[i,0]=s.host.isin(['N1316','N1365','N1404']).astype(float)
                G[i,1]=s.host.isin(['N5468','N5584','N2525']).astype(float)
                assert np.all(G.sum(0)==[6,4])
                E=np.column_stack([Z,W@G])
                c=la.lstsq(E,y,lapack_driver='gelsy')[0]
                v=la.inv(E.T@E)
                # Independent check after projecting away all baseline columns.
                D=E[:,-3:]
                Dp=D-U@(U.T@D)
                v2=la.inv(Dp.T@Dp)
                assert np.allclose(v2@Dp.T@resid,c[-3:])
                assert np.allclose(v2,v[-3:,-3:])
                info.update(step20_groups=c[-3],se20_groups=v[-3,-3]**.5,
                            fornax_offset=c[-2],far_group_offset=c[-1])
        h0=10**q[r.ihub]
        info.update(H0=h0,sH0=h0*(10**np.sqrt(var)-1))
        records.append(info)
    if not updated:
        assert np.isclose(records[0]['H0'],r.H0,rtol=1.e-9)
        oldfit=pd.read_csv(P.parent/'full_H0DN'/'robustness.csv')
        row=oldfit.query("network==@code and method==@m and IDL==False").iloc[0]
        assert abs(records[1]['best_gain']-row.bestB1_gain)<1e-7
    if code=='V99':
        oldfit=pd.read_csv(P/'refits.csv')
        case=records[0]['update']
        row=oldfit.query("method==@m and model==@code and case==@case").iloc[0]
        assert np.allclose([records[0]['H0'],records[1]['H0'],records[1]['step20'],records[1]['se20']],
                           [row.H,row.Hstep,row.b,row.se],rtol=1.e-9)
    return records

if __name__=='__main__':
    rows=[row for net in ['V99','V99a'] for upd in [False,True] for row in solve(net,upd)]
    out=pd.DataFrame(rows)
    out.to_csv(P/'tf_control.csv',index=False,float_format='%.13g')
    print(out[['network','update','model','H0','sH0','step20','se20','gain20','best_lo','best_hi','best_gain']].round(5).to_string(index=False))
