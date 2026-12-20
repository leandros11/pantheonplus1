"""Fixed-membership response of the fitted coefficient to displacement of the input rows.
The near/far assignment is frozen at the V00 20 Mpc labels throughout these local tests.
Distinct estimands include a direct contrast, a counterfactual correction to data and a 
fitted stellar zero point with intrinsic b fixed to zero. No physical change is assumed.
"""
from fornax import *
from checks_v00 import mat
def run():
    rows=[]
    for m in METHODS:
        r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        far=d>=20.
        b=Z@(np.r_[d,fg]<20.)
        F=E@H@far;N=E@H@(~far)
        path=Path('full_H0DN/inputs');hp=pd.read_csv(path/('V00_'+r.tag+'_host.csv')); z=np.load(path/('V00_'+r.tag+'.npz'))
        keep=np.arange(len(z['y']))!=r.ieq_h0_m1a
        W=mat(z['C'][np.ix_(keep,keep)])
        assert np.allclose(W@z['y'][keep],y[:len(W)])
        def stellar(use):
            e=np.zeros(len(keep));e[:len(hp)]=use
            return np.r_[W@e[keep],np.zeros(len(y)-len(W))]
        rows_far=hp.host.isin(hosts[far])
        D=stellar(rows_far)
        assert np.allclose(stellar(hp.method.str.startswith('ceph')&rows_far),w)
        full=np.c_[A,b]
        v,V,c=solve(full,y)
        B=np.linalg.pinv(full)[-1]
        assert abs(B@y-v[-1])<1e-8
        assert np.isclose(B@A[:,r.iabs],0.)
        # A change in the standardized apparent magnitude of all calibrators relative to the flow.
        response=B@(F+N)
        assert np.isclose(solve(full,y+.05*(F+N))[0][-1]-v[-1],response*.05)
        # Add delta to each stellar distance measurement of a distant calibrator host.
        correction=-v[-1]/(B@D)
        assert abs(solve(full,y+correction*D)[0][-1])<1.e-8
        left=solve(full,y+.111*D)[0][-1]
        # Fit an underestimate u (published modulus = true modulus minus u).
        q,R,ch=solve(np.c_[A,-D],y)
        qb,Rb,chb=solve(np.c_[A,F],y)
        assert np.allclose([ch,q[-1],q[r.ihub],R[-1,-1]],[chb,qb[-1],qb[r.ihub],Rb[-1,-1]])
        u=q[-1]
        rows.append(dict(method=m,n_far_stellar=int(sum(rows_far)),b_orig=v[-1],dm_near=B@N,dm_far=B@F,
                dm_all_cal=response,dm_all_cal_and_flow=B@A[:,r.iabs],dmu_far=B@D,
                b_after_0p111=left,zero_estimator_delta=correction,zero_estimator_ratio=10**(correction/5.),
                fitted_underestimate=u,se_fitted=R[-1,-1]**.5,fitted_ratio=10**(u/5.),H_fitted=10**q[r.ihub]))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'response.csv',index=False)
    print(out.round(6).to_string(index=False))
if __name__=="__main__":run()
