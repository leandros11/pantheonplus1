"""Reference for the influence of choosing a group. This is an artificial search over
four-host subsets, not the historical selection function or a test of cluster membership.
The 20 Mpc labels and fitted step coefficients are held fixed (as in Sec. IV B).
Gaussian errors are drawn in the residual space of the fitted one-step model.
"""
from fornax import *
from scipy import linalg as la
from itertools import combinations
def run(N=50000):
    data=[]
    for j,m in enumerate(METHODS[:2]):
        r,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        b=Z@(np.r_[d,fg]<20.)
        X=np.c_[X,b]
        near=d<20.
        Q=la.orth(X)
        S=(E@H)[:,near]
        U=S-Q@(Q.T@S)
        resid=y-Q@(Q.T@y)
        M=U.T@U
        obs=U.T@resid
        L=la.qr(U,mode='economic')[1].T
        assert np.allclose(L@L.T,M)
        # A standardized residual score for every possible 4-host offset.
        idx=np.array(list(combinations(range(sum(near)),4)))
        A=np.zeros((len(idx),sum(near)))
        A[np.arange(len(idx))[:,None],idx]=1
        F=np.isin(hosts[near],FHOSTS)
        match=np.flatnonzero((A==F).all(1)).item()
        nSN=A@H[:,near].sum(axis=0)
        nT=A@T[near]
        norm=((A@M)*A).sum(1)**.5
        W=A/norm[:,None]
        scores=W@obs
        z=scores[match]
        assert z<0
        assert np.isclose(z*z,solve(X,y)[2]-solve(np.c_[X,S@F],y)[2])
        for k,sub in enumerate([np.ones(len(A),bool),nSN==7,(nSN==7)&(nT==3)]):
            arr=W[sub]@L
            ref=scores[sub]
            limit=np.max(np.abs(ref))
            seed=441400+j
            rng=np.random.default_rng(seed)
            hits=hitsF=0
            for i in range(0,N,512):
                draw=rng.standard_normal((min(N-i,512),len(L)))@arr.T
                mx=np.max(np.abs(draw),axis=1)
                hits+=np.sum(mx>=limit)
                hitsF+=np.sum(mx>=abs(z))
            data.append(dict(method=m,set=['all_4','seven_events','seven_events_three_T'][k],
                nsets=sum(sub),Fornax_z=z,Fornax_gain=z*z,obs_best_gain=limit**2,
                rank=(abs(ref)>=abs(z)-1e-10).sum(),N=N,seed=seed,
                hits_at_F=hitsF,prob_any_at_F=(hitsF+1)/(N+1),
                hits_at_best=hits,prob_any_at_best=(hits+1)/(N+1)))
    out=pd.DataFrame(data)
    print(out.round(6).to_string(index=False))
    out.to_csv(OUT/'subsets.csv',index=False)
if __name__=="__main__":run(int(sys.argv[1]) if len(sys.argv)>1 else 50000)
