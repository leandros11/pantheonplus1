"""Check post-selection risk for two groups of 3 hosts with the 20 Mpc step held fixed."""
from pathlib import Path
import sys
TARGET=Path(__file__).resolve().parent
sys.path.insert(0,str(TARGET.parent/'null20'))
from controls import *
from itertools import combinations
def risk(m,seed,n):
    t,y,S,*_=direct_data(m,CASE)
    X=np.column_stack([np.ones(len(t)),t.D.to_numpy()>=20])
    a,V,T=gls(y,X,S)
    L=la.cholesky(S,lower=True)
    A=la.solve_triangular(L,X,lower=True)
    Q=la.qr(A,mode='economic')[0]
    def groups(near,names):
        hosts=sorted(t.host[(t.D<20)==near].unique())
        triplets=list(combinations(hosts,3))
        k=triplets.index(tuple(sorted(names)))
        W=np.array([[h in tri for h in hosts] for tri in triplets],dtype=float).T
        Z=(t.host.to_numpy()[:,None]==hosts).astype(float)@W
        D=la.solve_triangular(L,Z,lower=True)
        U=D-Q@(Q.T@D)
        norm=la.norm(U,axis=0)
        return U/norm,(T[1]@Z)/norm,k,Z[:,k]
    U,l,i,u0=groups(True,['N1316','N1404','N1365'])
    B,r,j,v0=groups(False,['N5468','N5584','N2525'])
    b=gls(y,np.column_stack([X,u0,v0]),S)[0][1]
    obs=la.solve_triangular(L,y-X@a,lower=True)
    def both(x,z,c,u,v):
        # Rows indexed by realization, columns indexed by candidate group if needed.
        return a[1]-(u*(x-c*z)+v*(z-c*x))/(1-c*c)
    assert abs(both(obs@U[:,i],obs@B[:,j],U[:,i]@B[:,j],l[i],r[j])-b)<1.e-10
    # Conditional on the original fitted constant and step, the residual projection
    # is ancillary and has the same distribution for every true step magnitude.
    rng=np.random.default_rng(seed)
    rho=U[:,i]@B
    w1=(obs@U)*l;w2=(obs@B)*r
    ii=w1.argmax(); jj=w2.argmax()
    bhat=both(obs@U[:,ii],obs@B[:,jj],U[:,ii]@B[:,jj],l[ii],r[jj])
    near=list(combinations(sorted(t.host[t.D<20].unique()),3))[ii]
    far=list(combinations(sorted(t.host[t.D>=20].unique()),3))[jj]
    rep=gls(y,np.column_stack([X,t.host.isin(near).to_numpy(float),t.host.isin(far).to_numpy(float)]),S)[0][1]
    assert np.isclose(bhat,rep)
    cnt=np.zeros(6,dtype=int)
    for start in range(0,n,512):
        k=min(512,n-start)
        z=rng.standard_normal((k,len(y)))
        x1=z@U;x2=z@B
        p1=x1*l;p2=x2*r
        ii=p1.argmax(1);jj=p2.argmax(1)
        ix=np.arange(k)
        sel=both(x1[ix,ii],x2[ix,jj],(U[:,ii]*B[:,jj]).sum(0),l[ii],r[jj])
        held=both(x1[:,i,None],x2,rho,l[i],r)
        pre=held[:,j]
        cnt+=[(abs(pre)<=abs(b)).sum(),(np.min(abs(held),axis=1)<=abs(b)).sum(),
              (abs(sel)<=abs(b)).sum(),(sel<=b).sum(),(np.abs(sel)<=abs(bhat)).sum(),(sel<=bhat).sum()]
    return dict(method=m,b0=a[1],b_after=b,near_sets=len(l),far_sets=len(r),
                near_at_least_as_influential=int(np.sum(w1>=w1[i])),
                far_at_least_as_influential=int(np.sum(w2>=w2[j])),
                matched_b=bhat,near=" ".join(near),far=" ".join(far),seed=seed,matched_abs=cnt[4]/n,matched_drop=cnt[5]/n,n=n,fixed_groups_close=cnt[0]/n,Fornax_plus_any_three_far_close=cnt[1]/n,
                separately_selected_close=cnt[2]/n,separately_selected_same_drop_or_more=cnt[3]/n)
if __name__=='__main__':
    df=pd.DataFrame([risk(m,SEED+300+i,50000) for i,m in enumerate(METH[:2])])
    print(df.to_string(index=False))
    df.to_csv(TARGET/'extended_groups.csv',index=False,float_format='%.13g')
