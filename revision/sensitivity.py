"""Host, covariance and joint calibration diagnostics on the V00 likelihood. See README for scope and usage."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la
from scipy.stats import chi2
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'revision'))
import fixed as f
import scans as sc
from dataclasses import replace
from itertools import combinations
def cohorts(m):
    r,t,A,y,E,b,bias,w,*_=f.system(m)
    orig=t.original.to_numpy(bool)
    near=(t.D<20).to_numpy()
    assert orig[~near].all()
    def weight(keep):
        X=np.column_stack([A,E[:,~keep]])
        q,V,ch,Q,T=f.qr(X,y)
        d=b-Q@(Q.T@b)
        a=d/(d@d)
        z,U,ch2,*_=f.qr(np.column_stack([X,b]),y)
        assert np.isclose(a@y,z[-1],atol=1.e-9) and np.isclose(U[-1,-1],a@a)
        return a
    o=weight(orig)
    n=weight(~(orig&near))
    allw=weight(np.ones(len(t),bool))
    cc=dict(method=m,n_orig=sum(near&orig),n_added=sum(~orig),n_far=sum(~near),b_orig=o@y,s_orig=la.norm(o),b_added=n@y,s_added=la.norm(n),rho=(n@o)/(la.norm(o)*la.norm(n)),difference=(n-o)@y,s_diff=la.norm(n-o),b_all=allw@y,se_all=la.norm(allw))
    q,V,ch,Q,T=f.qr(A,y)
    H=np.column_stack([b,bias])
    z,U,ch2,*_=f.qr(np.column_stack([A,H]),y)
    d=H-Q@(Q.T@H)
    S=(d.T@(y-A@q))/la.norm(d,axis=0)
    rho=(d[:,0]@d[:,1])/la.norm(d[:,0])/la.norm(d[:,1])
    full=(ch-ch2)
    assert np.isclose(full,(S@S-2*rho*S.prod())/(1-rho*rho))
    assert np.allclose((full-S**2)[::-1],z[-2:]**2/np.diag(U)[-2:])
    hh=10**z[r.ihub]
    vals=dict(method=m,b_pers=z[-2],se_pers=np.sqrt(U[-2,-2]),b_bias=z[-1],se_bias=np.sqrt(U[-1,-1]),correlation=-rho,common_b=z[-2:].sum(),se_common_b=np.sqrt(U[-2:,-2:].sum()),H0=hh,se_H0=hh*(10**np.sqrt(U[r.ihub,r.ihub])-1.),gain_both=full,gain_pers=S[0]**2,gain_bias=S[1]**2,add_to_pers=full-S[0]**2,p_add_to_pers=chi2.sf(full-S[0]**2,1),add_to_bias=full-S[1]**2,p_add_to_bias=chi2.sf(full-S[1]**2,1))
    return cc,vals
def reduced(m,omit,rho=0.,cluster_sigma=0.):
    """Remove SN rows only, retain their host distances and other links. V00."""
    r,t,hf,flo,X,Y,C,K,wh,wd,hosts,pos,ic=sc.rung(m)
    if rho or cluster_sigma:
        # Stellar covariance remains in the likelihood. Only SN residuals are varied.
        hosts_event=t.host.to_numpy()
        C=C.copy()
        idx=np.ix_(pos,pos)
        S=C[idx]
        assert np.allclose(S,np.diag(np.diag(S)))
        match=(hosts_event[:,None]==hosts_event[None,:]).astype(float)
        sig=np.sqrt(S.diagonal())
        group=t.host.isin(f.NEAR).to_numpy(float)
        C[idx]=S+rho*np.outer(sig,sig)*(match-np.eye(len(t)))+cluster_sigma**2*np.outer(group,group)
        la.cholesky(C[idx])
    use=~t.host.isin(omit).to_numpy()
    take=np.ones(len(Y),bool);take[ic]=False;take[pos[~use]]=False
    sub=~np.isin(hosts,omit)
    K=K[sub];hosts=hosts[sub]
    d=10**((K@Y-25)/5)
    dc=K@C@K.T
    Z=np.zeros((len(Y),len(hosts)))
    Z[pos]=-(t.host.to_numpy()[:,None]==hosts).astype(float)
    W=sc.whiten(C[np.ix_(take,take)])
    af=sc.maskflow(hf,'native',74.)
    L=la.cholesky(flo['C'][np.ix_(af,af)],lower=True)
    fd=flo['U'][af]/74.
    F=np.zeros((len(fd),X.shape[1])); F[:,r.ihub]=1.; F[:,r.iabs]=-.2
    A=np.vstack([W@X[take],la.solve_triangular(L,F,lower=True)])
    y=np.r_[W@Y[take],la.solve_triangular(L,flo['alpha'][af]+5.,lower=True)]
    q,_,chi,Q,_=sc.qr(A,y)
    mu=K@X@q
    ceiling=max(d.max(),np.max(10**((mu+9*np.sqrt(dc.diagonal())-25)/5)))
    g=np.unique(fd[fd<=ceiling])
    B=la.block_diag(W@Z[take],la.solve_triangular(L,.2*(fd[:,None]==g),lower=True))
    U=B-Q@(Q.T@B);G=U.T@U;s=U.T@(y-A@q)
    cs=U[:len(W)].T@W@C[take]@K.T
    return sc.sim.Experiment(m,'removed',d,g,s,G,mu,cs,dc,chi,len(y)-len(q),int(use.sum()),int(((-Z[pos]@(d<20))>0).sum()))

def risk(m,seed,n):
    _,t,A,y,E,bcol,*_=f.system(m)
    X=np.column_stack([A,bcol])
    a,V,_,Q,T=f.qr(X,y)
    # Work in the span of the projected 55 SN columns for efficient draws.
    R=E-Q@(Q.T@E)
    Ev=la.qr(R,mode='economic')[0]
    D0=Ev.T@R
    influence=T[-1]@Q.T@E
    def groups(near,names):
        hosts=sorted(t.host[(t.D<20)==near].unique())
        triplets=list(combinations(hosts,3))
        k=triplets.index(tuple(sorted(names)))
        W=np.array([[h in tri for h in hosts] for tri in triplets],dtype=float).T
        Z=(t.host.to_numpy()[:,None]==hosts).astype(float)@W
        U=D0@Z
        norm=la.norm(U,axis=0)
        return U/norm,(influence@Z)/norm,k,Z[:,k]
    U,l,i,u0=groups(True,['N1316','N1404','N1365'])
    B,r,j,v0=groups(False,['N5468','N5584','N2525'])
    b=f.qr(np.column_stack([X,E@u0,E@v0]),y)[0][-3]
    obs=Ev.T@(y-X@a)
    def both(x,z,c,u,v):
        # Rows indexed by realization, columns indexed by candidate group if needed.
        return a[-1]-(u*(x-c*z)+v*(z-c*x))/(1-c*c)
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
    rep=f.qr(np.column_stack([X,E@t.host.isin(near).to_numpy(float),E@t.host.isin(far).to_numpy(float)]),y)[0][-3]
    assert np.isclose(bhat,rep)
    cnt=np.zeros(6,dtype=int)
    for start in range(0,n,512):
        k=min(512,n-start)
        z=rng.standard_normal((k,len(obs)))
        x1=z@U;x2=z@B
        p1=x1*l;p2=x2*r
        ii=p1.argmax(1);jj=p2.argmax(1)
        ix=np.arange(k)
        sel=both(x1[ix,ii],x2[ix,jj],(U[:,ii]*B[:,jj]).sum(0),l[ii],r[jj])
        held=both(x1[:,i,None],x2,rho,l[i],r)
        pre=held[:,j]
        cnt+=[(abs(pre)<=abs(b)).sum(),(np.min(abs(held),axis=1)<=abs(b)).sum(),
              (abs(sel)<=abs(b)).sum(),(sel<=b).sum(),(np.abs(sel)<=abs(bhat)).sum(),(sel<=bhat).sum()]
    return dict(method=m,b0=a[-1],b_after=b,near_sets=len(l),far_sets=len(r),
                near_at_least_as_influential=int(np.sum(w1>=w1[i])),
                far_at_least_as_influential=int(np.sum(w2>=w2[j])),
                matched_b=bhat,near=" ".join(near),far=" ".join(far),seed=seed,matched_abs=cnt[4]/n,matched_drop=cnt[5]/n,n=n,fixed_groups_close=cnt[0]/n,Fornax_plus_any_three_far_close=cnt[1]/n,
                separately_selected_close=cnt[2]/n,separately_selected_same_drop_or_more=cnt[3]/n)

if __name__=='__main__':
    def out(items,name):
        df=pd.DataFrame(items);df.to_csv(here/(name+'.csv'),index=False,float_format='%.12g')
        print(df.round(5).to_string(index=False),flush=True)
    cc,aa=zip(*(cohorts(m) for m in f.METH))
    out(cc,'cohorts');out(aa,'branches')
    runs=[];cov=[]
    for i,m in enumerate(f.METH):
        x=reduced(m,[])
        x0=sc.experiment(m)[0]
        np.testing.assert_allclose(x0.s,x.s,atol=1.e-8)
        row=sc.profile(x,'complete',0,0)[0]
        assert abs(row['b']-cc[i]['b_all'])<1.e-7
        runs.append(row)
        y=reduced(m,f.NEAR+f.FAR)
        rec,curve=sc.profile(y,'six_removed',626300+i,100000)
        e=curve.loc[(curve.lo<23.1)&(curve.hi>=23.1)].iloc[0]
        rec.update(b_23=e.b,se_23=e.se,gain_23=e.gain)
        runs.append(rec)
        print(m,'scanned',flush=True)
        if i<2:
            for j,(rho,tau) in enumerate([(0.25,0.),(.5,0.),(0.,.05)]):
                v=reduced(m,[],rho,tau)
                res=sc.profile(v,'covariance_sensitivity',681500+10*i+j,150000)[0]
                res.update(rho=rho,cluster_sd=tau)
                cov.append(res)
            y=replace(x,mu0=25+5*np.log10(x.d))
            runs.append(sc.profile(y,'stellar_centers',626400+i,200000)[0])
    out(runs,'sensitivity_scans')
    out(cov,'covariances')
    out([risk(m,926404+i,50000) for i,m in enumerate(f.METH[:2])],'groups')
