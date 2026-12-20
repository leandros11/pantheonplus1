"""Additional least-squares checks for the 20 Mpc analysis.
Run from the root of the unpacked computational supplement.
Uses the supplement for data loading and order operators. Does not run the manuscript's scan fitter.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la, stats
sys.path[:0]=[str(Path.cwd()/'revision'),str(Path.cwd())]
import scans as sc
import fixed as fx
out=Path(__file__).resolve().parent
def getfit(m,case):
    """Use V00 stellar data. Replace the original 42 events and/or Hubble flow in the specified tests."""
    r,t,hf,f,X,Y,C,K,wh,wd,hosts,pos,ic=sc.rung(m)
    d=10**((K@Y-25)/5)
    assert np.min(f['U']/74.)>max(d) # applies to both SALT reductions here
    keep=np.arange(len(Y))!=ic
    full=case.startswith('R22')
    if full:
        assert m=='Pantheon+'
        keep[pos[t.original.to_numpy()]]=False
    Z=np.zeros((len(Y),len(hosts)))
    Z[pos]=-(t.host.to_numpy()[:,None]==hosts).astype(float)
    # H0DN network excluding the SN flow intercept. Verify independent SN rows.
    assert not np.count_nonzero(C[np.ix_(keep,~keep)])
    W=sc.whiten(C[np.ix_(keep,keep)])
    A=W@X[keep]; y=W@Y[keep]; B=W@Z[keep]
    Dnoise=K@C[:,keep]@W.T
    assert np.allclose(Dnoise@Dnoise.T,K@C@K.T,atol=1.e-10)
    flow=np.zeros((len(f['alpha']),X.shape[1]))
    flow[:,r.ihub]=1.;flow[:,r.iabs]=-.2
    fy=f['alpha']+5.;fc=f['C']
    assert sc.maskflow(hf,'native',74.).all()
    if full:
        ys,L,Cs=sc.ph.load()
        # Riess et al. release uses 77 correlated light curve rows in the 37 original hosts.
        # The 277 flow rows have prediction M_B-5log10(H0) and are all beyond the calibrator range.
        ii=np.r_[3130:3207]; jj=np.r_[3215:3492]
        hx=L[ii,:37]; names=np.array(sc.ph.HOSTS)
        assert np.all(hx.sum(1)==1) and np.all(L[ii,42]==1)
        assert np.all(L[jj,42]==1) and np.all(L[jj,46]==-1)
        assert len(jj)==len(flow) and len(ii)==77
        assert set(names)==set(t.host[t.original]) and (~t.original).sum()==13
        ca=[]; cb=[]
        for i,k in enumerate(names):
            use=t.host.to_numpy()==k
            assert np.allclose(X[pos[use]],X[pos[use][0]])
            assert abs(ys[ii][hx[:,i]==1].mean()-t.m0_Bi[use].mean())<.035
            ca.append(X[pos[use][0]]);cb.append(Z[pos[use][0]])
        p=np.r_[ii,jj]
        C1=Cs[np.ix_(p,p)]
        if case=='R22_cal_only':
            C1=la.block_diag(C1[:len(ii),:len(ii)],25*fc)
            yi=np.r_[ys[ii],-5*fy]
        else:
            yi=ys[p]
            if case=='R22_uncoupled':
                C1[:len(ii),len(ii):]=0.; C1[len(ii):,:len(ii)]=0.
        x1=np.vstack([hx@np.array(ca),-5*flow])
        z1=np.vstack([hx@np.array(cb),np.zeros((len(jj),len(hosts)))])
    else:
        C1=fc;yi=fy;x1=flow; z1=np.zeros((len(fy),len(hosts)))
    L=la.cholesky(C1,lower=True)
    def whi(u):return la.solve_triangular(L,u,lower=True)
    A=np.vstack([A,whi(x1)]); y=np.r_[y,whi(yi)]; B=np.vstack([B,whi(z1)])
    Dnoise=np.pad(Dnoise,((0,0),(0,len(yi))))
    theta=la.lstsq(A,y)[0]
    Q=la.orth(A)
    assert Q.shape[1]==A.shape[1]
    P=lambda x:x-Q@(Q.T@x)
    U=P(B);s=U.T@P(y);G=U.T@U
    center=K@X@theta
    assert np.max(abs(25+5*np.log10(d)-Dnoise@y))<2.e-8
    ordered=np.sort(d)
    cut=ordered[1:]
    S=(d[:,None]<cut).astype(float)
    scores=s@S; inf=np.sum(S*(G@S),axis=0)
    gains=scores**2/inf
    j=np.searchsorted(cut,20); k=gains.argmax()
    fits={}
    for i in [j,k]:
        X2=np.column_stack([A,B@S[:,i]])
        v=la.lstsq(X2,y)[0]
        ch=la.norm(P(y))**2-la.norm(y-X2@v)**2
        assert abs(ch-gains[i])<1.e-7 and abs(v[-1]-scores[i]/inf[i])<1.e-7
        fits[i]=10**v[r.ihub]
    offsets=Dnoise@Q
    muC=Dnoise@Dnoise.T
    common=dict(method=m,model=case,b20=scores[j]/inf[j],se20=inf[j]**-.5,H0_constant=10**theta[r.ihub],H0_persistent=fits[j],G20=gains[j],Gmax=gains[k],D_low=ordered[k],D_high=ordered[k+1],bmax=scores[k]/inf[k],semax=inf[k]**-.5)
    extra=[]
    # Alternative linear models on the same data. The covariate applies only to calibrators.
    # The indicator masks and the five parameter lists are specified below.
    h=sc.source('V00',m)[1]
    if case=='V00':
        both=np.array([h.loc[h.host==host,'ceph'].nunique()==2 for host in hosts])
        assert both.sum()==20
        only_c=np.array([h.loc[h.host==host,'ceph'].all() for host in hosts])
        only_t=~both & ~only_c
        masks={'none':[], 'Fornax6':[np.isin(hosts,fx.NEAR)],'far4':[np.isin(hosts,fx.FAR)],'both_groups':[np.isin(hosts,fx.NEAR),np.isin(hosts,fx.FAR)],'indicator_mix':[only_c,only_t]}
        for label,ms in masks.items():
            Bn=np.array(ms,float).T if ms else np.zeros((len(hosts),0))
            A1=np.column_stack([A,B@Bn])
            Q1=la.orth(A1)
            for i in [j,k]:
                u=B@S[:,i];u-=Q1@(Q1.T@u)
                extra.append(dict(method=m,nuisance=label,cut=20 if i==j else 23.1,b=u@y/(u@u),se=la.norm(u)**-1,gain=(u@y)**2/(u@u),base_gain=la.norm(P(y))**2-la.norm(y-Q1@(Q1.T@y))**2))
    return common,(s,G,center,U.T@Dnoise.T,muC,offsets@offsets.T,hosts,d),extra

def calibrate(info,parts,N,seed,conditional=False):
    """Direct Gaussian draws of profiled scores and ordering errors. Re-sort the hosts per draw."""
    s,G,cen,cross,muC,fitC,hosts,d=parts
    n=len(hosts)
    J=np.block([[G,cross],[cross.T,muC-fitC if conditional else muC]])
    ev,v=la.eigh(J)
    assert ev.min()>-1.e-8
    T=v[:,ev>1.e-11]*np.sqrt(ev[ev>1.e-11])
    assert np.max(np.abs(T@T.T-J))<1.e-8
    rng=np.random.default_rng(seed)
    hit=fix=0
    # Compute cumulative information as we add each galaxy in the remeasured order.
    # The matrix contribution of the galaxy added at position j is its diagonal
    # plus twice the sum of its covariances with galaxies already in the near set.
    ii,jj=np.triu_indices(n,1)
    sig=np.sqrt(np.maximum(np.diag(muC)[:,None]+np.diag(muC)[None,:]-2*muC,0))
    vary=abs(cen[ii]-cen[jj])<=10*sig[ii,jj]
    far=np.where(cen[ii]<cen[jj],jj,ii)
    base=np.diag(G)+np.bincount(far[~vary],2*G[ii[~vary],jj[~vary]],minlength=n)
    ii=ii[vary];jj=jj[vary]
    for i in range(0,N,2048):
        z=rng.standard_normal((min(N-i,2048),T.shape[1]))@T.T
        mus=z[:,n:]+cen
        rank=np.argsort(mus,axis=1)
        incr=np.broadcast_to(base,mus.shape).copy()
        for u,w in zip(ii,jj):
            lt=mus[:,u]<mus[:,w]
            incr[:,w]+=2*G[u,w]*lt
            incr[:,u]+=2*G[u,w]*(~lt)
        scum=np.take_along_axis(z[:,:n],rank,axis=1).cumsum(axis=1)[:,:-1]
        den=np.take_along_axis(incr,rank,axis=1).cumsum(axis=1)[:,:-1]
        gains=scum**2/den
        if not i:
            for j in range(10):
                H=(mus[j,:,None]<mus[j,rank[j,1:]]).astype(float)
                assert np.allclose(np.sum(H*(G@H),axis=0),den[j],rtol=1.e-9)
        k=(mus<25+5*np.log10(20.)).sum(axis=1)-1
        fix+=np.count_nonzero(gains[np.arange(len(k)),k]>=info['G20'])
        hit+=np.count_nonzero(gains.max(1)>=info['Gmax'])
    return dict(info,conditional=conditional,seed=seed,N=N,n20=fix,nmax=hit,p20=(fix+1)/(N+1),pscan=(hit+1)/(N+1),mc_se=np.sqrt((hit/N)*(1-hit/N)/N))

if __name__=='__main__':
    items=[];group=[]
    for i,(m,tag) in enumerate([('Pantheon+','V00'),('SALT3','V00'),('Pantheon+','R22_cal_only'),('Pantheon+','R22_uncoupled'),('Pantheon+','R22_joint')]):
        W,parts,add=getfit(m,tag);group.extend(add)
        for cond in ([False,True] if tag=='V00' else [False]):
            row=calibrate(W,parts,100000,81752+10*i+int(cond),cond)
            items.append(row)
            print(m,tag,cond,*[round(row[l],6) for l in ['b20','se20','G20','Gmax','D_low','D_high','H0_constant','pscan','mc_se']],flush=True)
    pd.DataFrame(items).to_csv(out/'covariance_check.csv',index=False)
    pd.DataFrame(group).to_csv(out/'covariate_check.csv',index=False)
