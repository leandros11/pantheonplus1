"""V00, no IDL. Repeat both distance searches under two fitted hypotheses.
Run from the root of SH0ES_audit. Inputs match network_fit.py, without JAGB additions.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from network_fit import (METHODS, verify, source, prepare, fit, qr, orders, whiten, off, maskflow)
from numpy.testing import assert_allclose as check
CAP = 90.
LOW = 7.4

def terms(m):
    # Recover the linear operators for the two step columns and the stellar ordering.
    z=prepare('V00',m,False)
    r,h,s,hf,R,f=source('V00',m)
    X,Y,C=R['A'].copy(),R['y'].copy(),R['C'].copy()
    keep=np.arange(len(Y))!=r.ieq_h0_m1a
    t=np.zeros(len(Y));t[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
    Y+=off.loc[m,'paired_offset']*t
    C+=off.loc[m,'offset_se']**2*np.outer(t,t)
    sn=np.arange(len(s))+r.ieq_sn1a_start
    wh=np.flatnonzero(h.ceph.to_numpy())
    gs=np.asarray(s.host.unique());gw=np.asarray(h.host.iloc[wh].unique())
    both=np.unique(np.r_[gs,gw])
    ib,iw=np.searchsorted(both,gs),np.searchsorted(both,gw)
    af=maskflow(hf,'native',74.)
    fd=f['U'][af]/74.
    fg=np.unique(fd[fd<CAP])
    Z=np.zeros((len(Y),len(gs)+len(fg)+len(gw)))
    Z[sn,:len(gs)]=-(s.host.to_numpy()[:,None]==gs).astype(float)
    Z[wh,-len(gw):]=(h.host.iloc[wh].to_numpy()[:,None]==gw).astype(float)
    F=np.zeros((len(fd),Z.shape[1]))
    F[:,len(gs):len(gs)+len(fg)]=.2*(fd[:,None]==fg)
    L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
    W=whiten(C[np.ix_(keep,keep)])
    Z=np.vstack([W@Z[keep],la.solve_triangular(L,F,lower=True)])
    est=np.zeros((len(both),len(Y)))
    for sel in (wh,np.arange(len(h))):
        names=h.host.iloc[sel].to_numpy()
        un=np.unique(names)
        E=(names[:,None]==un).astype(float)
        T=whiten(C[np.ix_(sel,sel)])
        left=la.pinv(T@E)@T
        for j,k in enumerate(both):
            if k in un and not est[j].any():est[j,sel]=left[np.searchsorted(un,k)]
    d=orders('V00')['cut'].loc[both].to_numpy()
    check(10**((est@Y-25)/5.),d,atol=1.e-7,rtol=0.)
    est_noise=np.column_stack([est@C[:,keep]@W.T,np.zeros((len(both),len(fd)))])
    check(est_noise@est_noise.T,est@C@est.T,atol=1e-9)
    db=np.r_[d[ib],fg];dw=d[iw]
    K=Z@la.block_diag((db[:,None]<z['eb'][1:]).astype(float),(dw[:,None]>=z['ew'][1:]).astype(float))
    check(K,z['K'],atol=1e-7,rtol=0.)
    return z, Z, est_noise, est@X, ib, iw, fg, d

def search(S,G,d,ib,iw,fg):
    # Sort anew in every mock. SN hosts set the allowed range. Flow rows at
    # fixed distance can introduce extra splits within that range.
    ds=d[:,ib];dc=d[:,iw]
    db=np.column_stack([ds,np.broadcast_to(fg,(len(d),len(fg)))])
    n=db.shape[1]
    u=np.argsort(db,axis=1);v=np.argsort(-dc,axis=1)
    bs=np.take_along_axis(db,u,axis=1);ws=np.take_along_axis(dc,v,axis=1)
    okb=(bs[:,1:]>LOW)&(bs[:,:-1]<CAP)&(bs[:,:-1]>=ds.min(1)[:,None])&(bs[:,1:]<=ds.max(1)[:,None])
    okw=(ws[:,:-1]>LOW)&(ws[:,1:]<CAP)
    k=u[:,:-1];l=v[:,:-1]+n
    def sums(idx):
        Y=G[idx[:,:,None],idx[:,None,:]]
        return (2*np.tril(Y).sum(axis=2)-np.diagonal(Y,axis1=1,axis2=2)).cumsum(axis=1)
    a=sums(k);b=sums(l)
    cross=G[k[:,:,None],l[:,None,:]].cumsum(axis=1).cumsum(axis=2)
    assert a.min()>1e-10 and b.min()>1e-10
    p=np.take_along_axis(S,k,axis=1).cumsum(1)/np.sqrt(a)
    w=np.take_along_axis(S,l,axis=1).cumsum(1)/np.sqrt(b)
    rho=cross/np.sqrt(a[:,:,None]*b[:,None,:])
    assert np.max(abs(rho))<1.-1.e-9
    gain=p[:,:,None]**2+(w[:,None,:]-rho*p[:,:,None])**2/(1.-rho**2)
    gain=np.where(okb[:,:,None]&okw[:,None,:],gain,-np.inf)
    return np.column_stack([gain.max((1,2)),np.where(okb,p*p,-np.inf).max(1),np.where(okw,w*w,-np.inf).max(1)])

def audit_mock(S,G,d,ib,iw,fg):
    # Independent exhaustive enumeration with the original distances, no interpolation.
    ds=d[ib];db=np.r_[ds,fg];dc=d[iw]
    eb=np.unique(np.r_[ds,fg[(fg>=min(ds))&(fg<=max(ds))]])
    ew=np.unique(dc)
    cb=eb[1:][(eb[1:]>LOW)&(eb[:-1]<CAP)]
    cw=ew[1:][(ew[1:]>LOW)&(ew[:-1]<CAP)]
    D=la.block_diag((db[:,None]<cb).astype(float),(dc[:,None]>=cw).astype(float))
    gram=D.T@G@D;score=D.T@S
    n=len(cb)
    a,b=gram.diagonal()[:n,None],gram.diagonal()[None,n:]
    c=gram[:n,n:];x=score[:n,None];y=score[None,n:]
    v=(b*x*x+a*y*y-2*c*x*y)/(a*b-c*c)
    return np.array([v.max(),(x*x/a).max(),(y*y/b).max()])

def run(method,j,N):
    z,Z,J,L,ib,iw,fg,d=terms(method)
    y,A=z['y'],z['A']
    fit0=fit(z)
    q,_,chi,Q,_=qr(A,y)
    U=Z-Q@(Q.T@Z);G=U.T@U
    M=np.vstack([U.T,J])
    truth=np.array([fit0['gain'].max(),fit0['no_W'].max(),fit0['no_B'].max()])
    check(search(((y-A@q)@U)[None,:],G,d[None,:],ib,iw,fg)[0],truth,rtol=0.,atol=1.e-7)
    j0=fit0['no_W'].argmax(); Db=z['K'][:,j0]
    est,V,one,_,_=qr(np.column_stack([A,Db]),y)
    check(chi-one,truth[1],atol=1.e-7)
    rows=[]
    for alternative,seed in [(False,149172+100*j),(True,341233+100*j)]:
        rng=np.random.default_rng(seed)
        if alternative:
            mask=np.r_[d[ib],fg]<z['eb'][j0+1]
            fitted=np.r_[10**((L@est[:-1]-25.)/5.)[ib],fg]
            assert fitted[mask].max()<fitted[~mask].min()
            mean=L@est[:-1]; shift=U.T@Db*est[-1]
        else:
            mean=L@q;shift=0.
        values=[]
        for a in range(0,N,128):
            n=min(128,N-a)
            noise=rng.standard_normal((n,len(y)))@M.T
            D=10**((mean+noise[:,U.shape[1]:]-25.)/5.)
            S=noise[:,:U.shape[1]]+shift
            vals=search(S,G,D,ib,iw,fg)
            if a==0:
                for i in range(min(8,n)):
                    check(vals[i],audit_mock(S[i],G,D[i],ib,iw,fg),atol=1.e-7)
            values.append(vals)
        val=np.vstack(values)
        assert np.isfinite(val).all() and (val[:,0]>=np.max(val[:,1:],axis=1)-1e-8).all()
        cases=[('add_W_to_B',truth[0]-truth[1],val[:,0]-val[:,1])] if alternative else [(tag,truth[k],val[:,k]) for k,tag in enumerate(['both','B_only','W_only'])]
        for tag,test,samp in cases:
            count=int(sum(samp>=test));p=(count+1.)/(N+1.)
            rows.append(dict(method=method,test=tag,observed=test,draws=N,exceed=count,p=p,mcse=np.sqrt(p*(1-p)/N),seed=seed))
    return rows

if __name__=='__main__':
    verify()
    n=int(sys.argv[1]) if len(sys.argv)>1 else 50000
    out=[]
    for j,m in enumerate(METHODS):
        result=run(m,j,n);out+=result
        print(pd.DataFrame(result).round(6).to_string(index=False),flush=True)
    if n==50000:
        df=pd.DataFrame(out)
        assert len(df)==16
        df.to_csv(HERE/'joint_tests.csv',index=False,float_format='%.12g')
