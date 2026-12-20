"""One-step scans with the original V00 ladder and with an independent reduction of the R22 Cepheid data."""
from pathlib import Path
import numpy as np,pandas as pd,sys,argparse
from scipy import linalg as la, stats
from functools import lru_cache
from numpy.testing import assert_allclose as check
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'null20'),str(HERE.parent/'referee')]
from network_fit import source,orders,qr,maskflow,whiten,inside_edges,prepare,fit,idx,verify,METHODS
import photometry as ph
import test20 as sim
import checks as ref

@lru_cache(maxsize=1)
def block():
    # Keep only photometry and seven R22 constraints, never use its SN rows.
    y,L,C=ph.load()
    ii=np.r_[0:3130,3207:3210,3211:3215]
    jj=np.delete(np.arange(47),[42,44,46])
    a=L[np.ix_(ii,jj)]
    yc=y[ii]+.001*a[:,37]
    ic=np.where(ii==3213)[0].item()
    yc[ic]=0.
    c=C[np.ix_(ii,ii)];c[ic,ic]=.032**2
    q,V,chi,J=ph.solve(yc,a,c,weights=True)
    check(J@a,np.eye(a.shape[1]),atol=2.e-8)
    check(J@c@J.T,V,atol=1.e-10)
    r,h,t,hf,R,f=source('V00','Pantheon+')
    ih=np.where(h.method.eq('ceph_hst'))[0]
    assert len(ih)==111
    z=h.anchor.eq('N4258').to_numpy(float)[ih]
    D=np.zeros((112,38))
    for j,k in enumerate(ih):D[j,ph.HOSTS.index(h.host.iloc[k])]=1
    D[:-1,-1]=-z;D[-1,-1]=1
    cov=la.block_diag(R['C'][np.ix_(ih,ih)]-.032**2*np.outer(z,z),np.array([[.032**2]]))
    qt,Vt,_,_=ph.solve(np.r_[R['y'][ih],0.],D,cov,semidefinite=True)
    np.savez_compressed(HERE/'compressed.npz',host=ph.HOSTS,d_new=q[:38],C_new=V[:38,:38],d_old=qt,C_old=Vt,constant=chi)
    return qt,Vt,q[:38],V[:38,:38]

def rung(m,case='V00'):
    r,h,t,hf,R,f=source('V00',m)
    X,Y,C=[R[k].copy() for k in ('A','y','C')]
    pos=r.ieq_sn1a_start+np.arange(len(t));ic=r.ieq_h0_m1a
    hosts=np.unique(t.host)
    if case=='V00':
        K=ref.order_matrix(h,hosts,R,X)
        K2=ref.order_matrix(h,np.unique(h.host),R,X)
        wh=np.flatnonzero(h.ceph.to_numpy())
        wd=h.host.iloc[wh].map(orders('V00')['cut']).to_numpy()
        check(10**((K@Y-25)/5),orders('V00')['cut'].loc[hosts].values,atol=1.e-7)
    else:
        d0,c0,d1,c1=block()
        d=d1 if case in ('rebuilt','means') else d0
        cv=c1 if case in ('rebuilt','covariance') else c0
        keep=np.setdiff1d(np.arange(len(Y)),np.flatnonzero(h.method.eq('ceph_hst')))
        z=np.zeros(len(Y));z[:len(h)]=h.anchor.eq('N4258').astype(float)
        assert np.all(z[keep[keep<len(h)]]==1.)
        assert np.allclose(Y[:len(h)],h.mu_host)
        C=la.block_diag(cv,(C-.032**2*np.outer(z,z))[np.ix_(keep,keep)])
        A=np.zeros((38+len(keep),X.shape[1]+1))
        for j,k in enumerate(ph.HOSTS): A[j,:-1]=X[h.index[h.host==k][0]]
        A[37,-1]=1.;A[38:,:-1]=X[keep];A[38:,-1]=-z[keep]
        Y=np.r_[d,Y[keep]];X=A
        pos=38+np.searchsorted(keep,pos);ic=38+np.searchsorted(keep,ic)
        check(Y[pos],t.m0_Bi)
        rest=h.iloc[keep[keep<len(h)]]
        names=np.r_[np.array(ph.HOSTS),np.array(['anchor']),rest.host.to_numpy()]
        iscp=np.r_[np.ones(38,dtype=bool),rest.ceph.to_numpy()]
        # Project the shared maser nuisance and order independently of SN photometry.
        Kfull=np.zeros((len(np.unique(h.host)),len(Y)))
        for sel in (np.flatnonzero(iscp),np.arange(len(names))):
            key=np.unique(names[sel])
            Z=(names[sel,None]==key).astype(float)
            Z[sel>=38,np.where(key=='anchor')[0].item()]=-1
            W=whiten(C[np.ix_(sel,sel)])
            O=la.pinv(W@Z)@W
            for j,k in enumerate(np.unique(h.host)):
                if k in key and not Kfull[j].any():Kfull[j,sel]=O[np.searchsorted(key,k)]
        K=Kfull[np.searchsorted(np.unique(h.host),hosts)]
        wh=np.setdiff1d(np.flatnonzero(iscp),[37])
        wd=10**((Kfull[np.searchsorted(np.unique(h.host),names[wh])]@Y-25)/5)
        check((K@X).sum(1),1.,atol=1.e-8)
    return r,t,hf,f,X,Y,C,K,wh,wd,hosts,pos,ic

def experiment(m,case='V00',omit=()):
    r,t,hf,f,X,Y,C,K,wh,wd,hosts,pos,ic=rung(m,case)
    use=~t.host.isin(omit).to_numpy()
    take=np.ones(len(Y),bool);take[ic]=False;take[pos[~use]]=False
    if omit:
        assert case=='V00'
        h=source('V00',m)[1]
        # Reconstruct the stellar estimator before assigning any groups.
        # Removing output rows alone leaves the omitted observations in the input columns.
        ok=~h.host.isin(omit)
        K=np.zeros_like(K)
        for sel in (h.index[ok],h.index[ok & h.ceph]):
            names=np.unique(h.host.iloc[sel])
            D=(h.host.iloc[sel].to_numpy()[:,None]==names).astype(float)
            W=whiten(C[np.ix_(sel,sel)])
            O=np.linalg.pinv(W@D)@W
            for j,name in enumerate(hosts):
                if name in names:
                    K[j]=0.
                    K[j,sel]=O[np.searchsorted(names,name)]
        assert not np.count_nonzero(K[:,h.index[~ok]])
        ordmu=dict(zip(hosts,K@Y))
        wh=np.flatnonzero((ok & h.ceph).to_numpy())
        wd=10**((h.host.iloc[wh].map(ordmu).to_numpy()-25)/5)
        cols=np.unique(X[h.index[h.host.isin(omit)]].argmax(1))
        take[np.abs(X[:,cols]).sum(1)>0]=False
        # The omitted modulus is an inactive gauge, removed below.
    sub=~np.isin(hosts,omit)
    K=K[sub];hosts=hosts[sub]
    d=10**((K@Y-25)/5)
    dc=K@C@K.T
    Z=np.zeros((len(Y),len(hosts)))
    Z[pos]=-(t.host.to_numpy()[:,None]==hosts).astype(float)
    W=whiten(C[np.ix_(take,take)])
    af=maskflow(hf,'native',74.)
    L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
    fd=f['U'][af]/74.
    F=np.zeros((len(fd),X.shape[1])); F[:,r.ihub]=1.; F[:,r.iabs]=-.2
    A=np.vstack([W@X[take],la.solve_triangular(L,F,lower=True)])
    y=np.r_[W@Y[take],la.solve_triangular(L,f['alpha'][af]+5.,lower=True)]
    active=(np.abs(A).max(axis=0)>1.e-10)
    ih=int(active[:r.ihub].sum())
    A=A[:,active]
    q,_,chi,Q,_=qr(A,y)
    mu=K@X[:,active]@q
    ceiling=max(d.max(),np.max(10**((mu+9*np.sqrt(dc.diagonal())-25)/5)))
    g=np.unique(fd[fd<=ceiling])
    B=la.block_diag(W@Z[take],la.solve_triangular(L,.2*(fd[:,None]==g),lower=True))
    U=B-Q@(Q.T@B);G=U.T@U;s=U.T@(y-A@q)
    cs=U[:len(W)].T@W@C[take]@K.T
    x=sim.Experiment(m,case,d,g,s,G,mu,cs,dc,chi,len(y)-len(q),int(use.sum()),int(((-Z[pos]@(d<20))>0).sum()))
    b=B@(np.r_[d,g]<20.)
    c=np.zeros(len(Y));c[wh]=wd>=20.
    cp=np.r_[W@c[take],np.zeros(len(fd))]
    q1,V1,chi1,_,_=qr(np.column_stack([A,b]),y)
    q2,V2,chi2,_,_=qr(np.column_stack([A,b,cp]),y)
    extra=dict(H_base=10**q[ih],H_persist=10**q1[ih],bjoint=q2[-2],sjoint=np.sqrt(V2[-2,-2]),
        w=q2[-1],sw=np.sqrt(V2[-1,-1]),rho=V2[-2,-1]/np.sqrt(V2[-2,-2]*V2[-1,-1]),gbw=chi-chi2)
    check(q1[-1],b@(y-A@q)/(b@(b-Q@(Q.T@b))),atol=1.e-8)
    return x,hosts,extra

def profile(x,tag,seed,n):
    d=np.r_[x.d,x.g];e=inside_edges(d[d<=x.d.max()]);M=(d[:,None]<e[1:]).astype(float)
    sig=1./np.sqrt((M*(x.G@M)).sum(0))
    val=(x.s@M)*sig**2
    gain=(val/sig)**2;j=idx(e,20.);k=gain.argmax()
    o=dict(method=x.m,case=tag,b=val[j],se=sig[j],gain=gain[j],peak=gain[k],lo=e[k],hi=e[k+1],bpeak=val[k],speak=sig[k],N_sn=x.n,N_near=x.nne,N_hosts=len(x.d),cuts=len(gain),chi0=x.chi,dof=x.dof)
    curves=[]
    if n:
        peaks=sim.remeasure(x,None,None,np.random.default_rng(seed),n)
        o.update(seed=seed,n=n)
        for key,row,T in [('20',0,o['gain']),('scan',1,o['peak']),('window',2,o['peak']),('any20',1,o['gain'])]:
            count=int((peaks[row]>=T).sum());o['k'+key]=count;o['p'+key]=(count+1.)/(n+1)
        if tag=='V00' and x.m=='Pantheon+' and n==500000:
            for j,name in [(0,'at_20'),(1,'scan')]:
                q=np.arange(0.,25.01,.05)
                counts=n-np.searchsorted(np.sort(peaks[j]),q)
                curves.append(pd.DataFrame(dict(test=name,gain=q,n=n,k=counts,p=(counts+1.)/(n+1))))
            pd.concat(curves).to_csv(HERE/'tails.csv',index=False)
    return o,pd.DataFrame(dict(method=x.m,case=tag,lo=e[:-1],hi=e[1:],gain=gain,b=val,se=sig))
def write(name,items):
    pd.DataFrame(items).to_csv(HERE/(name+'.csv'),index=False,float_format='%.13g')
def main(short=False):
    verify()
    rows=[];p=[];profiles=[];aux=[];ds=[];grids={};best=[]
    for i,(m,code) in enumerate(METHODS.items()):
        z=prepare('V00',m,False);g=fit(z)
        for key in ('eb','ew','no_W','no_B','gain','gap','b','w','sb','sw','H','sH'):grids[code+'_'+key]=g[key]
        a,b=np.unravel_index(g['gap'].argmin(),g['gap'].shape)
        ii,jj=idx(g['eb'],50.),idx(g['ew'],23.)
        # The 7.4 Mpc plotting limit is internal to the first observable gap.
        # Report host-defined partition endpoints even when the figure is clipped.
        near0=float(orders('V00')['cut'].loc['M101'])
        assert near0<7.4<g['eb'][1] and 7.4<g['ew'][1]
        best.append(dict(method=m,lowerB=g['eb'][a] if a else near0,upperB=g['eb'][a+1],lowerW=g['ew'][b] if b else near0,upperW=g['ew'][b+1],
            gain_B=g['no_W'].max(),gain_BW=g['gain'].max(),gain_add=g['gain'].max()-g['no_W'].max(),best_b=g['b'][a,b],sb=g['sb'][a,b],best_w=g['w'][a,b],sw=g['sw'][a,b],
            gap_50_23=g['gap'][ii,jj],local=g['gap'][ii,jj]<=g['gap'][ii-1:ii+2,jj-1:jj+2].min()+1e-8))
        for j,case in enumerate(['V00','rebuilt','no5584','V99','NGC4258']+(['covariance','means','compressed'] if i==0 else [])):
            n=(500000 if i<2 else 150000) if case in ['V00','rebuilt','covariance','means','no5584'] else 0
            if short and n:n=1000
            seed=52001+5*i if case=='V00' else 611194+100*i+j
            if case in ('V99','NGC4258'):x=sim.generate(m,case); extra={}
            else:
                x,hosts,extra=experiment(m,case if case!='no5584' else 'V00',['N5584'] if case=='no5584' else [])
                for h,v,s in zip(hosts,x.d,np.sqrt(x.Cdd.diagonal())):ds.append(dict(method=m,case=case,host=h,D=v,sigma=v*s*np.log(10)/5))
                if i<2 and case in ('V00','rebuilt','no5584'):aux.extend(ref.trends(x,case,hosts))
            o,t=profile(x,case,seed,n)
            if case=='V00':
                check(g['no_W'],t.gain,atol=1.e-7)
                check(g['eb'][1:],t.hi,atol=1.e-7)
            if case=='compressed':check([o['b'],o['se'],o['peak']],[rows[0][k] for k in ['b','se','peak']],atol=1.e-7)
            if case=='no5584':check(o['peak'],fit(prepare('V00',m,False,omit=True))['no_W'].max(),atol=1.e-6)
            print(m,case,round(o['b'],5),round(o['se'],5),round(o['peak'],4),round(o.get('pscan',0),6),flush=True)
            rows.append(dict(**o,**extra));p.append(t)
    if short:return
    write('one',rows);write('distances',ds);write('smooth',aux);write('best_cells',best)
    pd.concat(p).to_csv(HERE/'profiles.csv',index=False,float_format='%.13g')
    np.savez_compressed(HERE/'no_idl.npz',**grids)
if __name__=='__main__':main('--check' in sys.argv)
