"""Calibrate two-sided tests for a common SN absolute magnitude. No IDL prior."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'host3'))
from fit import *
from dataclasses import dataclass
import argparse
REF=pd.read_csv(P/'refits.csv').query("case=='li_all'").set_index(['method','model'])
CASE='li_all'
SEED=19863031
@dataclass
class Experiment:
    m: str
    model: str
    d: np.ndarray
    g: np.ndarray
    s: np.ndarray
    G: np.ndarray
    mu0: np.ndarray
    Csd: np.ndarray
    Cdd: np.ndarray
    chi: float
    dof: int
    n: int
    nne: int
def sortmap(m,hosts,Y,X):
    # The original stellar order preceded the two new JAGB rows.
    _,a,_,_,R,_=source('V99',m)
    K=np.zeros((len(hosts),len(Y)))
    for sel in (a.method.str.startswith('ceph').to_numpy(),np.ones(len(a),bool)):
        ii=np.flatnonzero(sel); u=np.unique(a.host.iloc[ii])
        E=(a.host.to_numpy()[ii,None]==u).astype(float)
        W=whiten(R['C'][np.ix_(ii,ii)])
        L=la.pinv(W@E,rtol=1.e-10)@W
        for j,k in enumerate(hosts):
            if k in u and not K[j].any():K[j,ii]=L[list(u).index(k)]
    assert np.allclose((K@X).sum(1),1)
    assert np.allclose(dist(K@Y),orders('V99')['cut'].loc[hosts].values,atol=.002)
    return K
def generate(m,kind):
    r,h,hf,f,X,Y,C,take=update(m,CASE)
    t=events(m);hosts=np.unique(t.host)
    H=(t.host.to_numpy()[:,None]==hosts).astype(float)
    d=orders('V99')['cut'].loc[hosts].to_numpy()
    K=sortmap(m,hosts,Y,X); Cdd=K@C@K.T
    if kind=='NGC4258':
        ix=h.index[(h.anchor=='N4258')&h.host.isin(hosts)].to_numpy()
        Z=(h.loc[ix].host.to_numpy()[:,None]==hosts).astype(float)
        mu,HC,T=gls(Y[ix],Z,C[np.ix_(ix,ix)])
        y=t.m0_Bi.to_numpy()-H@mu
        S=H@HC@H.T+np.diag(t.sigma.to_numpy()**2)
        V=la.inv(S);z=V.sum(1);Q=V-np.outer(z,z)/V.sum()
        a=Q@(y-y.mean())
        G=H.T@Q@H;s=-H.T@a
        chi=(y-y.mean())@a;dof=len(t)-1
        # The profiled null estimates of latent host moduli.
        mu0=mu+HC@H.T@a
        Csd=G@T@C[ix,:]@K.T
        g=np.array([])
    else:
        take[r.ieq_h0_m1a]=False
        tr=np.zeros(len(Y));tr[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
        Y+=off.loc[m,'paired_offset']*tr
        C+=off.loc[m,'offset_se']**2*np.outer(tr,tr)
        R=np.zeros((len(Y),len(hosts)));R[r.ieq_sn1a_start+np.arange(len(t))]=-H
        W=whiten(C[np.ix_(take,take)])
        B=W@R[take];A=W@X[take];y=W@Y[take]
        F=model(m);af=maskflow(hf,'native',74.)
        nf=sum(af);flow=slice(-len(t)-nf,-len(t))
        A=np.vstack([A,F.A[flow]]);y=np.r_[y,F.y[flow]]
        q,V,chi,Q,T=qr(A,y)
        mu0=K@X@q;dof=len(y)-A.shape[1]
        fd=f['U'][af]/74.
        ceiling=max(np.max(d),np.max(dist(mu0+9*np.sqrt(Cdd.diagonal()))))
        g=np.unique(fd[fd<=ceiling])
        L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
        FB=la.solve_triangular(L,.2*(fd[:,None]==g),lower=True)
        B=la.block_diag(B,FB)
        U=B-Q@(Q.T@B);G=U.T@U;s=U.T@(y-A@q)
        Csd=U[:len(W)].T@W@C[take,:]@K.T
    return Experiment(m,kind,d,g,s,(G+G.T)/2,mu0,Csd,Cdd,chi,dof,len(t),sum(t.D<20))
def observed(x):
    D=np.r_[x.d,x.g]
    e=inside_edges(D[D<=max(x.d)])
    T=(D[:,None]<e[1:]).astype(float)
    info=(T*(x.G@T)).sum(0)
    assert np.min(info)>0
    gain=(x.s@T)**2/info
    j=idx(e,20.);k=gain.argmax()
    obs=dict(b=(x.s@T)[j]/info[j],se=1./np.sqrt(info[j]),gain=gain[j],peak=gain[k],lo=e[k],hi=e[k+1])
    ref=REF.loc[x.m,x.model]
    for key,v in obs.items():assert abs(v-ref[key])<1.e-7,(x.m,x.model,key,v,ref[key])
    obs.update(local_sigma=np.sqrt(gain[j]),p_local=stats.chi2.sf(gain[j],1),
        peak_b=(x.s@T)[k]/info[k],peak_se=1./np.sqrt(info[k]),
        N_SN=x.n,N_near=x.nne,N_hosts=len(x.d),cuts=len(gain),chi0=x.chi,dof=x.dof,
        p_local_scale=stats.f.sf(gain[j]*(x.dof-1)/(x.chi-gain[j]),1,x.dof-1))
    return obs,T/np.sqrt(info),e
def factor(C):
    val,E=la.eigh((C+C.T)*.5)
    assert val.min()>-1.e-8,val.min()
    keep=val>1.e-11
    F=np.sqrt(val[keep,None])*E[:,keep].T
    assert np.allclose(F.T@F,C,atol=1.e-9)
    return F
from scipy import sparse
def fixed(x,T,e,rng,n):
    # Draw orthogonal coordinates of the projected score process.
    F=factor(T.T@x.G@T)
    j=idx(e,20.)
    assert len(F)<=x.dof
    yy=np.empty((4,n))
    for a in range(0,n,8192):
        b=min(n,a+8192)
        z=rng.standard_normal((b-a,len(F)))
        chi=(z**2).sum(1)
        if x.dof>len(F):chi+=rng.chisquare(x.dof-len(F),b-a)
        val=(z@F)**2
        yy[0,a:b]=val[:,j]
        yy[1,a:b]=val.max(1)
        yy[2,a:b]=val[:,(e[:-1]<25)&(e[1:]>=20)].max(1)
        yy[3,a:b]=yy[1,a:b]*x.chi/chi
    return yy
def remeasure(x,T,e,rng,n,diagnostics=None):
    """Generate score and stellar-order noise jointly. Each simulation refits all splits."""
    J=np.block([[x.G,x.Csd],[x.Csd.T,x.Cdd]])
    F=factor(J)
    p=len(x.G);nh=len(x.d)
    means=np.r_[x.mu0,25+5*np.log10(x.g)]
    C=la.block_diag(x.Cdd,np.zeros((len(x.g),len(x.g))))
    # Incremental information for each object as it enters the near set.
    # Split the pair contributions into fixed and variable order for speed.
    # Each off-diagonal pair contributes 2Gij to the later entry.
    I,J=np.triu_indices(p,1)
    dt=np.sqrt(np.maximum(0,C.diagonal()[I]+C.diagonal()[J]-2*C[I,J]))
    vary=abs(means[I]-means[J])<8.5*dt
    assert np.unique(means).size==p
    late=np.where(means[I]>means[J],I,J)
    base=x.G.diagonal()+np.bincount(late[~vary],2*x.G[I[~vary],J[~vary]],minlength=p)
    i,j=I[vary],J[vary]
    w=2*x.G[i,j];u=np.arange(len(w))
    E=sparse.csr_matrix((np.r_[w,-w],(np.r_[i,j],np.r_[u,u])),shape=(p,len(w)))
    base+=np.bincount(j,w,minlength=p)
    yy=np.empty((3,n))
    c0,c1,c2,c3=25+5*np.log10([7.4,20.,25.,max(x.d)])
    for a in range(0,n,2048):
        b=min(n,a+2048);l=b-a
        raw=rng.standard_normal((l,len(F)))@F
        D=np.broadcast_to(means,(l,p)).copy();D[:,:nh]+=raw[:,p:]
        dmin=D[:,:nh].min(1);dmax=D[:,:nh].max(1)
        assert np.all((dmin<c1)&(dmax>c2))
        inc=base+(E@(D[:,i]>D[:,j]).T).T
        r=np.arange(l)[:,None]
        # All flow objects come after the hosts in the raw index.
        # Discard permanently ineligible flow rows after the farthest host in the batch.
        L=nh+np.searchsorted(x.g,dist(dmax.max()),side='right')
        order=np.argsort(D[:,:L],axis=1)
        ds=D[r,order]
        info=inc[r,order].cumsum(1)[:,:-1]
        scores=raw[r,order].cumsum(1)[:,:-1]
        ok=(ds[:,1:]>c0)&(ds[:,:-1]>=dmin[:,None])&(ds[:,1:]<=dmax[:,None])
        assert info[ok].min()>1.e-9
        if a==0:
            # Verify against explicit refits in score space.
            for k in range(min(l,20)):
                M=(D[k,:,None]<ds[k,None,1:]).astype(float)
                assert np.allclose((M*(x.G@M)).sum(0),info[k],atol=1.e-7)
                assert np.allclose(raw[k,:p]@M,scores[k],atol=1.e-7)
        val=np.where(ok,scores**2/np.maximum(info,1.e-10),0.)
        yy[0,a:b]=val[np.arange(l),(ds<c1).sum(1)-1]
        yy[1,a:b]=val.max(1)
        yy[2,a:b]=np.where((ds[:,:-1]<c2)&(ds[:,1:]>=c1),val,0.).max(1)
        if diagnostics is not None:
            # Counts refer to distinct calibrator hosts, including when a flow row sets a cut.
            number=np.cumsum(order<nh,axis=1)[:,:-1]
            diagnostics[0,a:b]=np.where((number>=8)&(number<=nh-8),val,0.).max(1)
            diagnostics[1,a:b]=number[r[:,0],val.argmax(1)]
            diagnostics[2,a:b]=(dmax>means[nh]) if p>nh else 0
            diagnostics[3,a:b]=np.where(ds[:,1:]<=means[nh],val,0.).max(1) if p>nh else yy[1,a:b]
    return yy
def run_one(m,kind,rng,n,n2):
    x=generate(m,kind);o,T,e=observed(x)
    curves=[];summ=[]
    for mode,num,sim in [('fixed_order',n,fixed),('remeasured',n2,remeasure)]:
        results=sim(x,T,e,rng,num)
        for tag,row,threshold in [('at_20',0,'gain'),('anywhere_ge_20',1,'gain'),('anywhere_ge_peak',1,'peak'),
                                  ('20_to_25_ge_peak',2,'peak'),('estimated_scale_ge_peak',3,'peak')]:
            if row>=len(results):continue
            val=results[row];k=int(np.sum(val>=o[threshold]))
            pr=(k+1)/(num+1)
            ci=stats.binomtest(k,num).proportion_ci(method='exact')
            summ.append(dict(method=m,model=kind,ordering=mode,test=tag,threshold=o[threshold],n=num,k=k,
                        p=pr,lo95=ci.low,hi95=ci.high,MCSE=np.sqrt(pr*(1-pr)/num),equiv_sigma=stats.norm.isf(pr/2)))
        q=np.arange(0,25.01,.05)
        for j in [0,1]:
            k=num-np.searchsorted(np.sort(results[j]),q)
            curves.append(pd.DataFrame(dict(method=m,model=kind,ordering=mode,test=['at_20','scan'][j],
                                              gain=q,n=num,k=k,p=(k+1)/(num+1))))
    print(m,kind,'fixed p20',round(o['p_local'],7),'MC',[(a['test'],round(a['p'],6)) for a in summ],flush=True)
    return dict(method=m,model=kind,**o),summ,curves
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',help='small simulation for code verification only')
    args=parser.parse_args()
    o=[];v=[];cs=[]
    for i,m in enumerate(METH):
        for j,kind in enumerate(['NGC4258','V99']):
            rng=np.random.default_rng(SEED+2*i+j)
            n,n2=(4000,3000) if args.check else (1000000,500000 if i<2 else 150000)
            obs,summ,curves=run_one(m,kind,rng,n,n2)
            o.append(obs);v.extend(summ);cs.extend(curves)
    if not args.check:
        for name,tab in [('fits',pd.DataFrame(o)),('trials',pd.DataFrame(v)),('tails',pd.concat(cs))]:
            tab.to_csv(HERE/(name+'.csv'),index=False,float_format='%.13g')
if __name__=='__main__':main()
