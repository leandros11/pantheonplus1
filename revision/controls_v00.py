"""Stellar control, flow cut and alternative networks with the same SN-only test."""
from scans import *
from network_fit import off
def stellar(m):
    r,h,t,hf,R,f=source('V00',m)
    hosts=np.unique(t.host)
    H=(t.host.to_numpy()[:,None]==hosts).astype(float)
    Y=R['y'];C=R['C'];X=R['A']
    K=ref.order_matrix(h,hosts,R,X)
    d=10**((K@Y-25)/5)
    Cdd=K@C@K.T

    ix=h.index[(h.anchor=='N4258')&h.host.isin(hosts)].to_numpy()
    Z=(h.loc[ix].host.to_numpy()[:,None]==hosts).astype(float)
    mu,HC,T=sim.gls(Y[ix],Z,C[np.ix_(ix,ix)])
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

    return sim.Experiment(m,'stellar',d,g,s,G,mu0,Csd,Cdd,chi,dof,len(t),sum(d[np.searchsorted(hosts,t.host)]<20))
def other(m,code,cut=False):
    r,h,t,hf,R,f=source(code,m)
    X,Y,C=[R[k].copy() for k in ('A','y','C')]
    if r.ncoma>0:
        u=np.zeros(len(Y))
        u[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
        Y+=off.loc[m,'paired_offset']*u
        C+=off.loc[m,'offset_se']**2*np.outer(u,u)
    K=ref.order_matrix(h,np.unique(t.host),R,X)
    pos=r.ieq_sn1a_start+np.arange(len(t));ic=r.ieq_h0_m1a
    hosts=np.unique(t.host)
    keep=np.ones(len(Y),bool);keep[ic]=False
    d=10**((K@Y-25)/5)
    dc=K@C@K.T
    Z=np.zeros((len(Y),len(hosts)))
    Z[pos]=-(t.host.to_numpy()[:,None]==hosts).astype(float)
    W=whiten(C[np.ix_(keep,keep)])
    af=maskflow(hf,'native',74.)
    beta=hf.vp_2mpp.to_numpy()/299792.458
    if cut:af &= ((1+hf.zcmb.to_numpy())/np.sqrt((1+beta)/(1-beta))-1>=.01)
    L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
    fd=f['U'][af]/74.
    F=np.zeros((len(fd),X.shape[1])); F[:,r.ihub]=1.; F[:,r.iabs]=-.2
    A=np.vstack([W@X[keep],la.solve_triangular(L,F,lower=True)])
    y=np.r_[W@Y[keep],la.solve_triangular(L,f['alpha'][af]+5.,lower=True)]
    q,_,chi,Q,_=qr(A,y)
    mu=K@X@q
    ceiling=max(d.max(),np.max(10**((mu+9*np.sqrt(dc.diagonal())-25)/5)))
    g=np.unique(fd[fd<=ceiling])
    B=la.block_diag(W@Z[keep],la.solve_triangular(L,.2*(fd[:,None]==g),lower=True))
    U=B-Q@(Q.T@B);G=U.T@U;s=U.T@(y-A@q)
    cs=U[:len(W)].T@W@C[keep]@K.T
    return sim.Experiment(m,code,d,g,s,G,mu,cs,dc,chi,len(y)-len(q),len(t),int(((-Z[pos]@(d<20))>0).sum())),len(fd)
def controls(short=False):
    rows=[];ps=[]
    for i,m in enumerate(METHODS):
        for j,case in enumerate(['stellar','zcut','V99','V99a']):
            n=500000 if i<2 else 150000
            if short:n=1000
            if case=='stellar':x=stellar(m);nf=0
            else:
                x,nf=other(m,'V00' if case=='zcut' else case,case=='zcut')
                if case=='zcut':n=0
            o,t=profile(x,case,70231+10*i+j,n)
            if case in ('V99','V99a'):check(t.gain,fit(prepare(case,m))['no_W'],atol=1.e-7)
            rows.append(dict(**o,flow_rows=nf));ps.append(t)
            print(case,m,nf,round(o['b'],5),round(o['se'],5),round(o['peak'],4),round(o.get('pscan',0),6),flush=True)
    if not short:
        write('controls',rows)
        pd.concat(ps).to_csv(HERE/'controlprofiles.csv',index=False,float_format='%.13g')
if __name__=='__main__':controls('--check' in sys.argv)
