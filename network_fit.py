from network_data import *
from matched_data import cid
from functools import lru_cache
from scipy import linalg as la
def whiten(C):
    val,u=la.eigh(C)
    assert min(val)>-1e-10
    good=val>1e-10
    return (u[:,good]/np.sqrt(val[good])).T
def distfit(h,C,which):
    if which=='ceph': sel=h.method.str.startswith('ceph').to_numpy()
    elif which=='hst':sel=(h.method=='ceph_hst').to_numpy()
    else:sel=np.ones(len(h),bool)
    D=h[sel];g=np.asarray(D.host.unique())
    E=(D.host.to_numpy()[:,None]==g).astype(float)
    W=whiten(C[:len(h),:len(h)][np.ix_(sel,sel)])
    b=la.lstsq(W@E,W@D.mu_host.to_numpy())[0]
    return pd.Series(10**((b-25)/5.),index=g)

def read(name):return pd.read_csv(IN/(name+'.csv'),float_precision='round_trip')
def write(df,name):pd.DataFrame(df).to_csv(DIR/(name+'.csv'),index=False,float_format='%.15g')
def verify():
    hashes=json.loads((IN/'manifest.json').read_text())
    for name,val in hashes.items():assert digest(IN/name)==val,name
tab=read('released')
off=read('offsets').set_index('method')
prev=read('previous_hosts').query("sample=='full'").set_index('host').D_cep
oldsn=read('previous_sn')
common=set(oldsn.sn.map(cid))
coma=set(read('coma').coma_sn_name.map(cid))
@lru_cache(maxsize=20)
def source(code,method):
    t=METHODS[method];key=code+'_'+t
    row=tab[(tab.network==code)&(tab.method==method)].iloc[0]
    h,s,hf=read(key+'_host'),read(key+'_sn'),read(t+'_flow')
    r=dict(np.load(IN/(key+'.npz')))
    f=dict(np.load(IN/(t+'_flow.npz')))
    h['ceph']=h.method.str.startswith('ceph')
    s['id']=s.SN.map(cid);hf['id']=hf.name.map(cid)
    s['original']=s.id.isin(common)
    hf['in_cal']=hf.id.isin(s.id)
    hf['in_coma']=hf.id.isin(coma)&(row.ncoma>0)
    assert s.id.nunique()==len(s) and s.original.sum()==42
    old=oldsn[oldsn.method==method].set_index(oldsn[oldsn.method==method].sn.map(cid)).loc[s.id[s.original]]
    assert list(s.host[s.original])==list(old.host) and np.allclose(old.value,s.m0_Bi[s.original]) and np.allclose(old.sigma_used,s.sigma[s.original])
    assert np.allclose(r['y'][:len(h)],h.mu_host)
    assert np.allclose(r['y'][row.ieq_sn1a_start:row.ieq_sn1a_start+len(s)],s.m0_Bi)
    assert np.allclose(hf.flow_U,f['U'])
    return row,h,s,hf,r,f
@lru_cache(maxsize=8)
def orders(code):
    row,h,s,hf,r,f=source(code,'Pantheon+')
    g=pd.DataFrame({'primary':distfit(h,r['C'],'all')})
    for k in ('hst','ceph'):g[k]=distfit(h,r['C'],k)
    g['previous']=prev
    g['cut']=g.ceph.fillna(g.primary)
    g['hst_cut']=g.hst.fillna(g.primary)
    g['old_cut']=g.previous.fillna(g['cut'])
    g['SNhost']=g.index.isin(s.host)
    assert g.loc[prev.index,'ceph'].notna().all()
    return g
def idx(e,v):
    assert e[0]<v<=e[-1],(e[0],v,e[-1])
    return np.searchsorted(e[1:],v)
def inside_edges(d):
    return np.unique(np.r_[7.4,d[d>7.4]])
def maskflow(hf,mode,fid):
    keep=~(hf.in_cal|hf.in_coma).to_numpy()
    if mode=='far':keep &= hf.flow_U.to_numpy()/fid>81.
    if mode in ('release','raw'):keep=np.ones(len(hf),bool)
    return keep
def qr(A,y):
    Q,R=la.qr(A,mode='economic',check_finite=False)
    assert np.abs(np.diag(R)).min()>1e-8
    T=la.solve_triangular(R,np.eye(len(R)),check_finite=False)
    q=T@(Q.T@y);V=T@T.T
    return q,V,np.linalg.norm(y-A@q)**2,Q,T
def prepare(code,method,idl=False,order='cut',mode='native',fid=74.,cep='all',subset='all',omit=False,shift='paired_offset',no_comaSN=False,sim=False):
    row,h,s,hf,r,f=source(code,method)
    X,Y,C=r['A'],r['y'],r['C']
    dd=orders(code)[order]
    # The source matrix stays intact except for explicitly selected controls.
    sn=np.arange(len(s))+row.ieq_sn1a_start
    wh=np.flatnonzero(h.ceph.to_numpy() if cep=='all' else (h.method=='ceph_hst').to_numpy())
    keep=np.ones(len(X),bool)
    if subset=='original':keep[sn[~s.original.to_numpy()]]=False
    if subset=='common50':
        shared=set(source(code,'BayeSN')[2].id)
        keep[sn[~s.id.isin(shared).to_numpy()]]=False
    if omit:
        rem=np.flatnonzero((h.host=='N5584').to_numpy())
        col=X[rem[0]].argmax()
        assert np.all(X[rem,col]==1)
        keep[X[:,col]!=0]=False
    sn0=sn[keep[sn]];wh=wh[keep[wh]]
    Dsn=s.host.map(dd).to_numpy()[keep[sn]]
    Dw=h.host.iloc[wh].map(dd).to_numpy()
    assert np.isfinite(Dsn).all() and np.isfinite(Dw).all()
    assert min(Dsn)<7.4 and min(Dw)<7.4
    keepF=maskflow(hf,mode,fid)
    flowdist=f['U'][keepF]/fid
    # In the compressed-control fit all flow events carry the far absolute magnitude.
    if mode in ('release','collapsed'):flowdist=flowdist*0+1.e9
    eb=inside_edges(np.r_[Dsn,flowdist[flowdist<=max(Dsn)]])
    ew=inside_edges(Dw)
    nb,nw=len(eb)-1,len(ew)-1
    # Use M_far as the base parameter, b=M_far−M_near. The Cepheid response
    # enters on host modulus rows only. A single shared offset covers IDL and Coma.
    B=np.zeros((len(X),nb));G=np.zeros((len(X),nw))
    B[sn0]=-(Dsn[:,None]<eb[1:]).astype(float)
    G[wh]=Dw[:,None]>=ew[1:]
    ic=row.ieq_h0_m1a
    assert np.count_nonzero(C[ic])==1 and X[ic,row.ihub]==1 and X[ic,row.iabs]==-.2
    keep[ic]=False
    tr=np.zeros(len(Y))
    if row.ncoma>0:
        rr=np.arange(row.ncoma)+row.ieq_coma_start
        assert np.all(X[rr,row.iabs]==1)
        if no_comaSN:keep[rr]=False
        else:tr[rr]=1.
    Y=Y[keep];X=X[keep];C=C[np.ix_(keep,keep)];B=B[keep];G=G[keep];tr=tr[keep]
    if idl:
        z=np.zeros(X.shape[1]);z[row.iabs]=1
        Y=np.r_[Y,-19.401];X=np.vstack([X,z])
        B=np.vstack([B,np.zeros(nb)]);G=np.vstack([G,np.zeros(nw)])
        C=la.block_diag(C,np.array([[.027**2]]));tr=np.r_[tr,1.]
    offset,se=off.loc[method,[shift,'offset_se']].to_numpy(dtype=float)
    Y=Y+offset*tr
    C=C+se*se*np.outer(tr,tr)
    # Whiten in the supported subspace, matching the release cutoff for C+.
    W=whiten(C)
    Z=np.column_stack([X,B,G])
    unsupported=np.max(abs(Z-C@(W.T@(W@Z))))
    assert unsupported<1.e-7,unsupported
    M=W@np.column_stack([Y,Z])
    # Explicit SN Ia flow equations, in intercept units, with the original full covariance.
    alpha=f['alpha'][keepF]
    Cflow=f['C'][np.ix_(keepF,keepF)]
    L=la.cholesky(Cflow,lower=True)
    F=np.zeros((len(alpha),M.shape[1]))
    F[:,0]=alpha+5
    F[:,1+row.ihub]=1;F[:,1+row.iabs]=-.2
    nn=X.shape[1]
    F[:,nn+1:nn+1+nb]=.2*(flowdist[:,None]<eb[1:])
    F=la.solve_triangular(L,F,lower=True)
    M=np.vstack([M,F])
    y=M[:,0];A=M[:,1:nn+1];K=M[:,nn+1:]
    use=(np.abs(A).max(axis=0)>1.e-10)
    if not use.all():assert subset!='all' or omit
    ih=int(use[:row.ihub].sum());mb=int(use[:row.iabs].sum())
    A=A[:,use]
    if omit or subset!='all':
        # The subgroup and TF blocks remain in place. Drop pure parameter gauges if necessary.
        Q,R,p=la.qr(A,mode='economic',pivoting=True)
        if np.min(abs(R.diagonal()))<1e-9:
            good=np.sort(p[:np.sum(abs(R.diagonal())>1e-9)])
            assert ih in good and mb in good
            ih,mb=np.searchsorted(good,[ih,mb]);A=A[:,good]
    simdata={}
    if sim:
        assert method=='Pantheon+' and code=='V99' and order=='cut' and subset=='all' and not omit and cep=='all'
        assert (flowdist>90).all() and keep[:len(h)].all() and keep[sn].all() and use.all()
        # Per-host model columns and the linear map re-estimating host moduli
        # from a realization of the same (prewhitened) measurement errors.
        gs=np.asarray(s.host.unique());gw=np.asarray(h.host.iloc[wh].unique())
        union=np.unique(np.r_[gs,gw])
        assert len(union)==48
        ib=np.searchsorted(union,gs);iw=np.searchsorted(union,gw)
        Bs=np.zeros((len(keep),len(gs)));Gs=np.zeros((len(keep),len(gw)))
        Bs[sn]=-(s.host.to_numpy()[:,None]==gs).astype(float)
        Gs[wh]=(h.host.iloc[wh].to_numpy()[:,None]==gw).astype(float)
        both=np.column_stack([Bs,Gs])[keep]
        if idl:both=np.vstack([both,np.zeros(both.shape[1])])
        ZH=np.vstack([W@both,np.zeros((len(F),both.shape[1]))])
        db=dd.loc[gs].to_numpy();dw=dd.loc[gw].to_numpy()
        obs=la.block_diag((db[:,None]<eb[1:]).astype(float),(dw[:,None]>=ew[1:]).astype(float))
        assert np.max(abs(ZH@obs-K))<1e-8
        est=np.zeros((len(union),len(X)))
        for sel in (wh,np.arange(len(h))):
            labels=h.host.iloc[sel].to_numpy();un=np.unique(labels)
            D=(labels[:,None]==un).astype(float)
            T=whiten(C[np.ix_(sel,sel)])
            left=la.pinv(T@D)@T
            for host in un:
                if host not in union or (len(sel)==len(h) and host in gw):continue
                est[np.searchsorted(union,host),sel]=left[np.searchsorted(un,host)]
        assert np.max(abs(10**((est@Y-25)/5)-dd.loc[union].to_numpy()))<1e-8
        est_noise=np.column_stack([est@C@W.T,np.zeros((len(union),len(F)))])
        assert np.max(abs(est_noise@est_noise.T-est@C@est.T))<1e-9
        simdata=dict(ib=ib,iw=iw,lin=est_noise,loc=est@X,Z=ZH,d0=dd.loc[union].to_numpy())
    return dict(y=y,A=A,K=K,ih=ih,mb=mb,eb=eb,ew=ew,ncal=len(sn0),nhf=len(alpha),sim=simdata,
            hf_before_50=int(sum(flowdist<50.)),flow_min=flowdist.min(),unsupported=unsupported,offset=offset,
            host_B50=','.join(s[keep[sn]].host.to_numpy()[Dsn>=50.]),nceph=len(wh))
def fit(z):
    y,A,K,ih,mb,eb,ew=[z[x] for x in ('y','A','K','ih','mb','eb','ew')]
    q,V,chi,Q,T=qr(A,y)
    nb=len(eb)-1
    r=y-A@q
    H=Q.T@K
    J=K-Q@H
    beta=T@H
    norms=la.norm(J,axis=0)
    assert min(norms)>1.e-7,min(norms)
    U=J/norms;R=U[:,:nb].T@U[:,nb:]
    xy=U.T@r
    p=xy[:nb,None];t=xy[None,nb:]
    a=norms[:nb,None];b=norms[None,nb:]
    den=1.-R*R
    # Only SN-only controls can have exactly collinear pairs. In that case
    # retain the common rank-one gain and suppress separate step estimates.
    singular=den<1.e-10
    assert np.min(den)>-1.e-9
    den=np.where(singular,np.nan,den)
    db=(p-R*t)/den/a;dw=(t-R*p)/den/b
    gain=np.where(singular,p*p,(p**2-2*R*p*t+t**2)/den)
    vb=1/(a*a*den);vw=1/(b*b*den);bw=-R/(a*b*den)
    def param(i):
        u=beta[i,:nb,None];v=beta[i,None,nb:]
        return q[i]-u*db-v*dw,V[i,i]+u*u*vb+v*v*vw+2*u*v*bw
    ell,vh=param(ih);M,vm=param(mb)
    return dict(chi=chi-gain,gap=gain.max()-gain,gain=gain,b=db,w=dw,sb=vb**.5,sw=vw**.5,
                cov_bw=bw,H=10**ell,sH=10**ell*(10**np.sqrt(vh)-1),M_far=M-z['offset'],sM_far=vm**.5,
                hbase=10**q[ih],sbase=10**q[ih]*(10**np.sqrt(V[ih,ih])-1),chi0=chi,
                eb=eb,ew=ew,units=U,cor=R,best_one=max(np.max(p*p),np.max(t*t)),
                no_B=t.flatten()**2,no_W=p.flatten()**2)
def neighbor(c,i,j):
    return min((c[x,y]-c[i,j],x,y) for x in range(max(0,i-1),min(len(c),i+2))
                for y in range(max(0,j-1),min(c.shape[1],j+2)) if (x,y)!=(i,j))
def cell(f,i,j):
    c=f['chi'];eb,ew=f['eb'],f['ew']
    v,u,w=neighbor(c,i,j)
    return dict(ilo=i,jlo=j,B_lo=eb[i],B_hi=eb[i+1],W_lo=ew[j],W_hi=ew[j+1],
         margin=v,local=v>1e-8,neighbor_dB=u-i,neighbor_dW=w-j,
         **{k:f[k][i,j] for k in ('chi','gap','gain','b','sb','w','sw','cov_bw','H','sH','M_far','sM_far')},
         gain_add_B=f['gain'][i,j]-f['no_B'][j],gain_add_W=f['gain'][i,j]-f['no_W'][i])
def target(f,x=50.,y=23.):
    return cell(f,idx(f['eb'],x),idx(f['ew'],y))
def show(code='V99',**kwargs):
    for method in METHODS:
        for idl in (False,True):
            z=prepare(code,method,idl,**kwargs)
            f=fit(z)
            i,j=idx(f['eb'],50),idx(f['ew'],23)
            a,b=np.unravel_index(f['chi'].argmin(),f['chi'].shape)
            v,x,y=neighbor(f['chi'],i,j)
            best=cell(f,a,b);tar=target(f);n=cell(f,x,y)
            print(method,int(idl),'shape',f['chi'].shape,'H',round(f['hbase'],3),round(tar['H'],3),'gap',round(tar['gap'],3),'margin',round(v,3),'move',x-i,y-j,'adjLocal',n['local'],'best',np.round([best[k] for k in ('B_lo','B_hi','W_lo','W_hi','gain','H')],3),'target',np.round([tar[k] for k in ('b','sb','w','sw')],3))
if __name__=='__main__':verify();show()
