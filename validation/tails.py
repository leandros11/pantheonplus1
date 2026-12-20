"""Paired full and trimmed V00 null scans. Run from the supplement root.
The Gaussian reference replays the main calculations. A conditional Gaussian
completion tests the legacy 150k controls and supplies the t5 comparison.
"""
from refit import *
def canonical(m,seed,N):
    x,h,_=sc.experiment(m)
    y,_=sc.profile(x,'none',0,0)
    diag=np.zeros((4,N))
    v=sc.sim.remeasure(x,None,None,np.random.default_rng(seed),N,diagnostics=diag)
    hits=v[1]>=y['peak']
    k=int(hits.sum())
    trim=int(sum(diag[0]>=y['peak']))
    edge=sum(hits&np.isin(diag[1],[1,len(h)-1]))
    f=sum(v[0]>=y['gain'])
    assert np.all(diag[3]<=v[1]+1e-8)
    return dict(method=m,SN_error='Gaussian',N=N,seed=seed,fix=f,hits=k,trim8hits=trim,p_trim8=(trim+1)/(N+1),
                extreme_one_host=edge,p20=(f+1)/(N+1),pscan=(k+1)/(N+1),mc_se=np.sqrt((k/N)*(1-k/N)/N),
                with_flow=int(sum(diag[2])),extra_hits=int(sum(hits&(diag[3]<y['peak']))))
def robust(m,df,seed,N=150000):
    w,(s,G,cen,cross,muC,_,hosts,d),_=getfit(m,'V00')
    r,t,A,y,E,b,*_=fx.system(m)
    sig=t.sigma.to_numpy()
    H=(t.host.to_numpy()[:,None]==hosts).astype(float)
    Q=la.orth(A)
    U=-E@H
    U=U-Q@(Q.T@U)
    assert np.allclose(U.T@U,G)
    assert np.allclose(y@U,s)
    T=U.T@E*sig
    J=np.block([[G-T@T.T,cross],[cross.T,muC]])
    val,vec=la.eigh(J)
    assert val.min()>-1.e-8
    Z=vec[:,val>1.e-11]*np.sqrt(val[val>1.e-11])
    assert np.max(abs(Z@Z.T-J))<1.e-8
    assert np.allclose((E*sig).T@(E*sig),np.eye(len(t)))
    # Check that the independent reconstruction matches the main fit.
    main,hh,_=sc.experiment(m)
    nh=len(hh)
    assert np.array_equal(hh,hosts)
    for a,b in [(G,main.G[:nh,:nh]),(cen,main.mu0),(cross,main.Csd[:nh]),(muC,main.Cdd),(s,main.s[:nh])]:
        np.testing.assert_allclose(a,b,rtol=0,atol=2.e-8)
    # Condition the flow scores on the original draws and add their remaining noise.
    # This leaves every original host draw, including its SN perturbation, unchanged.
    _,_,_,hf,_,f=sc.source('V00',m)
    assert sc.maskflow(hf,'native',74.).all()
    L=la.cholesky(f['C'],lower=True)
    F=la.solve_triangular(L,.2*(f['U'][:,None]/74.==main.g),lower=True)
    V=np.pad(F,((len(A)-len(F),0),(0,0)))
    V=V-Q@(Q.T@V)
    np.testing.assert_allclose(V.T@V,main.G[nh:,nh:],atol=1.e-9)
    np.testing.assert_allclose(V.T@U,main.G[nh:,:nh],atol=1.e-9)
    Tf=V.T@E*sig
    crossF=np.column_stack([main.G[nh:,:nh]-Tf@T.T,main.Csd[nh:]])
    link=crossF@la.pinv(Z.T)
    assert np.allclose(link@Z.T,crossF,atol=1.e-8)
    R=sc.sim.factor(main.G[nh:,nh:]-Tf@Tf.T-link@link.T)
    flow_mu=25.+5.*np.log10(main.g)
    rng=np.random.default_rng(seed)
    stream=seed+200000
    added=np.random.default_rng(stream)
    hit=fix=trim=edge=old=crossed=0
    cuts=np.sort(d)[1:]
    HH=(d[:,None]<cuts).astype(float)
    observed=(s@HH)**2/(HH*(G@HH)).sum(0)
    assert np.isclose(observed[7:-7].max(),w['Gmax'])
    c20=25+5*np.log10(20.)
    for i in range(0,N,768):
        n=min(N-i,768)
        u=rng.normal(size=(n,Z.shape[1]))
        x=u@Z.T
        sn=rng.standard_t(df,size=(n,len(t)))*np.sqrt((df-2)/df) if df else rng.normal(size=(n,len(t)))
        z=x[:,:nh]+sn@T.T
        mu=cen+x[:,nh:]
        sort=mu.argsort(axis=1)
        assert np.all(np.sort(mu,axis=1)[:,1]>25+5*np.log10(7.4))
        gs=G[sort[:,:,None],sort[:,None,:]]
        den=(2*np.tril(gs,-1).sum(axis=2)+np.diagonal(gs,axis1=1,axis2=2)).cumsum(axis=1)[:,:-1]
        scores=np.take_along_axis(z,sort,axis=1).cumsum(axis=1)[:,:-1]
        gain=scores**2/den
        k=(mu<c20).sum(axis=1)-1
        fix+=np.count_nonzero(gain[np.arange(len(k)),k]>=w['G20'])
        old+=sum(gain.max(1)>=w['Gmax'])
        maxval=gain.max(1)
        imax=gain.argmax(1)+1
        short=gain[:,7:-7].max(1)
        idx=np.where(mu.max(axis=1)>flow_mu[0])[0]
        if len(idx):
            crossed+=len(idx)
            j=np.searchsorted(flow_mu,mu[idx].max())
            g=np.column_stack([mu[idx],np.broadcast_to(flow_mu[:j],(len(idx),j))])
            score=np.column_stack([z[idx],u[idx]@link[:j].T+sn[idx]@Tf[:j].T+added.standard_normal((len(idx),len(R)))@R[:,:j]])
            order=g.argsort(axis=1)
            rows=main.G[order[:,:,None],order[:,None,:]]
            iv=(2*np.tril(rows,-1).sum(axis=2)+np.diagonal(rows,axis1=1,axis2=2)).cumsum(1)[:,:-1]
            scum=np.take_along_axis(score,order,axis=1).cumsum(1)[:,:-1]
            counts=(order<nh).cumsum(1)[:,:-1]
            good=(counts>0)&(counts<nh)
            vv=np.divide(scum**2,iv,out=np.zeros_like(iv),where=good)
            assert np.all(vv.max(1)>=maxval[idx]-1e-7)
            maxval[idx]=vv.max(1)
            imax[idx]=counts[np.arange(len(idx)),vv.argmax(1)]
            short[idx]=np.where((counts>=8)&(counts<=nh-8),vv,0.).max(1)
        hit+=np.count_nonzero(maxval>=w['Gmax'])
        trim+=np.count_nonzero(short>=w['Gmax'])
        edge+=np.count_nonzero((maxval>=w['Gmax'])&np.isin(imax,[1,nh-1]))
    return dict(method=m,SN_error='Gaussian' if not df else 't'+str(df),N=N,seed=seed,flow_seed=stream,fix=fix,hits=hit,
        trim8hits=trim,p_trim8=(trim+1)/(N+1),extreme_one_host=edge,p20=(fix+1)/(N+1),pscan=(hit+1)/(N+1),
        mc_se=np.sqrt((hit/N)*(1-hit/N)/N),with_flow=crossed,extra_hits=hit-old,host_only_hits=old)
if __name__=='__main__':
    rows=[];audit=[]
    for i,m in enumerate(['Pantheon+','SALT3']):
        a=canonical(m,52001+5*i,500000)
        ref=pd.read_csv('revision/one.csv').query("method==@m and case=='V00'").iloc[0]
        assert a['hits']==ref.kscan and a['fix']==ref.k20
        rows.append(a);print(a,flush=True)
        for df in [0,5]:
            row=robust(m,df,56321+10*i+df)
            print(row,flush=True)
            audit.append(row)
            if df:rows.append(row)
    pd.DataFrame(rows).to_csv(out/'tail_check.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'tail_reconciliation.csv',index=False)
