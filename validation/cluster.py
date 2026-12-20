"""Sensitivity checks for the adopted SN group, and common-weight matched analysis.
Run next to refit.py from the root of the unpacked computational supplement.
"""
from refit import *
from dataclasses import replace
from scipy.special import ndtr
import sensitivity as sy

def cluster(m):
    r,h,t,hf,R,f=sc.source('V00',m)
    # Inspect the actual group links of the V00 network, including SBF-only hosts.
    gLinks=R['A'][r.n_hostrows:r.ieq_sn1a_start]
    groupColumn=np.where((gLinks!=0).sum(axis=0)==7)[0].item()
    isg=(gLinks[:,groupColumn]!=0)
    maskHost=np.any(gLinks[isg]!=0,axis=0)
    isF=np.any(R['A'][r.ieq_sn1a_start+np.arange(len(t))][:,maskHost]!=0,axis=1)
    linked=sorted(set(t.host[isF]))
    assert linked==['N1380','N1404']
    names={'selected':sorted(fx.NEAR),'four_hosts':sorted(fx.NEAR+['N1380']),'network_linked':linked}
    for i,(tag,selected) in enumerate(names.items()):
        group=t.host.isin(selected).to_numpy(float)
        for omit in [True,False]:
            # Apply rank-one perturbation to only the SN covariance. Restore cached data immediately.
            if omit:
                x=sy.reduced(m,selected)
            else:
                ids=r.ieq_sn1a_start+np.arange(len(t))
                block=np.ix_(ids,ids)
                pre=R['C'][block].copy()
                try:
                    R['C'][block]=pre+.05**2*np.outer(group,group)
                    x=sy.reduced(m,[])
                finally:
                    R['C'][block]=pre
            common,prof=sc.profile(x,tag,0,0)
            meta=dict(method=m,group=tag,n_events=int(group.sum()),test='omit_SN' if omit else 'tau_0.05',b20=common['b'],se20=common['se'],G20=common['gain'],Gmax=common['peak'],lo=common['lo'],hi=common['hi'])
            seed=211987+int(omit)+i*10+(0 if m=='Pantheon+' else 500)
            assert not len(x.g) or x.g.min()>x.d.max()
            N=100000
            draws=sc.sim.remeasure(x,None,None,np.random.default_rng(seed),N)
            k=np.count_nonzero(draws[1]>=common['peak'])
            p=(k+1)/(N+1.)
            yield dict(meta,seed=seed,N=N,k=k,pscan=p,mcse=np.sqrt(p*(1-p)/N))

def matched():
    hosts0=sc.source('V00','BayeSN')[2].copy()
    ids=hosts0.id
    hosts=np.unique(hosts0.host)
    assert len(ids)==50 and len(hosts)==42
    r,h,_,_,R,_=sc.source('V00','Pantheon+')
    ix=h.index[(h.anchor=='N4258')&h.host.isin(hosts)].to_numpy()
    Z=(h.loc[ix].host.to_numpy()[:,None]==hosts).astype(float)
    mu,HC,T=sc.sim.gls(R['y'][ix],Z,R['C'][np.ix_(ix,ix)])
    H=(hosts0.host.to_numpy()[:,None]==hosts).astype(float)
    D=hosts0.host.map(sc.orders('V00')['cut']).to_numpy()
    F=np.column_stack([np.ones(len(ids)),(D>=20).astype(float)])
    assert sum(D<20)==18
    base=sc.source('V00','Pantheon+')[2].set_index('id').loc[ids]
    for m in ['Pantheon+','SALT3','CSP','BayeSN']:
        t=sc.source('V00',m)[2].set_index('id').loc[ids]
        assert list(t.host)==list(hosts0.host)
        for which,sigma in [('native',t.sigma.to_numpy()),('Pantheon+',base.sigma.to_numpy())]:
            # Equation 22. Reusing the statistical weight of a different reduction
            # is a diagnostic only. Use its true covariance for the sandwich variance.
            V=H@HC@H.T+np.diag(sigma**2)
            X=la.solve(V,F,assume_a='pos')
            W=la.solve(F.T@X,X.T)
            M=t.m0_Bi.to_numpy()-H@mu
            b=W[1]@M
            S=H@HC@H.T+np.diag(t.sigma.to_numpy()**2)
            assert np.allclose(W@F,np.eye(2))
            yield dict(method=m,weights=which,median_sigma=np.median(t.sigma),b=b,se_under_native_covariance=(W[1]@S@W[1])**.5)
if __name__=='__main__':
    out1=pd.DataFrame(matched())
    print(out1.to_string(index=False),flush=True)
    out1.to_csv(out/'common_weights.csv',index=False)
    g=[]
    for m in ['Pantheon+','SALT3']:
        r,h,t,hf,R,f=sc.source('V00',m)
        k=sc.ref.order_matrix(h,np.array(['N4639','N5584']),R,R['A'])
        l=k[1]-k[0]
        print('Gap of estimated moduli, standard error, plug-in reversal prob',l@R['y'],np.sqrt(l@R['C']@l),ndtr(-l@R['y']/np.sqrt(l@R['C']@l)),flush=True)
        for item in cluster(m):
            print(m,item['group'],item['test'],item['n_events'],*[round(item[key],5) for key in ['b20','se20','Gmax','lo','hi','pscan']],flush=True)
            g.append(item)
    pd.DataFrame(g).to_csv(out/'cluster_check.csv',index=False)
