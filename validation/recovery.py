"""Recovery tests for fixed latent host distances. Execute from the supplement root.
No observational classifications are reused in fitting the simulated data."""
from refit import *
import joint_v00 as jv
def recover(m,seed,n):
    z,Z,J,L,ib,iw,fg,d=jv.terms(m)
    A=z['A'];q=la.lstsq(A,z['y'])[0]
    assert len(ib)==len(d)==47 and len(iw)==37 and not len(fg)
    assert np.allclose(J@A,L)
    # Use the stellar ordering estimates as fixed true distances of mock hosts.
    mu=25+5*np.log10(d)
    q+=la.lstsq(L,mu-L@q)[0]
    base=A@q
    assert np.allclose(J@base,mu)
    Q=la.orth(A)
    U=Z-Q@(Q.T@Z)
    G=U.T@U
    r=len(ib)
    # Positive b makes the near SN magnitude smaller. Positive w shifts the published far Cepheid moduli up.
    assert np.allclose(J@Z[:,:r],0.,atol=1.e-9)
    rng=np.random.default_rng(seed)
    spec=[('SN20',20.,.111,0.),('SN23',23.1,.111,0.),
          ('joint20',20.,.119,.018),('gravity20',20.,3.75*np.log10(1.04),-2.5*4.65*np.log10(1.04))]
    res={k:[] for k,_,_,_ in spec}
    # Repeat the ordering and fits in every trial. Reuse the same noise for sensitivity comparisons.
    for i in range(0,n,768):
        nn=min(n-i,768); rows=np.arange(nn)
        noise=rng.standard_normal((nn,len(base)))
        dc=noise@J.T;sc0=noise@U
        for tag,D,b,w in spec:
            actual=d[ib]<D
            u=np.r_[actual*b,(d[iw]>=D)*w]
            shift=Z@u
            obs=10**((mu+dc+J@shift-25)/5)
            sb=sc0+u@G
            B=(obs[:,ib]<D).astype(float);W=(obs[:,iw]>=D).astype(float)
            gbb=(B*(B@G[:r,:r])).sum(1)
            gww=(W*(W@G[r:,r:])).sum(1)
            gbw=(B*(W@G[r:,:r])).sum(1)
            p=(B*sb[:,:r]).sum(1);v=(W*sb[:,r:]).sum(1)
            det=gbb*gww-gbw**2
            assert np.all(det>0)
            b1=p/gbb; b2=(p*gww-v*gbw)/det;w2=(v*gbb-p*gbw)/det
            correct=(B==actual).all(1)
            # Directly refit the full whitened data for a subset of trials.
            if i==0:
                for a in range(4):
                    y=base+noise[a]+shift
                    assert np.allclose(10**((J@y-25)/5),obs[a])
                    P=np.column_stack([A,Z[:,:r]@B[a]])
                    assert np.allclose(la.lstsq(P,y)[0][-1],b1[a],atol=1.e-8)
                    P=np.column_stack([P,Z[:,r:]@W[a]])
                    assert np.allclose(la.lstsq(P,y)[0][-2:],[b2[a],w2[a]],atol=1.e-8)
            vals=np.column_stack([b1,b2,w2,correct,abs(b1-b)<=gbb**-.5,
                                   abs(b2-b)<=np.sqrt(gww/det),abs(w2-w)<=np.sqrt(gbb/det)])
            if w==0.:
                order=np.argsort(obs[:,ib],axis=1)
                ds=np.take_along_axis(obs[:,ib],order,axis=1)
                assert np.all(ds[:,1]>7.4)
                S=np.take_along_axis(sb[:,:r],order,axis=1).cumsum(1)[:,:-1]
                gs=G[order[:,:,None],order[:,None,:]]
                info=(2*np.tril(gs,-1).sum(axis=2)+np.diagonal(gs,axis1=1,axis2=2)).cumsum(axis=1)[:,:-1]
                gain=S*S/info
                k=gain.argmax(1)
                win=(obs[:,ib]<ds[rows,k+1,None])
                if i==0:
                    assert np.allclose(gain[rows,B.sum(1).astype(int)-1],p*p/gbb)
                    assert np.allclose((win*sb[:,:r]).sum(1)**2/np.sum((win@G[:r,:r])*win,axis=1),gain[rows,k])
                vals=np.column_stack([vals,(win==actual).all(1),
                      (ds[rows,k]<25.)&(ds[rows,k+1]>=20.),gain[rows,k]])
            res[tag].append(vals)
    for tag,D,b,w in spec:
        t=np.vstack(res[tag])
        item=dict(method=m,tag=tag,N=n,seed=seed,D=D,b=b,w=w,mean_b=t[:,0].mean(),sd_b=t[:,0].std(ddof=1),
            mean_b_joint=t[:,1].mean(),mean_w_joint=t[:,2].mean(),sd_b_joint=t[:,1].std(ddof=1),
            sd_w_joint=t[:,2].std(ddof=1),true_partition_fixed=t[:,3].mean(),cover_b=t[:,4].mean(),
            cover_b_joint=t[:,5].mean(),cover_w_joint=t[:,6].mean())
        if w==0.:
            item.update(true_partition_scan=t[:,7].mean(),intersects_20_25=t[:,8].mean(),median_peak=np.median(t[:,9]))
        yield item
if __name__=='__main__':
    df=pd.DataFrame([a for i,m in enumerate(['Pantheon+','SALT3']) for a in recover(m,582112+i,100000)])
    df.to_csv(out/'recovery.csv',index=False)
    print(df.round(5).to_string(index=False))
