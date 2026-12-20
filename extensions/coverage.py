"""Sensitivity of the mapped Cepheid interval, Gaussian V00, Pantheon+, fixed true 20 Mpc cut."""
from checks_v00 import *
import sys
sys.path.insert(0,str(Path.cwd()/'revision'))
import joint_v00 as jv
def check(n=100000):
    m='Pantheon+'
    model,Z,J,L,ib,iw,fg,d=jv.terms(m)
    A=model['A'];Q=la.orth(A)
    U=Z-Q@(Q.T@Z);G=U.T@U
    r=len(ib)
    assert len(fg)==0 and len(iw)==37 and len(d)==r==47
    cen=25+5*np.log10(d);cut=25+5*np.log10(20.)
    seed=582112
    rng=np.random.default_rng(seed)
    spec=[(-.0142,.119),(-.0036,.119),(0.,.119),(.0071,.119),(.04,3.75*np.log10(1.04))]
    res={g:[] for g,b in spec}
    for start in range(0,n,768):
        nn=min(768,n-start)
        noise=rng.standard_normal((nn,len(A)))
        errors=noise@J.T
        s=noise@U
        for frac,b in spec:
            w=-2.5*4.65*np.log10(1.+frac)
            u=np.r_[(d[ib]<20.)*b,(d[iw]>=20.)*w]
            m0=cen+J@(Z@u);mc_mu=m0+errors
            score=s+G@u
            B=(mc_mu[:,ib]<cut).astype(float);W=(mc_mu[:,iw]>=cut).astype(float)
            z11=np.sum((B@G[:r,:r])*B,axis=1);z12=np.sum((B@G[:r,r:])*W,axis=1);z22=np.sum((W@G[r:,r:])*W,axis=1)
            det=z11*z22-z12*z12
            bw=(z11*np.sum(score[:,r:]*W,axis=1)-z12*np.sum(score[:,:r]*B,axis=1))/det
            err=np.sqrt(z11/det)
            if start==0:
                D=np.column_stack([A,Z[:,:r]@B[0],Z[:,r:]@W[0]])
                q,v,c=solve(D,noise[0]+Z@u)
                assert np.isclose(q[-1],bw[0]) and np.isclose(v[-1,-1],err[0]**2)
            res[frac].append(np.column_stack([bw,err,abs(bw-w)<=err,abs(bw-w)<=1.96*err]))
    for frac,b in spec:
        vals=np.vstack(res[frac]);a=vals.mean(axis=0)
        yield dict(frac=frac,b=b,w=-2.5*4.65*np.log10(1.+frac),seed=seed,n=n,mean_w=a[0],sd_w=vals[:,0].std(),mean_error=a[1],
                   one_sigma_coverage=a[2],nominal_95_coverage=a[3],mcse_95=np.sqrt(a[3]*(1.-a[3])/n))
if __name__=='__main__':
    d=pd.DataFrame(check())
    d.to_csv(out/'gravity_coverage.csv',index=False)
    print(d.round(6).to_string(index=False))
