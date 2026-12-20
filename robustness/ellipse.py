"""Joint coverage of the Fig. 5(b) ellipse for Pantheon+.
Use the same fiducial host centroids as the paper and the supplement's compact joint 
linear construction. Remeasure the stellar ordering. Also evaluate genuinely fixed labels.
"""
from fornax import *
from scipy import linalg as la
sys.path.insert(0,str(Path.cwd()/"revision"))
import joint_v00 as jv
def run(n=100000):
    m="Pantheon+"
    model,Z,J,L,ib,iw,fg,d=jv.terms(m)
    A=model['A'];Q=la.orth(A)
    U=Z-Q@(Q.T@Z);G=U.T@U
    r=len(ib)
    assert len(fg)==0 and len(iw)==37 and len(d)==r==47
    cen=25+5*np.log10(d);cut=25+5*np.log10(20.)
    seed=582112
    rng=np.random.default_rng(seed)
    spec=[('null',0.,0.),('local',.119,.018),('stronger_G',3.75*np.log10(1.04),-2.5*4.65*np.log10(1.04))]
    res={}
    for start in range(0,n,768):
        nn=min(768,n-start)
        noise=rng.standard_normal((nn,len(A)))
        errors=noise@J.T
        s=noise@U
        for tag,b,w in spec:
            u=np.r_[(d[ib]<20.)*b,(d[iw]>=20.)*w]
            mc_mu=cen+J@(Z@u)+errors
            score=s+G@u
            for order in ["fixed","remeasured"]:
                obs=mc_mu if order=='remeasured' else np.broadcast_to(cen,mc_mu.shape)
                B=(obs[:,ib]<cut).astype(float);W=(obs[:,iw]>=cut).astype(float)
                a=np.sum((B@G[:r,:r])*B,axis=1);h=np.sum((B@G[:r,r:])*W,axis=1)
                f=np.sum((W@G[r:,r:])*W,axis=1)
                det=a*f-h**2
                assert np.all(det>0)
                v=np.sum(score[:,:r]*B,axis=1)
                z=np.sum(score[:,r:]*W,axis=1)
                bhat=(f*v-h*z)/det
                what=(a*z-h*v)/det
                R=a*(bhat-b)**2+2*h*(bhat-b)*(what-w)+f*(what-w)**2
                if start==0:
                    D=np.column_stack([A,Z[:,:r]@B[0],Z[:,r:]@W[0]])
                    q,V,c=solve(D,noise[0]+Z@u)
                    assert np.allclose(q[-2:],[bhat[0],what[0]])
                    assert np.isclose(R[0],solve(A,noise[0]+Z@u-D[:,-2:]@[b,w])[2]-c)
                res.setdefault((tag,b,w,order),[]).append(np.c_[bhat,what,R<=2.30,R<=6.18,abs(what-w)<=1.96*np.sqrt(a/det)])
    rows=[]
    for (tag,b,w,order),vals in res.items():
        a=np.vstack(vals).mean(0)
        rows.append(dict(case=tag,b=b,w=w,ordering=order,n=n,seed=seed,mean_b=a[0],mean_w=a[1],
                    joint_2p30=a[2],joint_6p18=a[3],w_1p96=a[4]))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'ellipse.csv',index=False)
    print(out.round(6).to_string(index=False))
if __name__=="__main__":run(int(sys.argv[1]) if len(sys.argv)>1 else 100000)
