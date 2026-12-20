"""Two simulation conventions in Table VII. Run from the root of the supplement.
Compares conditional Gaussian ordering used in matched22 with a plug-in parametric
bootstrap that also fluctuates the joint fitted host moduli. Draws are paired.
"""
from fornax import *
sys.path.insert(0,"matched22")
import scan as m22
def run(N=200000):
    m22.save=lambda *a,**kw: None
    h,c,evt,hosts=m22.load()
    H=(evt.host.to_numpy()[:,None]==hosts).astype(float)
    ref=pd.read_csv("matched22/summary.csv")
    outcomes=[]
    for name in m22.IND:
        st=m22.stellar(h,c,hosts,name,False)
        C=st["cov"]
        for m in m22.METHOD:
            F=m22.prep(st,H,evt,m)
            tmp=ref[(ref.indicator==name)&(ref.method==m)].iloc[0]
            V,G=F["V"],F["G"]
            P=F["P"]
            A=H.T@P@np.linalg.cholesky(V)
            t=st["mu"]+C@F["score"]
            # s is the projected step score. C G C' is the conditional covariance
            # of the ordering errors when joint fitted moduli are held fixed.
            # The independent error on the fitted moduli restores marginal C.
            L=np.linalg.cholesky(C-C@G@C)
            assert np.allclose(L@L.T+C@A@A.T@C,C)
            D=m22.dist(st["mu"])
            obs=m22.profile(F,H,hosts,D).gain.max()
            assert abs(obs-tmp.gain)<1e-8
            bits,info=m22.info_lookup(G)
            rng=np.random.default_rng(int(tmp.seed))
            rng2=np.random.default_rng(int(tmp.seed)+12300000)
            yes1=yes2=differ=0
            def scan_order(s,mu):
                ind=np.argsort(mu,axis=1)[:,:-1]
                gain=np.take_along_axis(s,ind,axis=1).cumsum(axis=1)**2/info[bits[ind].cumsum(axis=1)]
                return gain.max(1)>=obs
            for i in range(0,N,5000):
                size=min(N-i,5000)
                s=rng.standard_normal((size,len(V)))@A.T
                mu=t-s@C
                a=scan_order(s,mu)
                b=scan_order(s,mu+rng2.standard_normal(mu.shape)@L.T)
                yes1+=int(sum(a));yes2+=int(sum(b));differ+=int(sum(a!=b))
            if N==200000: assert yes1==tmp.exceed
            outcomes.append(dict(method=m,indicator=name,N=N,seed=tmp.seed,hits_cond=yes1,hits_boot=yes2,
                p_cond=(yes1+1)/(N+1),p_boot=(yes2+1)/(N+1),mcse_diff=(differ-(yes1-yes2)**2/N)**.5/(N+1)))
    out=pd.DataFrame(outcomes);print(out.round(6).to_string(index=False))
    out.to_csv(OUT/'matched.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 200000)
