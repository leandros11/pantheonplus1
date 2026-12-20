"""Independent range check with simultaneous common-slope refitting. Inputs from supplement."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
out=Path(__file__).parent
d=pd.read_csv('ancillary/btfr_galaxies.csv')
assert (np.diff(d.D)>=0).all()
x,y,sx,sy,D=[d[c].to_numpy() for c in ('logV','logM','slogV','slogM','D')]
x=x-2.;v=sy**2+.077**2
cut=np.flatnonzero(np.diff(D)>0)
selected=(D[cut+1]>7.4)&(D[cut]<80.54684444491)
s0=minimize_scalar(lambda s:np.sum((y-s*x-np.average(y-s*x,weights=1/(v+(s*sx)**2)))**2/(v+(s*sx)**2)),bounds=(1,7),method='bounded',options={'xatol':1.e-10}).x
a0=np.average(y-s0*x,weights=1/(v+(s0*sx)**2))
latent=x+s0*sx**2*(y-a0-s0*x)/(v+(s0*sx)**2)
def exact(X,Y):
    def f(s,k):
        val=Y-s*X; w=1/(v+(s*sx)**2)
        def res(t,z):
            return np.sum(z*(t-np.average(t,weights=z))**2)
        return res(val,w) if k==0 else res(val[:k],w[:k])+res(val[k:],w[k:])
    def q(k):return minimize_scalar(f,args=(k,),method='bounded',bounds=(1,7),options={'xatol':1e-10}).fun
    return q(0)-np.array([q(k+1) for k in cut])
obs=exact(x,y)
spec={'restricted':selected,'all':np.ones_like(selected)}
for tag,u in spec.items():
    i=np.where(u,obs,-1).argmax()
    print(tag,sum(u),D[cut[i]],D[cut[i]+1],obs[i],flush=True)
slope=np.linspace(1.7,6.1,45)
w=1/(v[None,:]+(slope[:,None]*sx)**2)
p=np.cumsum(w,axis=1)[:,cut]
R=w.sum(1)
def minimum(a):
    # Local fourth-order interpolation of each profile, validated against direct minimization.
    loc=np.argmin(a,axis=1)
    assert np.min(loc)>=2 and np.max(loc)<len(slope)-2
    ix=np.arange(len(a))[:,None];k=np.arange(a.shape[2])
    s,t,u,v0,w0=[a[ix,loc+j,k] for j in range(-2,3)]
    d1=(s-8*t+8*v0-w0)/12;d2=(-s+16*t-30*u+16*v0-w0)/24
    d3=(-s+2*t-2*v0+w0)/12;d4=(s-4*t+6*u-4*v0+w0)/24
    z=-d1/(2*d2)
    for it in range(3):z-=(d1+2*d2*z+3*d3*z*z+4*d4*z**3)/(2*d2+6*d3*z+12*d4*z*z)
    assert np.max(abs(z))<.55
    return u+z*(d1+z*(d2+z*(d3+z*d4)))
def gains(X,Y):
    v=Y[:,None,:]-slope[None,:,None]*X[:,None,:]-a0
    m=v*w;tot=m.sum(2)
    base=((m*v).sum(2)-tot**2/R)[:,:,None]
    sc=m.cumsum(2)[:,:,cut]-tot[:,:,None]*(p/R[:,None])
    return minimum(base)-minimum(base-sc**2/(p*(1-p/R[:,None])))
assert np.max(abs(gains(x[None,:],y[None,:])-obs))<.00005
N=100000;seed=161972
rng=np.random.default_rng(seed)
hits={k:0 for k in spec};errs=[]
for off in range(0,N,128):
    n=min(N-off,128)
    X=latent+sx*rng.standard_normal((n,len(x)))
    Y=a0+s0*latent+np.sqrt(v)*rng.standard_normal((n,len(x)))
    # Advance the generator through the simultaneous V99a ladder draws
    # in gravity/trials.py to compare exactly the same mock rotation samples.
    rng.standard_normal((n,521))
    G=gains(X,Y)
    for i in np.flatnonzero(np.any(np.column_stack([np.abs(G[:,u].max(1)-np.max(obs[u]))<2.e-4 for u in spec.values()]),axis=1)):
        G[i]=exact(X[i],Y[i])
    if off<512:
        err=np.max(abs(G[0]-exact(X[0],Y[0])))
        assert err<.0001,err
        errs.append(err)
    for name,u in spec.items():hits[name]+=sum(np.max(G[:,u],axis=1)>=np.max(obs[u]))
items=[]
for name,mask in spec.items():
    k=cut[np.where(mask,obs,-1).argmax()]
    f=(hits[name]+1)/(N+1)
    items.append(dict(restriction=name,n_splits=mask.sum(),gain=obs[mask].max(),left=D[k],right=D[k+1],draws=N,seed=seed,hits=hits[name],probability=f,mcse=np.sqrt(f*(1-f)/N)))
a=pd.DataFrame(items);a.to_csv(out/'rotation_checks.csv',index=False)
print(a.to_string(index=False),max(errs))
