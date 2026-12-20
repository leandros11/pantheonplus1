"""SN-free profile of the Cepheid-minus-TRGB distance modulus difference.
The 20 host positions are ordered by the pooled stellar GLS solution.
Conditional Gaussian simulation uses the uncorrelated pooled and residual
directions in the measured primary-distance block. No SN magnitudes enter.
"""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
r=np.load(p/'operators.npz')
A,C,W,K,y=[r[i] for i in ['A','C','W','K','y']]
err=abs(W@C@K.T).max()
assert err<1.e-10 and abs(K@A).max()<1.e-10 and np.max(np.abs(W@A-np.eye(A.shape[1])))<1.e-10
d=10**((pd.Series(W@y,index=r['host']).loc[r['both']].values-25)/5)
assert (np.diff(d)>0).all()
z=K@y;V=K@C@K.T;vi=np.linalg.inv(V);u=vi.sum(axis=1)
P=vi-np.outer(u,u)/u.sum()
n=len(z);near=np.arange(1,n)
T=(np.arange(n)[:,None]>=near).astype(float)
information=np.sum(T*(P@T),axis=0)
w=P@T/information
b=z@w;se=1./np.sqrt(information)
gain=(b/se)**2
assert np.max(abs(w.sum(axis=0)))<1.e-10
for j in range(len(near)):
    X=np.column_stack([np.ones(n),T[:,j]])
    q=np.linalg.solve(X.T@vi@X,X.T@vi@z)
    assert np.isclose(q[1],b[j],rtol=0,atol=1.e-10)
    r0=z-u@z/u.sum();r1=z-X@q
    assert np.isclose(r0@vi@r0-r1@vi@r1,gain[j])
g=pd.DataFrame(dict(lo=d[:-1],hi=d[1:],near=near,far=n-near,delta=b,se=se,gain=gain))
# Under a constant intercept, the standardized fitted steps have this joint distribution.
rng=np.random.default_rng(128117)
domains={'all_splits':np.full(n-1,True),'min_3':(near>=3)&(n-near>=3),
         '20_to_25':(g.hi.to_numpy()>=20)&(g.lo.to_numpy()<25)}
observed={name:gain[mask].max() for name,mask in domains.items()}
counts={name:0 for name in domains}
for i in range(100):
    noise=rng.standard_normal((2000,n))@np.linalg.cholesky(V).T
    values=((noise@w)/se)**2
    for name,mask in domains.items():counts[name]+=int((np.max(values[:,mask],axis=1)>=observed[name]).sum())
rows=[]
for name,mask in domains.items():
    peak=g.loc[np.where(mask,g.gain,-1).argmax()].to_dict()
    prob=(counts[name]+1)/200001
    rows.append(dict(scan=name,**peak,draws=200000,exceedances=counts[name],tail=prob,mcse=np.sqrt(prob*(1-prob)/200000),cells=mask.sum()))
print(g.round(4).to_string(index=False))
print(pd.DataFrame(rows).to_string(index=False))
g.to_csv(p/'stellar_steps.csv',index=False,float_format='%.13g')
pd.DataFrame(rows).to_csv(p/'stellar_test.csv',index=False,float_format='%.13g')
