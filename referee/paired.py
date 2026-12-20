"""Compare two stellar indicators for the 22 shared SNe on the same hosts."""
import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
folder=p.parent/'matched22'
sn=pd.read_csv(folder/'events.csv')
h=pd.read_csv(folder/'hosts.csv').sort_values('host')
names=h.host.to_list()
C=pd.read_csv(folder/'modulus_cov.csv',index_col=0)
assert list(C)==[x+'_'+k for x in ('Cepheid','TRGB') for k in names]
cm=C.to_numpy()
assert np.allclose(cm,cm.T)
H=(sn.host.to_numpy()[:,None]==np.array(names)).astype(float)
Op=np.load(p.parent/'paper_plan/operators.npz')
pool=pd.Series(10**((Op['W']@Op['y']-25.)/5),index=Op['host']).loc[names].to_numpy()
row=[]
for m in ['Pantheon+','SALT3','CSP','BayeSN']:
 E=np.diag(sn['sigma_'+m]**2)
 for d in [20.,23.2]:
  for choice in ['native','Cepheid','TRGB','pooled']:
   mu=[];key=[];est=[];err=[];weights=[]
   for j,k in enumerate(['Cepheid','TRGB']):
    order=(pool if choice=='pooled' else h['D_'+(k if choice=='native' else choice)].to_numpy())
    key.append(set(h.host[order<d]))
    y=sn[m].to_numpy()-H@h['mu_'+k].to_numpy()
    IX=slice(20*j,20*(j+1))
    cov=E+H@cm[IX,IX]@H.T
    X=np.column_stack([np.ones(len(y)),H@(order>=d)])
    Z=np.linalg.solve(cov,X)
    W=np.linalg.solve(X.T@Z,Z.T)[1]
    est.append(W@y);err.append(W@cov@W);weights.append(W)
   cross=E+H@cm[:20,20:]@H.T
   diff=est[1]-est[0]
   se=np.sqrt(sum(err)-2*weights[0]@cross@weights[1])
   row.append(dict(method=m,cut=d,ordering=choice,nearC=len(key[0]),nearT=len(key[1]),swap=' '.join(sorted(key[0]^key[1])),
      C=est[0],Cerr=err[0]**.5,T=est[1],Terr=err[1]**.5,diff=diff,se=se,z=diff/se))
t=pd.DataFrame(row)
print(t[t.method=='Pantheon+'].round(4).to_string(index=False))
t.to_csv(p/'paired.csv',index=False,float_format='%.12g')
