"""Observed cut profiles using direct GLS refits for all four reductions. 
No step, B only, free Fornax mean, and free Fornax plus coverage means.
Only the final diagnostic results are written. No files in revision/ are replaced.
"""
from fornax import *
from scipy import linalg as la
def run():
    data=[]
    for m in METHODS:
        r,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        S=E@H
        F=S@np.isin(hosts,FHOSTS)
        edges=np.unique(np.r_[d,fg[(fg<=max(d))&(fg>=min(d))]])
        main=pd.read_csv("revision/one.csv").query("method==@m and case=='V00'").iloc[0]
        specs=[("baseline",X),("F",np.c_[X,F]),("FC",np.c_[X,F,S@C,S@T])]
        for label,A in specs:
            q,V,chi=solve(A,y)
            rows=[]
            for lo,hi in zip(edges[:-1],edges[1:]):
                D=(lo+hi)/2
                cut=Z@(np.r_[d,fg]<D)
                AA=np.c_[A,cut]
                # Apply orthogonal transformations to the full design at each trial.
                tri=la.qr(np.c_[AA,y],mode="r",check_finite=False)[0][:AA.shape[1]+1]
                gain=chi-tri[-1,-1]**2
                b=tri[-2,-1]/tri[-2,-2]
                se=1./abs(tri[-2,-2])
                assert abs(gain-(b/se)**2)<1.e-6
                rows.append(dict(method=m,model=label,lo=lo,hi=hi,b=b,se=se,gain=gain))
            tab=pd.DataFrame(rows)
            v=tab[(tab.lo<20)&(tab.hi>=20)].iloc[0]
            z=tab.loc[tab.gain.idxmax()]
            if label=='baseline':
                assert np.allclose([v.b,v.se,z.gain,z.lo,z.hi],[main.b,main.se,main.peak,main.lo,main.hi])
            else:
                model='reference' if label=='F' else 'coverage'
                mm=pd.read_csv(OUT/'models.csv').query("method==@m and model==@model").iloc[0]
                assert np.allclose([v.b,v.se,z.gain,z.lo,z.hi],[mm.b20,mm.se20,mm.peak,mm.lo,mm.hi])
            print(m,label,len(tab),v.b,v.se,z.gain,z.lo,z.hi)
            data.extend(rows)
    pd.DataFrame(data).to_csv(OUT/'profiles.csv',index=False)
if __name__=="__main__":run()
