"""Host-by-host diagnostic with an NGC 4258 stellar modulus, following Eq. (22).
The ordering distances are measured separately from the V00 stellar rows, just as in the manuscript.
"""
from refit import *
def data():
    r,t,hf,f,X,Y,C,K,wh,wd,hosts,pos,ic=sc.rung('Pantheon+')
    h=sc.source('V00','Pantheon+')[1]
    ix=h.index[(h.anchor=='N4258')&h.host.isin(hosts)].to_numpy()
    Z=(h.loc[ix].host.to_numpy()[:,None]==hosts).astype(float)
    mu,HC,T=sc.sim.gls(Y[ix],Z,C[np.ix_(ix,ix)])
    H=(t.host.to_numpy()[:,None]==hosts).astype(float)
    wt=H.T*t.sigma.to_numpy()**-2
    W=wt/wt.sum(1,keepdims=True)
    M=W@t.m0_Bi.to_numpy()-mu
    V=HC+np.diag(1/wt.sum(1))
    D=10**((K@Y-25)/5)
    X=np.column_stack([D<20,D>=20]).astype(float)
    q=la.solve(V,X,assume_a='pos')
    c=la.inv(q.T@X)
    theta=c@(q.T@M)
    step=np.array([-1.,1.])
    b=step@theta;sb=np.sqrt(step@c@step)
    ref=pd.read_csv('revision/controls.csv')
    row=ref[(ref.method=='Pantheon+')&(ref.case=='stellar')].iloc[0]
    assert np.isclose(b,row.b) and np.isclose(sb,row.se)
    print('Locations of the two stellar-only GLS means, step, error',theta,b,sb)
    cats=np.where(np.isin(hosts,fx.NEAR+['N1380']),'Fornax',np.where(np.isin(hosts,fx.FAR),'distant triplet','other'))
    out1=pd.DataFrame(dict(host=hosts,events=[' '.join(t.loc[t.host.eq(g),'SN'].to_list()) for g in hosts],n=H.sum(0).astype(int),Dorder=D,s_D=D*np.sqrt(np.diag(K@C@K.T))*np.log(10)/5,M=M,s_M=np.sqrt(np.diag(V)),category=cats,mean=X@theta))
    return out1.sort_values('Dorder')
if __name__=='__main__':
    d=data()
    d.to_csv(out/'hosts.csv',index=False)
    print(d[['host','Dorder','M','s_M']].round(3).to_string(index=False))
