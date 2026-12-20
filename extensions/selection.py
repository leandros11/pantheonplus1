from checks_v00 import *
def selected_derivatives(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    near=d<20
    b=Z@(np.r_[d,fg]<20.)
    X=np.column_stack([A,b]);theta=np.linalg.lstsq(X,y,rcond=None)[0]
    Q=la.orth(X)
    assert Q.shape[1]==X.shape[1]
    P=lambda x:x-Q@(Q.T@x)
    S=E@H
    U=P(S);G=U.T@U; obs=U.T@P(y)
    lever=np.linalg.pinv(X)[-1]@S
    Jp=P(J.T).T
    target=J@X@theta
    return X,theta,y,J,Jp,target,S,lever,G,obs,hosts,near,U

def derivative_sets(H,G,lever,near):
    L=[]
    for sel in (near,~near):
        groups=np.array(list(combinations(np.where(sel)[0],3)))
        W=np.eye(len(near))[groups].sum(1).T
        scale=np.sqrt((W*(G@W)).sum(0))
        L.append((W/scale,(lever@W)/scale))
    return L
def apply_rule(eta,b0,G,Q1,Q2):
    # Independent ordering on each side by largest signed decrease in fitted b.
    U,l=Q1;B,r=Q2
    a=eta@U; d=eta@B
    i=(a*l).argmax(1);j=(d*r).argmax(1)
    ids=np.arange(len(i))
    h=(U[:,i]*(G@B[:,j])).sum(0)
    x=a[ids,i];z=d[ids,j]
    return b0-(l[i]*(x-h*z)+r[j]*(z-h*x))/(1-h*h),i,j
def test(m):
    X,theta,y,J,Jp,target,S,lever,G,obs,hosts,near,U=selected_derivatives(m)
    c20=25+5*np.log10(20.)
    W=np.vstack([U.T,Jp]);T=la.qr(W.T,mode='economic')[1]
    seed=74531+int(m=='SALT3')
    rng=np.random.default_rng(seed)
    n=200000;groups=derivative_sets(hosts,G,lever,near)
    act,i,j=apply_rule(obs[None,:],theta[-1],G,*groups)
    ii=groups[0][0][:,i[0]]>0;jj=groups[1][0][:,j[0]]>0
    q=solve(np.column_stack([X,S@ii,S@jj]),y)[0]
    assert np.isclose(q[-3],act[0])
    print('Selected',m,hosts[ii],hosts[jj],act[0],flush=True)
    stats=[]
    for start in range(0,n,512):
        vals=rng.standard_normal((min(n-start,512),len(T)))@T
        same=((target+vals[:,47:]<c20)==near).all(1)
        res,_,_=apply_rule(vals[:,:47],theta[-1],G,*groups)
        stats.append(np.c_[same,(abs(res)<=abs(act[0]))])
    st=np.vstack(stats)
    return [dict(method=m,condition=tag,seed=seed,drawn=n,used=sum(sel),hits=st[sel,1].sum(),frequency=st[sel,1].mean(),mcse=st[sel,1].std()/np.sqrt(sum(sel)),b_after=act[0]) for tag,sel in [('held_labels',np.ones(n,bool)),('same_labels',st[:,0])]]
if __name__=='__main__':
    df=pd.DataFrame([item for m in ['Pantheon+','SALT3'] for item in test(m)])
    print(df.to_string(index=False))
    df.to_csv(out/'selection_checks.csv',index=False)
