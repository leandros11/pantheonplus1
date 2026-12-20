"""Independent V00 diagnostics. Run with Python from root of the extracted computational supplement."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy import linalg as la
from scipy.stats import chi2
from itertools import combinations
out=Path(__file__).parent
inp=Path('full_H0DN/inputs')
def mat(C):
    lam,U=np.linalg.eigh(C)
    assert min(lam)>-1.e-10
    k=lam>1.e-10
    return (U[:,k]/lam[k]**.5).T
def get(m):
    r=pd.read_csv(inp/'released.csv').query("network=='V00' and method==@m").iloc[0]
    key='V00_'+r.tag
    h=pd.read_csv(inp/(key+'_host.csv'));e=pd.read_csv(inp/(key+'_sn.csv'))
    W=np.load(inp/(key+'.npz'));A,C,y=W['A'],W['C'],W['y']
    sn=r.ieq_sn1a_start+np.arange(len(e))
    assert np.allclose(y[sn],e.m0_Bi) and np.allclose(y[:len(h)],h.mu_host)
    assert len(e.SN.unique())==len(e) and np.allclose(C[sn,sn],e.sigma**2)
    hosts=np.unique(e.host)
    H=(e.host.to_numpy()[:,None]==hosts).astype(float)
    ce=h.method.str.startswith('ceph')
    tr=h.method.str.startswith('trgb')
    assert (ce|tr).all()
    onlyC=~np.isin(hosts,h.host[tr]);onlyT=~np.isin(hosts,h.host[ce])
    order=np.zeros((len(hosts),len(y)))
    for sel in (h.index,h.index[ce]):
        group=np.unique(h.host.iloc[sel])
        D=(h.host.iloc[sel].to_numpy()[:,None]==group).astype(float)
        wh=mat(C[np.ix_(sel,sel)])
        op=np.linalg.pinv(wh@D)@wh
        for j,k in enumerate(hosts):
            if k in group:
                order[j]=0;order[j,sel]=op[np.searchsorted(group,k)]
    mu=order@y; d=10**((mu-25)/5)
    assert max(d[onlyT])<20 and min(d[onlyC])>=20 and sum(~(onlyC|onlyT))==20
    # Native calibrator/flow overlap removed by event identity.
    def keyid(x):
        a=str(x).upper().removeprefix('SN').replace('ASASSN-','ASAS').replace('ASASSN','ASAS')
        return '2015SO' if a=='ASAS15SO' else a
    flow=pd.read_csv(inp/(r.tag+'_flow.csv'))
    vf=np.load(inp/(r.tag+'_flow.npz'))
    use=~flow.name.map(keyid).isin(e.SN.map(keyid)).to_numpy()
    assert use.sum()=={'Pantheon+':277,'SALT3':265,'CSP':283,'BayeSN':69}[m]
    Df=vf['U'][use]/74.
    fX=np.zeros((sum(use),A.shape[1]));fX[:,r.ihub]=1;fX[:,r.iabs]=-.2
    fy=vf['alpha'][use]+5
    i=np.arange(len(y))!=r.ieq_h0_m1a
    w=mat(C[np.ix_(i,i)])
    R=la.solve_triangular(la.cholesky(vf['C'][np.ix_(use,use)],lower=True),np.eye(sum(use)),lower=True)
    X=np.vstack([w@A[i],R@fX]);Y=np.r_[w@y[i],R@fy]
    J=np.pad(order@C[:,i]@w.T,((0,0),(0,sum(use))))
    assert np.allclose(J@Y,mu) and np.allclose(J@J.T,order@C@order.T)
    ca=np.eye(len(y))[:,sn]; E=np.pad(w@ca[i],((0,sum(use)),(0,0)))
    B=-E@H
    # Flow rows can introduce partitions if they lie inside the stellar range.
    # Include all that can enter any simulated scan. Check this bound below.
    fg=np.unique(Df[Df<=210])
    F=.2*R@(Df[:,None]==fg)
    Z=np.column_stack([B,np.pad(F,((len(w),0),(0,0)))])
    Cw=np.zeros(len(y));Cw[h.index[ce]]=h.host[ce].map(dict(zip(hosts,d))).ge(20.).to_numpy()
    wc=np.r_[w@Cw[i],np.zeros(len(R))]
    return r,X,Y,J,E,H,hosts,d,Z,fg,onlyC,onlyT,wc
def solve(A,y):
    v=np.linalg.lstsq(A,y,rcond=None)[0];res=y-A@v
    return v,np.linalg.inv(A.T@A),res@res
def scan(X,y,Z,d,J,fg,n,seed):
    c,V,ch=solve(X,y);Q=la.orth(X)
    assert Q.shape[1]==X.shape[1]
    z=Z-Q@(Q.T@Z);s=z.T@(y-X@c)
    eps=J@X@c;G=z.T@z
    distances=np.r_[d,fg]
    cut=np.unique(distances[(distances>=d.min()) & (distances<=d.max())])
    Sel=(distances[:,None]<cut[1:]).astype(float)
    info=(Sel*(G@Sel)).sum(0)
    ok=info>1.e-7
    gain=np.divide((s@Sel)**2,info,out=np.zeros_like(info),where=ok)
    i=np.searchsorted(cut[1:],20.);k=gain.argmax()
    b=s@Sel[:,i]/info[i];sb=1/np.sqrt(info[i])
    for j in [i,k]:
        beta,V1,ch1=solve(np.column_stack([X,Z@Sel[:,j]]),y)
        assert np.isclose(ch-ch1,gain[j]) and np.isclose(beta[-1],s@Sel[:,j]/info[j])
    result=dict(b20=b,se20=sb,g20=gain[i],peak=gain[k],lo=cut[k],hi=cut[k+1],chi0=ch,dof=len(y)-len(c),n=n)
    if n==0:return result
    # Simulate the full independent whitened coordinates projected jointly onto profile
    # scores and stellar order. QR avoids specifying a square root of a singular covariance.
    M=np.vstack([z.T,J]);U=la.qr(M.T,mode='economic')[1]
    assert np.allclose(U.T@U,M@M.T,atol=1.e-9)
    rng=np.random.default_rng(seed)
    hit=hit20=0
    for a in range(0,n,512):
        nn=min(512,n-a);draw=rng.standard_normal((nn,len(U)))@U
        obs=10**((eps+draw[:,len(s):]-25.)/5)
        assert obs.max()<210
        # For each batch include only flow distances that can precede a host.
        g=fg[fg<=obs.max()]
        ds=np.column_stack([obs,np.broadcast_to(g,(nn,len(g)))])
        order=np.argsort(ds,axis=1);sd=np.take_along_axis(ds,order,axis=1)
        valid=(sd[:,1:]>7.4)&(sd[:,:-1]>=obs.min(1)[:,None])&(sd[:,1:]<=obs.max(1)[:,None])
        scores=np.take_along_axis(draw[:,:len(s)],order,axis=1).cumsum(1)[:,:-1]
        gs=G[order[:,:,None],order[:,None,:]]
        den=(2*np.tril(gs,-1).sum(2)+np.diagonal(gs,axis1=1,axis2=2)).cumsum(1)[:,:-1]
        val=np.divide(scores*scores,den,out=np.zeros_like(den),where=valid&(den>1.e-7))
        fixed=val[np.arange(nn),(ds<20.).sum(1)-1]
        if a==0:
            for j in range(4):
                sel=(ds[j,:,None]<sd[j,1:]).astype(float)
                assert np.allclose(den[j],(sel*(G[:len(sel),:len(sel)]@sel)).sum(0),atol=1.e-7)
                assert np.allclose(scores[j],draw[j,:len(sel)]@sel)
        hit+=np.sum(val.max(1)>=gain[k]);hit20+=np.sum(fixed>=gain[i])
    prob=(hit+1)/(n+1)
    result.update(seed=seed,hits=hit,p=prob,mcse=np.sqrt(prob*(1-prob)/n),p20=(hit20+1)/(n+1))
    return result
def run():
    rows=[];cross=[]
    for im,m in enumerate(['Pantheon+','SALT3','CSP','BayeSN']):
        r,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        b=Z@(np.r_[d,fg]<20.)
        # Baseline, calibration bias, and a common-distance two-amplitude fit.
        for key,T0 in [('one',[]),('step',[b]),('bias',[E@H@(d>=20.)]),('both',[b,w])]:
            mat=np.column_stack([X,*T0])
            eq,V,ch=solve(mat,y)
            cross.append(dict(method=m,model=key,H0=10**eq[r.ihub],se_H=10**eq[r.ihub]*np.expm1(np.log(10)*np.sqrt(V[r.ihub,r.ihub])),chi2=ch,b=eq[X.shape[1]] if T0 else np.nan,w=eq[-1] if key=='both' else np.nan))
        idx=np.flatnonzero(~(C|T));ix=np.r_[idx,len(d)+np.arange(len(fg))]
        S=E@H
        specs=[('reference',X,Z,d,J),('coverage',np.column_stack([X,S@C,S@T]),Z,d,J),
               ('dual_hosts',np.column_stack([X,E[:,(H@(C|T))>0]]),Z[:,ix],d[idx],J[idx])]
        for j,(tag,D,U,dd,JJ) in enumerate(specs):
            o=scan(D,y,U,dd,JJ,fg,100000,61076+10*im+j)
            print(m,tag,*(round(o[k],5) for k in ['b20','se20','g20','peak','lo','hi']),o.get('p'),flush=True)
            rows.append(dict(method=m,test=tag,**o))
    a=pd.DataFrame(rows);t=pd.read_csv('revision/one.csv').query("case=='V00'")
    for col,dcol in zip(['b','se','peak','lo','hi'],['b20','se20','peak','lo','hi']):assert np.allclose(a.query("test=='reference'")[dcol],t[col],atol=1.e-7)
    a.to_csv(out/'scan_checks.csv',index=False)
    pd.DataFrame(cross).to_csv(out/'direct_fits.csv',index=False)
if __name__=='__main__':run()
