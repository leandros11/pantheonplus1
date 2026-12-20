"""Referee checks for the 22-page manuscript. Run from the expanded archive.
Only the Pantheon+ calibrator comparison is needed to reproduce the report.
In both SALT reductions every flow SN is farther than any allowed cut.
Flow rows are expanded in the simulations when the distance ordering is redrawn.
"""
from pathlib import Path
import numpy as np,pandas as pd,sys,argparse
from scipy import linalg as la
from scipy.special import expit
from scipy.optimize import minimize_scalar
from scipy.stats import norm
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE/'null20'))
import test20 as sim
from fit import update,source,orders,off,dist
check=np.testing.assert_allclose

def orth(C):
    val,E=np.linalg.eigh(C)
    assert min(val)>-1.e-10
    ix=val>1.e-10
    return (E[:,ix]/np.sqrt(val[ix])).T

def config(code,m,custom):
    r,h,t,hf,R,f=source(code,m)
    X,Y,C=[R[k].copy() for k in ('A','y','C')]
    h=h.copy()
    if custom:
        assert code in ['V99','V99a']
        jdata=sim.jagb.query("kind=='JAGB2'").set_index("host")
        old=h.index[(h.method=='jagb_jwst')&(h.source=='SH0ES')]
        i=h.index[(h.host=='N5584')&(h.method=='jagb_jwst')].item()
        C[i,i]=.032**2+jdata.loc['N5584','sigma']**2
        for ngc in ['N5468','N2525']:
            i=h.index[(h.host==ngc)&(h.method=='ceph_hst')&(h.anchor=='N4258')].item()
            v=np.zeros(len(Y))
            v[h.index[h.anchor.eq('N4258')]]=.032**2
            v[old]+=.05**2
            v[len(X)-1:]+= (.032**2+.05**2) if ngc=='N2525' else 0
            C=np.block([[C,v[:,None]],[v[None,:],np.array([[.032**2+jdata.loc[ngc,'sigma']**2]])]])
            X=np.vstack([X,X[i]])
            Y=np.r_[Y,jdata.loc[ngc,'mu']]
        if code=='V99':
            aa=update(m,'li_all')
            for i,z in enumerate([X,Y,C]):check(z,aa[4+i],atol=1.e-9)
    if r.ncoma>0:
        u=np.zeros(len(Y))
        u[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
        Y+=off.loc[m,'paired_offset']*u
        C+=off.loc[m,'offset_se']**2*np.outer(u,u)
    assert not (hf.in_cal|hf.in_coma).any()
    assert f['U'].min()/74>81
    return r,h,t,X,Y,C,R

def order_matrix(h,hosts,R,X):
    K=np.zeros((len(hosts),len(X)))
    for mask in [h.method.str.startswith('ceph').to_numpy(),np.ones(len(h),bool)]:
        ii=np.flatnonzero(mask)
        u=np.unique(h.host.iloc[ii])
        E=(h.host.to_numpy()[ii,None]==u).astype(float)
        W=orth(R['C'][np.ix_(ii,ii)])
        L=np.linalg.lstsq(W@E,W,rcond=1.e-10)[0]
        for j,k in enumerate(hosts):
            if k in u and not K[j].any():K[j,ii]=L[list(u).index(k)]
    check((K@X).sum(1),np.ones(len(hosts)),atol=1.e-8)
    return K

def network(code,m,custom,omit=(),keep_maser=False):
    r,h,t,X,Y,C,R=config(code,m,custom)
    keep=np.ones(len(Y),bool)
    ids=r.ieq_sn1a_start+np.arange(len(t))
    keep[ids[t.host.isin(omit)]]=False
    if keep_maser:keep[h.index[h.method.eq("ceph_hst")&~h.anchor.eq("N4258")]]=False
    hosts=np.unique(t.host[keep[ids]])
    Z=np.zeros((len(Y),len(hosts)))
    Z[ids]=-(t.host.to_numpy()[:,None]==hosts).astype(float)
    K=order_matrix(h,hosts,R,X)
    r0,h0,t0,hf,raw,flow=source(code,m)
    keep[r.ieq_h0_m1a]=False
    W=orth(C[np.ix_(keep,keep)])
    A=W@X[keep];y=W@Y[keep];B=W@Z[keep]
    fd=flow['U']/74.
    L=la.cholesky(flow['C'],lower=True)
    F=np.zeros((len(fd),X.shape[1])); F[:,r.ihub]=1.; F[:,r.iabs]=-.2
    A=np.vstack([A,la.solve_triangular(L,F,lower=True)])
    y=np.r_[y,la.solve_triangular(L,flow['alpha']+5.,lower=True)]
    Q,sv,Vh=la.svd(A,full_matrices=False)
    assert sv.min()>1.e-9
    q=Vh.T@((Q.T@y)/sv)
    ceiling=max(np.max(dist(K@Y)),np.max(dist(K@X@q+9*np.sqrt((K@C@K.T).diagonal()))))
    g=np.unique(fd[fd<=ceiling])
    BF=la.solve_triangular(L,.2*(fd[:,None]==g),lower=True)
    B=la.block_diag(B,BF)
    res=y-A@q; P=B-Q@(Q.T@B)
    G=P.T@P;score=P.T@res
    d=dist(K@Y)
    check(d,orders(code)['cut'].loc[hosts].values,atol=1.e-7)
    cvd=K@C@K.T
    exp=sim.Experiment(m,code,d,g,score,G,K@X@q,P[:len(W)].T@W@C[keep]@K.T,cvd,res@res,len(y)-len(q),int(keep[ids].sum()),int(((t.host.map(orders(code)['cut'])<20)&keep[ids]).sum()))
    # Check relative host memberships and simple closed forms by direct GLS.
    n=np.r_[d,g]<20.
    z=np.r_[np.linalg.lstsq(np.c_[A,B@n],y,rcond=None)[0]]
    check(z[-1],n@score/(n@G@n),atol=1.e-9)
    return exp,hosts

def evaluate(exp,tag,N=0,seed=510):
    nh=len(exp.d)
    d,S,G=exp.d,exp.s[:nh],exp.G[:nh,:nh]
    def fit(b):
        info=b@G@b
        return float(b@S/info),float(info**-.5),float((b@S)**2/info)
    e=sim.inside_edges(d)
    m=np.array([fit(d<hi) for hi in e[1:]])
    j=m[:,2].argmax()
    b,se,g=fit(d<20.)
    z=dict(method=exp.m,sample=tag,N=exp.n,near=exp.nne,b20=b,s20=se,gain20=g,peak=m[j,2],lo=e[j],hi=e[j+1],b_peak=m[j,0],se_peak=m[j,1])
    if N:
        # Draw joint score and sorting noise and repeat all splits.
        stat=sim.remeasure(exp,None,None,np.random.default_rng(seed),N)
        count=np.sum(stat[1]>=z['peak'])
        z.update(trials=N,exceed=count,p=(count+1.)/(N+1.),seed=seed)
    return z

def trends(exp,tag,hosts):
    # For SN-only magnitude changes, the design is -1 on the near plateau
    # to 0 on the far plateau. Smoothstep is exactly saturated at both ends.
    nh=len(exp.d)
    d,S,G=exp.d,exp.s[:nh],exp.G[:nh,:nh]
    assert 79.<np.max(d)<81.
    def score(p):return (p@S)**2/(p@G@p)
    def p(c,width):
        x=np.clip(.5+(c-d)/width,0.,1.)
        return x*x*(3-2*x)
    rows=[]
    for width in [1.,2.,4.,5.,8.,10.,15.,20.,30.]:
        # Require the smooth change to finish before Coma and both flow samples.
        grid=np.linspace(7.401,max(d)-width/2.,2501)
        vals=np.array([score(p(c,width)) for c in grid]);j=vals.argmax()
        lo=grid[max(0,j-1)];hi=grid[min(j+1,len(grid)-1)]
        opt=minimize_scalar(lambda c:-score(p(c,width)),bounds=(lo,hi),method="bounded")
        c=opt.x;v=p(c,width);b=v@S/(v@G@v)
        rows.append(dict(method=exp.m,sample=tag,width_Mpc=width,midpoint=c,b=b,SE=(v@G@v)**-.5,gain=score(v),gain_center20=score(p(20.,width))))
    return rows

def main(N):
    scans=[];profiles=[];edges=[]
    for m in ['Pantheon+','SALT3']:
        for code,upd in [('V00',False),('V99a',False),('V99',False),('V99a',True),('V99',True)]:
            exp,hosts=network(code,m,upd)
            tag=code+('_update' if upd else '_released')
            row=evaluate(exp,tag,N,52001+len(scans))
            print(tag,m,round(row['b20'],4),round(row['peak'],4),row.get('p'),flush=True)
            scans.append(row)
            if code=='V99' and upd:
                ref=sim.generate(m,'V99')
                for attr in ['s','G','mu0','Csd','Cdd']:check(getattr(ref,attr),getattr(exp,attr),atol=2.e-8,rtol=0.)
                for h,D,smu in zip(hosts,exp.d,np.sqrt(exp.Cdd.diagonal())):
                    edges.append(dict(host=h,method=m,D=D,sigma_mu=smu,sigma_D=D*smu*np.log(10)/5))
            if upd or code=='V00':profiles.extend(trends(exp,tag,hosts))
        for omit,name,maser in [
                (['N1316','N1365','N1404'],'three_near',False),
                (['N1316','N1365','N1404','N1380'],'four_near',False),
                (['N5468','N5584','N2525'],'three_far',False),
                (['N1316','N1365','N1404','N5468','N5584','N2525'],'six',False),
                (['N1316','N1365','N1404','N1380','N5468','N5584','N2525'],'seven',False),
                ([], 'maser_HST_Cepheids_only',True)]:
            q,hosts=network('V99',m,True,omit,maser)
            scans.append(evaluate(q,name))
        exp=sim.generate(m,'NGC4258')
        profiles.extend(trends(exp,'stellar',hosts))
    for label,seq in [('contrasts',scans),('trends',profiles),('ordering',edges)]:
        pd.DataFrame(seq).to_csv(OUT/(label+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=100000)
    main(p.parse_args().trials)
