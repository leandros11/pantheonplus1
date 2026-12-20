"""V99 event influence and counterfactuals, with all original nuisance parameters profiled."""
from network_fit import *
from dataclasses import dataclass
from scipy import stats
O=ROOT/'sn23'
I=O/'inputs'
O.mkdir(exist_ok=True)
DC=23.2
def savecsv(frame,name):
    pd.DataFrame(frame).to_csv(O/(name+'.csv'),index=False,float_format='%.13g')
def events(method):
    a=source('V99',method)[2].copy().set_index('id')
    a['D']=a.host.map(orders('V99')['cut'])
    a['mag']=a.m0_Bi-off.loc[method,'paired_offset']
    a['far']=(a.D>=DC)
    return a
PP=events('Pantheon+').sort_values('D')
METH=list(METHODS)
ALL=list(PP.index)
B50=[s for s in ALL if s in events('BayeSN').index]
S42=list(PP[PP.original].index)
assert len(B50)==50 and len(S42)==42 and set(S42)<=set(B50)
def project(M,Z):
    Q,rr=la.qr(M,mode='economic')
    if min(abs(rr.diagonal()))<1e-8:Q=la.orth(M,rcond=1e-10)
    return Z-Q@(Q.T@Z)
def partial(A,controls):
    if controls is None or controls.size==0:return A
    U=la.orth(controls,rcond=1.e-10)
    return A-U@(U.T@A)
@lru_cache(maxsize=24)
def base(method='Pantheon+',idl=False,mode='native'):
    r,h,s,hf,R,f=source('V99',method)
    X,Y,C=R['A'],R['y'],R['C']
    t=events(method)
    sn=np.arange(len(t))+r.ieq_sn1a_start
    assert (C[sn,sn]==s.sigma**2).all() and np.count_nonzero(C[sn])==len(s)
    keep=np.ones(len(Y),bool);keep[sn]=False;keep[r.ieq_h0_m1a]=False
    tr=np.zeros(len(Y));tr[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
    kw=np.zeros(len(Y));kw[:len(h)]=h.ceph&(h.host.map(orders('V99')['cut'])>=50.)
    a=X[keep];y=Y[keep];c=C[np.ix_(keep,keep)];tr=tr[keep];kw=kw[keep]
    if idl:
        z=np.zeros(X.shape[1]);z[r.iabs]=1
        a=np.vstack([a,z]);y=np.r_[y,-19.401]
        c=la.block_diag(c,np.array([[.027**2]]));tr=np.r_[tr,1.];kw=np.r_[kw,0.]
    offset,se=off.loc[method,['paired_offset','offset_se']].astype(float)
    y+=tr*offset
    c+=se**2*np.outer(tr,tr)
    W=whiten(c)
    af=maskflow(hf,mode,74.)
    L=la.cholesky(f['C'][np.ix_(af,af)],lower=True)
    F=np.zeros((sum(af),X.shape[1]));F[:,r.ihub]=1;F[:,r.iabs]=-.2
    fd=f['U'][af]/74.
    ef=inside_edges(np.r_[t.D,fd[fd<=max(t.D)]])
    FB=.2*(fd[:,None]<ef[None,1:])
    M=la.solve_triangular(L,np.column_stack([F,f['alpha'][af]+5.,FB]),lower=True)
    p=X.shape[1]
    aa=np.vstack([W@a,M[:,:p]])
    yy=np.r_[W@y,M[:,p]]
    kb=np.vstack([np.zeros((len(W),len(ef)-1)),M[:,p+1:]])
    gw=np.r_[W@kw,np.zeros(sum(af))]
    return aa,yy,kb,gw,X[sn],ef,offset
@dataclass
class Fit:
    method:str
    ids:list
    e:np.ndarray
    P:np.ndarray
    F:np.ndarray
    W:np.ndarray
    E:np.ndarray
    A:np.ndarray
    y:np.ndarray
    K:np.ndarray
    D:np.ndarray
    t:pd.DataFrame
    def cell(self,d=DC):
        return idx(self.e,d)
    def sample(self,ids=None,X=None,free=False,joint=False,dy=None):
        keep=np.ones(len(self.ids),bool) if ids is None else np.isin(self.ids,ids)
        y=self.P.copy() if dy is None else self.P+self.E@np.asarray(dy)
        ext=[self.E[:,~keep]]
        if free:ext.append(self.E[:,keep].sum(axis=1,keepdims=True))
        if joint:ext.append(self.W[:,None])
        if X is not None:
            xx=np.asarray(X,dtype=float).reshape((len(self.ids),-1))[keep]
            assert np.isfinite(xx).all()
            ext.append(self.E[:,keep]@(xx-xx.mean(axis=0)))
        B=partial(np.column_stack([y,self.F]),np.column_stack(ext))
        return B[:,0],B[:,1:]
    def refit(self,ids=None,X=None,free=False,joint=False,dy=None,d=DC):
        u,v=self.sample(ids,X,free,joint,dy)
        a=v[:,self.cell(d)]
        n=a@a
        b=(a@u)/n
        return dict(b=b,se=1/np.sqrt(n),gain=b*b*n)
    def drop(self,rm,d=DC,controls=False):
        rm=np.asarray(rm,bool)
        u,v=self.sample(np.array(self.ids)[~rm],joint=controls)
        score=u@v;inf=(v*v).sum(axis=0)
        # Exclude splits with empty calibration bins, combine equivalent cells.
        dd=self.D[~rm]
        valid=(self.e[1:]>min(dd))&(self.e[:-1]<max(dd))&(inf>1.e-8)
        gain=score**2/np.maximum(inf,1.e-12)
        i=self.cell(d);k=np.argmax(np.where(valid,gain,-np.inf))
        sel=(np.abs(gain-gain[k])<1e-8)&valid
        return dict(b=score[i]/inf[i],se=1./np.sqrt(inf[i]),gain=gain[i],best_gain=gain[k],
            best_lo=self.e[:-1][sel].min(),best_hi=self.e[1:][sel].max(),best_b=score[k]/inf[k])
    def direct(self,rm,d=DC):
        mask=np.ones(len(self.y),bool);mask[-len(self.ids):]=~rm
        a=self.A[mask];y=self.y[mask];z=self.K[mask,self.cell(d)]
        rr=la.lstsq(a,y,cond=1.e-11)[0]
        r=la.lstsq(np.column_stack([a,z]),y,cond=1.e-11)[0]
        return r[-1],np.linalg.norm(y-a@rr)**2-np.linalg.norm(y-a@r[:-1]-z*r[-1])**2
@lru_cache(maxsize=32)
def model(method="Pantheon+",idl=False,mode='native',sigmas=None):
    aa,yy,kb,gw,sn,e,offset=base(method,idl,mode)
    t=events(method)
    sigma=t.sigma.to_numpy() if sigmas is None else np.asarray(sigmas)
    A=np.vstack([aa,sn/sigma[:,None]])
    y=np.r_[yy,t.m0_Bi/sigma]
    K=np.vstack([kb,-(t.D.to_numpy()[:,None]<e[None,1:]).astype(float)/sigma[:,None]])
    g=np.r_[gw,np.zeros(len(t))]
    U=np.zeros((len(y),len(t)));U[-len(t):]=np.diag(1./sigma)
    z=project(A,np.column_stack([y,K,g,U]))
    return Fit(method,list(t.index),e,z[:,0],z[:,1:len(e)],z[:,len(e)],z[:,len(e)+1:],A,y,K,t.D.to_numpy(),t)
def influence():
    verify()
    rows=[];infs=[];checks=[];summary=[];special=[]
    for m in METH:
        for idl in (False,True):
            f=model(m,idl)
            z=prepare('V99',m,idl);ref=fit(z)
            keep0=np.zeros(len(f.ids),bool)
            assert np.allclose(f.e,ref['eb'])
            gain=(f.P@f.F)**2/np.sum(f.F*f.F,axis=0)
            assert abs(f.P@f.P-ref['chi0'])<1e-7
            assert np.max(abs(gain-ref['no_W']))<1e-7
            key=f.cell();basefit=f.drop(keep0)
            j=f.refit(joint=True)
            assert abs(j['b']-ref['b'][key,idx(ref['ew'],50.)])<1e-9
            prefix=dict(method=m,IDL=idl)
            for s,sel in [('native',f.ids),('common50',B50),('original42',S42),('omit2021hpr',[i for i in f.ids if i!='2021HPR'])]:
                for d in [DC,23.]:
                    res=f.drop(~np.isin(f.ids,sel),d)
                    summary.append(dict(**prefix,sample=s,cut=d,n=len(sel),nnear=sum(f.t.loc[sel].D<d),**res))
            err=[]
            for unit in ('event','host'):
                labels=np.asarray(f.ids) if unit=='event' else f.t.host.to_numpy()
                for val in pd.unique(labels):
                    rm=labels==val
                    omitted=f.t[rm]
                    rec=f.drop(rm)
                    rec23=f.refit(list(f.t[~rm].index),d=23.)
                    rec2=f.refit(list(f.t[~rm].index),joint=True)
                    r=dict(**prefix,unit=unit,id=val,host=omitted.iloc[0].host,
                          SN=' / '.join(PP.loc[omitted.index,'SN']),D=omitted.iloc[0].D,n_omit=sum(rm),
                          b_full=basefit['b'],gain_full=basefit['gain'],**rec,
                          impact=basefit['b']-rec['b'],loss=basefit['gain']-rec['gain'],
                          loss_after_scan=basefit['best_gain']-rec['best_gain'],joint_impact=j['b']-rec2['b'],
                          impact_at23=f.refit(d=23.)['b']-rec23['b'])
                    if unit=='event':
                        i=np.flatnonzero(rm)[0]
                        a=f.F[:,key];e=f.E[:,i];w=e@a/(a@a)
                        r.update(weight=w,residual0=e@f.P/(e@e),residual_Z=e@f.P/np.sqrt(e@e),
                                 sigma=omitted.iloc[0].sigma)
                    if m=='Pantheon+' and not idl or val in ('2007AF','2012FR','2021PIT','2021HPR','N1316','N3147','N1448'):
                        b,g=f.direct(rm)
                        err.append(max(abs(b-rec['b']),abs(g-rec['gain'])))
                    infs.append(r)
            checks.append(dict(**prefix,n_checks=len(err),max_error=max(err),profile_error=np.max(abs(gain-ref['no_W']))))
            assert max(err)<1.e-7
            print(m,idl,'base',np.round(list(basefit.values()),5),flush=True)
    savecsv(summary,'summary');savecsv(infs,'influence');savecsv(checks,'validation')
    x=pd.DataFrame(infs).query("method=='Pantheon+' and not IDL")
    for unit in ('event','host'):
        print(x[x.unit==unit].sort_values('loss',ascending=False)[['SN','host','D','b','loss','impact','best_lo','best_hi','joint_impact','residual0']].round(4).head(11).to_string(index=False))
if __name__=='__main__':influence()
