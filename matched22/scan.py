"""Matched 22 SN Ia scan. Uses only stellar and SN calibrator rows.
Run python scan.py in this folder. See README.md for assumptions and tests.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import json, hashlib, math

ROOT = Path(__file__).resolve().parent
IN = ROOT/'inputs' if (ROOT/'inputs').exists() else ROOT.parent/'full_H0DN'/'inputs'
N_SIM, SEED = 200000, 213522
IND = ('Cepheid', 'TRGB')
METHOD = {'Pantheon+':'V00', 'SALT3':'V24', 'CSP':'V22', 'BayeSN':'V23'}
def save(df,name):
    pd.DataFrame(df).to_csv(ROOT/(name+'.csv'),index=False,float_format='%.14g')
def ident(sn):
    s = str(sn).upper().removeprefix('SN').replace('ASASSN-','ASAS').replace('ASASSN','ASAS')
    return '2015SO' if s=='ASAS15SO' else s
def dist(mu):
    return 10**((mu-25.)/5.)
def load():
    hashes=json.loads((IN/'manifest.json').read_text())
    def file(f):
        p=IN/f
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[f],f
        return p
    def read(f):
        return pd.read_csv(file(f),float_precision='round_trip')
    release=read('released.csv')
    assert json.loads(file('sources.json').read_text())['H0DN_commit']=='cc0a4b9f36e65470d514f254a3c5cffa463fbd94'
    ss={}; blocks={}
    for m,tag in METHOD.items():
        key='V99_'+tag
        row=release[(release.network=='V99')&(release.method==m)].iloc[0]
        h=read(key+'_host.csv')
        s=read(key+'_sn.csv')
        with np.load(file(key+'.npz')) as n:
            y,C=n['y'],n['C']
        assert len(h)==row.n_hostrows and len(s)==row.sn
        assert np.allclose(y[:len(h)],h.mu_host)
        ir=np.arange(len(s))+row.ieq_sn1a_start
        assert np.allclose(y[ir],s.m0_Bi)
        assert np.count_nonzero(C[ir])==len(s) and np.allclose(C[ir,ir],s.sigma**2)
        s['id']=s.SN.map(ident)
        assert s.id.is_unique
        ss[m]=s.set_index('id')
        blocks[m]=(h,C[:len(h),:len(h)])
    common=sorted(set.intersection(*(set(df.index) for df in ss.values())))
    events=ss['Pantheon+'].loc[common,['host','SN']].copy()
    assert len(events)==50 and events.host.nunique()==42
    for m in METHOD:
        t=ss[m].loc[events.index]
        assert t.host.equals(events.host)
        # Each method keeps its own native arbitrary magnitude zero point.
        # It is fitted out with one free constant per curve.
        events[m]=t.m0_Bi
        events['sigma_'+m]=t.sigma
        h0,c0=blocks[m]
        keep=h0.anchor.eq('N4258') & h0.host.isin(events.host) & h0.method.str.startswith(('ceph','trgb'))
        h1=h0[keep].reset_index(drop=True)
        c1=c0[np.ix_(keep.to_numpy(),keep.to_numpy())]
        if m=='Pantheon+':
            h,c=h1,c1
        else:
            assert h.equals(h1) and np.array_equal(c,c1)
    assert len(h)==81 and np.linalg.eigvalsh(c).min()>0
    both=sorted(set(h.host[h.method.str.startswith('ceph')]) & set(h.host[h.method.str.startswith('trgb')]))
    events=events[events.host.isin(both)].sort_values(['host','SN'])
    assert len(both)==20 and len(events)==22
    assert (events.host.value_counts().iloc[:2]==2).all()
    save(events.reset_index(),'events')
    return h,c,events,np.array(both)

def stellar(h,c,hosts,name,only20):
    mask=h.method.str.startswith({'Cepheid':'ceph','TRGB':'trgb'}[name])
    if only20:
        mask &= h.host.isin(hosts)
    ii=np.flatnonzero(mask.to_numpy())
    rows=h.iloc[ii]
    u=np.array(sorted(rows.host.unique()))
    X=(rows.host.to_numpy()[:,None]==u).astype(float)
    obs=rows.mu_host.to_numpy()
    C=c[np.ix_(ii,ii)]
    Z=np.linalg.solve(C,X)
    W=np.linalg.solve(X.T@Z,Z.T)
    idx=np.searchsorted(u,hosts)
    assert (u[idx]==hosts).all() and np.allclose(W@X,np.eye(len(u)))
    M=np.zeros((len(hosts),len(h)))
    M[:,ii]=W[idx]
    mu=M@h.mu_host.to_numpy()
    cov=M@c@M.T
    assert np.linalg.eigvalsh(cov).min()>0
    return dict(mu=mu,cov=cov,M=M,obs=obs,C=C,X=X,idx=idx)

def prep(st,H,evt,m):
    r=evt[m].to_numpy()-H@st['mu']
    S=np.diag(evt['sigma_'+m].to_numpy()**2)
    V=S+H@st['cov']@H.T
    B=np.linalg.inv(V)
    w=B.sum(axis=1)
    P=B-np.outer(w,w)/w.sum()
    P=(P+P.T)/2
    assert np.max(abs(P@np.ones(len(r))))<1.e-10
    score=H.T@P@r
    G=H.T@P@H
    assert np.allclose(P@V@P,P)
    return dict(r=r,S=S,V=V,P=P,score=score,G=G,chi0=r@P@r)

def design(D):
    ix=np.argsort(D)
    edge=D[ix]
    assert (np.diff(edge)>0).all()
    near=(D[:,None]<edge[1:]).astype(float)
    return ix,edge,near
def profile(F,H,hosts,D):
    ix,edge,U=design(D)
    info=(U*(F['G']@U)).sum(axis=0)
    # Far-minus-near step. The free intercept removes a common magnitude.
    b=-F['score']@U/info
    se=1/np.sqrt(info)
    gain=(b/se)**2
    n=(H@U).sum(axis=0).astype(int)
    return pd.DataFrame(dict(lo=edge[:-1],hi=edge[1:],last_near=hosts[ix[:-1]],first_far=hosts[ix[1:]],
        near_hosts=np.arange(1,len(D)),far_hosts=np.arange(len(D)-1,0,-1),
        near_sn=n,far_sn=H.shape[0]-n,delta_M=b,se=se,chi2_constant=F['chi0'],
        chi2_step=F['chi0']-gain,gain=gain))
def raw_check(st,H,evt,m,D,p):
    # Independent least-squares check using the individual HST and JWST rows.
    # This retains nuisance moduli of single-indicator hosts in the parent calibration.
    n=len(st['obs']); k=len(st['idx'])
    Z=np.zeros((len(evt),st['X'].shape[1]))
    Z[:,st['idx']]=H
    A=np.vstack([st['X'],Z])
    A=np.column_stack([A,np.r_[np.zeros(n),np.ones(len(evt))]])
    y=np.r_[st['obs'],evt[m].to_numpy()]
    C=np.zeros((len(y),len(y)))
    C[:n,:n]=st['C']; C[n:,n:]=np.diag(evt['sigma_'+m].to_numpy()**2)
    L=np.linalg.cholesky(C)
    a=np.linalg.solve(L,A); v=np.linalg.solve(L,y)
    q=np.linalg.lstsq(a,v,rcond=None)[0]; chi0=np.sum((v-a@q)**2)
    F=prep(st,H,evt,m)
    joint=st['mu']+st['cov']@F['score']
    assert np.allclose(q[st['idx']],joint,rtol=0,atol=1.e-10)
    errors=[]
    for j,row in p.iterrows():
        far=D>=row.hi
        t=np.linalg.solve(L,np.r_[np.zeros(n),H@far])
        mat=np.column_stack((a,t))
        z=np.linalg.lstsq(mat,v,rcond=None)[0]
        se=np.sqrt(np.linalg.inv(mat.T@mat)[-1,-1])
        gain=chi0-np.sum((v-mat@z)**2)
        errors.append([abs(row.delta_M-z[-1]),abs(row.se-se),abs(row.gain-gain)])
    assert len(errors)==k-1 and np.max(errors)<1.e-8
    return np.max(errors,axis=0)

def info_lookup(G):
    # All 2^20 subset quadratic forms, using two 10-bit membership masks.
    assert G.shape==(20,20)
    bits=1<<np.arange(20)
    block=((np.arange(1024)[:,None]&bits[:10])!=0).astype(float)
    first=(block*(block@G[:10,:10])).sum(axis=1)
    last=(block*(block@G[10:,10:])).sum(axis=1)
    cross=2*(block@G[10:,:10]@block.T)
    table=(first[None,:]+last[:,None]+cross).ravel()
    assert table[1:-1].min()>0
    return bits,table

def null_scans(st,H,F,p,seed):
    # Conditional Gaussian test of constant luminosity with unknown host moduli.
    # The null GLS host solution and the projected score are independent.
    # Reconstruct the stellar estimate on each draw before sorting the hosts.
    rng=np.random.default_rng(seed)
    P,V,G=F['P'],F['V'],F['G']
    L=np.linalg.cholesky(V)
    A=H.T@P@L
    assert np.allclose(A@A.T,G)
    cov=st['cov']
    mu_fit=st['mu']+cov@F['score']
    assert np.max(abs(-cov@G+cov@(A@A.T)))<1.e-10
    bits,lookup=info_lookup(G)
    ix,edge,U=design(dist(st['mu']))
    fixed=U/np.sqrt((U*(G@U)).sum(axis=0))
    crit=p.gain.max()
    counts=np.zeros(2,dtype=int)
    maxes=[]
    for i in range(0,N_SIM,5000):
        s=rng.standard_normal((min(N_SIM-i,5000),len(V)))@A.T
        mu_sim=mu_fit[None,:]-s@cov
        order=np.argsort(mu_sim,axis=1)
        subset=bits[order[:,:-1]].cumsum(axis=1)
        num=np.take_along_axis(s,order[:,:-1],axis=1).cumsum(axis=1)
        gain=num**2/lookup[subset]
        if i==0:
            for j in range(8):
                uu=design(mu_sim[j])[2]
                slow=(s[j]@uu)**2/np.diag(uu.T@G@uu)
                assert np.allclose(gain[j],slow,rtol=1.e-9,atol=1.e-9)
        peak=gain.max(axis=1)
        maxes.append(peak)
        counts[0]+=(peak>=crit).sum()
        counts[1]+=(((s@fixed)**2).max(axis=1)>=crit).sum()
    pv=(counts+1)/(N_SIM+1)
    return dict(draws=N_SIM,seed=seed,exceed=int(counts[0]),p_scan=pv[0],
        mc_se=np.sqrt(pv[0]*(1-pv[0])/N_SIM),null95=np.quantile(np.concatenate(maxes),.95),
        p_if_order_fixed=pv[1])

def run():
    h,c,evt,hosts=load()
    H=(evt.host.to_numpy()[:,None]==hosts).astype(float)
    assert (H.sum(axis=1)==1).all()
    allp=[];controls=[];checks=[];summary=[];fixed=[];shared=[];omits=[]
    hosttab=pd.DataFrame(dict(host=hosts,SNe=evt.groupby('host').SN.agg(' / '.join).loc[hosts].values))
    star={k:stellar(h,c,hosts,k,False) for k in IND}
    both=np.vstack([star[k]['M'] for k in IND])
    names=[k+'_'+v for k in IND for v in hosts]
    joint=both@c@both.T
    assert np.linalg.eigvalsh(joint).min()>0
    save(pd.DataFrame(joint,index=names,columns=names).rename_axis('entry').reset_index(),'modulus_cov')
    for k in IND:
        st=star[k]
        D=dist(st['mu'])
        short=stellar(h,c,hosts,k,True)
        D2=dist(short['mu'])
        hosttab['mu_'+k]=st['mu']
        hosttab['err_'+k]=np.sqrt(st['cov'].diagonal())
        hosttab['D_'+k]=D
        hosttab['D_20only_'+k]=D2
        for m in METHOD:
            idx=len(summary)
            tag=dict(indicator=k,method=m)
            F=prep(st,H,evt,m)
            p=profile(F,H,hosts,D)
            raw=raw_check(st,H,evt,m,D,p)
            checks.append(dict(**tag,max_b_difference=raw[0],max_se_difference=raw[1],max_gain_difference=raw[2]))
            allp.append(p.assign(**tag))
            alt=profile(prep(short,H,evt,m),H,hosts,D2)
            raw_check(short,H,evt,m,D2,alt)
            controls.append(alt.assign(**tag))
            best=p.loc[p.gain.idxmax()]
            area=p[(p.lo<25)&(p.hi>=20)]
            peak=area.loc[area.gain.idxmax()]
            rec=dict(**tag,lo=best.lo,hi=best.hi,gain=best.gain,delta_M=best.delta_M,se=best.se,
                    near_hosts=best.near_hosts,far_hosts=best.far_hosts,near_sn=best.near_sn,far_sn=best.far_sn,
                    local_p_fixed_split=math.erfc(math.sqrt(best.gain/2)),gain_in_20_25=peak.gain,
                    lo_in_20_25=max(20,peak.lo),hi_in_20_25=min(25,peak.hi),
                    gain_20only_refit=alt.gain.max())
            rec.update(null_scans(st,H,F,p,SEED+idx))
            summary.append(rec)
            print(k,m,round(best.gain,4),'p',round(rec['p_scan'],5),flush=True)
            for x in [20.,21.5,22.,22.4,23.,23.2,25.]:
                t=p[(p.lo<x)&(p.hi>=x)].iloc[0]
                fixed.append(dict(**tag,cut=x,**t.to_dict()))
            for j,obj in enumerate(hosts):
                inc=np.arange(len(hosts))!=j
                keep=evt.host.ne(obj).to_numpy()
                sub=dict(mu=st['mu'][inc],cov=st['cov'][np.ix_(inc,inc)])
                Hr=H[keep][:,inc]
                o=profile(prep(sub,Hr,evt[keep],m),Hr,hosts[inc],D[inc])
                b=o.loc[o.gain.idxmax()]
                omits.append(dict(**tag,omit=obj,lo=b.lo,hi=b.hi,gain=b.gain,delta_M=b.delta_M,se=b.se,
                    gain_in_20_25=o.loc[(o.lo<25)&(o.hi>=20),'gain'].max()))
    save(hosttab.sort_values('D_Cepheid'),'hosts')
    save(pd.concat(allp),'profiles')
    save(pd.concat(controls),'profiles_20only')
    save(checks,'raw_gls_checks')
    save(summary,'summary')
    save(fixed,'fixed_distances')
    save(omits,'omissions')
    # Match the same near/far membership regardless of the exact threshold label.
    dc,dt=[dist(star[k]['mu']) for k in IND]
    ic,ec,Uc=design(dc);it,et,Ut=design(dt)
    maps=pd.concat(allp)
    for j in np.flatnonzero((Uc==Ut).all(axis=0)):
        for m in METHOD:
            pc,pt=[maps[(maps.indicator==k)&(maps.method==m)].iloc[j] for k in IND]
            weights=[]
            for k in IND:
                f=prep(star[k],H,evt,m)
                w=f['P']@(-H@Uc[:,j])*maps[(maps.indicator==k)&(maps.method==m)].iloc[j].se**2
                weights.append(w)
                assert abs(w@f['r']-maps[(maps.indicator==k)&(maps.method==m)].iloc[j].delta_M)<1.e-10
            wc,wt=weights
            # Within a method the *same* SN magnitude appears in both reductions.
            q=np.r_[H.T@wc,-H.T@wt]
            var=q@joint@q+(wt-wc)@f['S']@(wt-wc)
            shared.append(dict(method=m,near_hosts=j+1,far_hosts=len(hosts)-j-1,
                near_sn=pc.near_sn,far_sn=pc.far_sn,
                C_lo=pc.lo,C_hi=pc.hi,C_gain=pc.gain,C_b=pc.delta_M,C_se=pc.se,
                T_lo=pt.lo,T_hi=pt.hi,T_gain=pt.gain,T_b=pt.delta_M,T_se=pt.se,
                T_minus_C=pt.delta_M-pc.delta_M,err_diff=np.sqrt(var),
                near=' '.join(hosts[Uc[:,j]>0]),far=' '.join(hosts[Uc[:,j]==0])))
    save(shared,'identical_splits')
    print('Common partitions:',sorted(set(r['near_hosts'] for r in shared)))
if __name__=='__main__':
    run()
