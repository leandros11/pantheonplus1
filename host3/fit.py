"""Independent check of three far-side calibrator hosts in the H0DN network."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from sn23_fit import *
verify()
host3=['N5468','N5584','N2525']
jagb=pd.read_csv(P/'published.csv')
def dist(mu):return 10**((mu-25.)/5.)
def save(z,n):pd.DataFrame(z).to_csv(P/(n+'.csv'),index=False,float_format='%.13g')
def err(V):return np.sqrt(np.diag(V))
def gls(y,X,C):
    Z=la.solve(C,X,assume_a='pos');V=la.inv(Z.T@X);T=V@Z.T
    return T@y,V,T
def update(m,case):
    r,h,s,hf,R,f=source('V99',m)
    X,Y,C=R['A'].copy(),R['y'].copy(),R['C'].copy()
    h=h.copy()
    # Append only the two missing Li et al. rows. N5584 is already present.
    if case!='original':
        for name in (['N5468','N2525','N3370','N5861'] if case=='four_new' else ['N5468','N2525']):
            item=jagb[(jagb.host==name)&(jagb.kind=='JAGB2')].iloc[0]
            idx=h.index[(h.host==name)&(h.method=='ceph_hst')&(h.anchor=='N4258')][0]
            old=h.index[(h.source=='SH0ES')&(h.method=='jagb_jwst')]
            assert not (h.loc[old,'host']==name).any()
            # Same maser covariance as in V99. For the main case the 0.05 common
            # JAGB mode is included within the published non-maser variances.
            v=np.zeros(len(Y))
            v[h.index[h.anchor.eq('N4258')]]=.032**2
            if case!='maser_only':v[old]+=.05**2
            d=.032**2+item.sigma**2+(.05**2 if case=='extra_sys' else 0)
            C=np.block([[C,v[:,None]],[v[None,:],np.array([[d]])]])
            h.loc[len(Y),['host','anchor','method','source','mu_host']]=[name,'N4258','jagb_jwst','SH0ES',item.mu]
            X=np.vstack([X,X[idx]]);Y=np.r_[Y,item.mu]
        if case in ['li_all','four_new','only_jagb']:
            i=h.index[(h.host=='N5584')&(h.method=='jagb_jwst')][0]
            C[i,i]=.07**2+.032**2
        if case=='TRGB_alt':
            for name,val,sig,spread in [('N2525',31.87,.06,.04),('N5584',31.95,.08,.07)]:
                idx=h.index[(h.host==name)&(h.method=='trgb_jwst')][0]
                h.loc[idx,'mu_host']=val;Y[idx]=val;C[idx,idx]=.032**2+sig**2+spread**2
        if case=='matched_HST':
            for name,val,sig in [('N5468',33.058,.052),('N5584',31.828,.037)]:
                idx=h.index[(h.host==name)&(h.method=='ceph_hst')&(h.anchor=='N4258')][0]
                Y[idx]=val;h.loc[idx,'mu_host']=val
                C[idx,idx]=.032**2+sig**2+.025**2
    take=np.ones(len(Y),bool)
    rule={'only_hst':h.method.eq('ceph_hst'),'only_jagb':h.method.eq('jagb_jwst'),
        'only_jwst':h.method.str.endswith('jwst'),'no_hst_trgb':h.method.ne('trgb_hst'),
        'longest':((h.host=='N5468')&h.method.eq('jagb_jwst'))|((h.host=='N5584')&h.method.eq('jagb_jwst'))|
                   ((h.host=='N2525')&h.method.eq('ceph_hst'))}
    if case in rule:
        take[h.index[h.host.isin(host3)&~rule[case]]]=False
    assert np.allclose(Y[h.index],h.mu_host.to_numpy(dtype=float))
    return r,h,hf,f,X,Y,C,take
def indicators(h):
    return (h.host.to_numpy()[:,None]==np.array(host3)).astype(float)
def direct_data(m,case):
    r,h,hf,f,X,Y,C,take=update(m,case)
    t=events(m);hosts=np.unique(t.host)
    ix=h.index[(h.anchor=='N4258')&h.host.isin(hosts)&take[h.index]].to_numpy()
    Z=(h.loc[ix].host.to_numpy()[:,None]==hosts).astype(float)
    Cin=C[np.ix_(ix,ix)]
    assert np.min(la.eigvalsh(Cin))>1.e-9
    mu,HC,T=gls(Y[ix],Z,Cin)
    H=(t.host.to_numpy()[:,None]==hosts).astype(float)
    y=t.m0_Bi.to_numpy()-H@mu;S=H@HC@H.T+np.diag(t.sigma.to_numpy()**2)
    af=maskflow(hf,'native',74.)
    B=la.solve(f['C'][np.ix_(af,af)],np.ones(af.sum()),assume_a='pos')
    alpha=B@f['alpha'][af]/B.sum();sa=B.sum()**(-.5)
    ii=np.array([list(hosts).index(k) for k in host3])
    return t,y,S,alpha,sa,mu[ii],HC[np.ix_(ii,ii)]
def direct(m,data):
    t,y,S,alpha,sa,mu,C=data
    d=t.D.to_numpy();Y=t.m0_Bi.to_numpy()
    W=la.inv(S);z=W.sum(1);w=z/z.sum()
    M=w@y;H=10**(5+alpha+.2*M)
    sh=H*(10**np.sqrt(sa**2+.04/z.sum())-1)
    A=np.column_stack([np.ones(len(t)),d>=20])
    coeff,V,T=gls(y,A,S)
    e=inside_edges(d);Q=W-np.outer(z,z)/z.sum()
    U=(d[:,None]>=e[1:]).astype(float);I=np.sum(U*(Q@U),axis=0);score=y@Q@U
    v=score**2/I;j=np.argmax(v)
    # A shift to the stellar distances changes m-mu, leaving the SN sample intact.
    K=np.column_stack([indicators(t),d>=20])
    geom=-T[1]@K;shift=-.2*w@K
    key=dict(H=H,sH=sh,M=M-off.loc[m,'paired_offset'],b=coeff[1],se=V[1,1]**.5,
        gain=coeff[1]**2/V[1,1],peak=v[j],lo=e[j],hi=e[j+1])
    # Compare stellar host moduli to those required by a mean calibrated only below 20 Mpc.
    Z=indicators(t);n=d<20
    Mnear,Vn,Tn=gls(y[n],np.ones((sum(n),1)),S[np.ix_(n,n)])
    L=(Z.T/t.sigma.to_numpy()**2)
    L/=L.sum(1,keepdims=True)
    req=L@Y-Mnear[0]
    D=L.copy();D[:,n]-=Tn[0]
    delta=D@y;cov=D@S@D.T
    assert np.allclose(delta,req-mu)
    reqerr=np.sqrt(np.diag((L*t.sigma.to_numpy()**2)@L.T)+Vn[0,0])
    result=[]
    for i,k in enumerate(host3):
        result.append(dict(host=k,mu=mu[i],sigma=C[i,i]**.5,D=dist(mu[i]),
                   Mnear=Mnear[0]-off.loc[m,'paired_offset'],mstar=(L@Y)[i]-off.loc[m,'paired_offset'],
                   mu_needed=req[i],s_needed=reqerr[i],D_needed=dist(req[i]),delta=delta[i],
                   delta_sigma=cov[i,i]**.5,fraction=dist(delta[i]+25)-1))
    return key,geom,shift,result,delta,C
def network(m,case):
    r,h,hf,f,X,Y,C,take=update(m,case);t=events(m);sn=r.ieq_sn1a_start+np.arange(len(t))
    take[r.ieq_h0_m1a]=False
    tr=np.zeros(len(Y));tr[r.ieq_coma_start:r.ieq_coma_start+r.ncoma]=1.
    Y+=off.loc[m,'paired_offset']*tr
    C+=off.loc[m,'offset_se']**2*np.outer(tr,tr)
    Z=np.zeros((len(Y),4));Z[h.index,:3]=indicators(h)
    Z[h.index,3]=h.host.map(orders('V99')['cut']).ge(20.).to_numpy()
    F=model(m)
    B=np.zeros((len(Y),len(F.e)-1));B[sn]=-(t.D.to_numpy()[:,None]<F.e[1:]).astype(float)
    W=whiten(C[np.ix_(take,take)])
    A=W@X[take];y=W@Y[take];B=W@B[take];Z=W@Z[take]
    af=maskflow(hf,'native',74.)
    nf=sum(af)
    flow=slice(-len(t)-nf,-len(t))
    A=np.vstack([A,F.A[flow]]);y=np.r_[y,F.y[flow]];B=np.vstack([B,F.K[flow]])
    Z=np.vstack([Z,np.zeros((nf,4))])
    c0,V0,chi,Q,T=qr(A,y)
    base=T@Q.T
    j=F.cell(20.)
    preds=np.column_stack([A,B[:,j]])
    c,V,chi1,U,R=qr(preds,y)
    alpha=R@U.T;geom=alpha[-1]@Z;shift=base[r.ihub]@Z
    H=10**c0[r.ihub];sH=H*(10**np.sqrt(V0[r.ihub,r.ihub])-1)
    BB=B-Q@(Q.T@B);score=y@BB;info=(BB**2).sum(axis=0)
    gains=score**2/info;i=np.argmax(gains)
    assert abs(gains[j]-(chi-chi1))<1e-8
    test=la.lstsq(A,y+Z[:,:3].sum(1)*.1,cond=1e-11)[0]
    test2=la.lstsq(preds,y+Z[:,:3].sum(1)*.1,cond=1e-11)[0]
    assert abs(test[r.ihub]-(c0[r.ihub]+.1*shift[:3].sum()))<1e-9
    assert abs(test2[-1]-(c[-1]+.1*geom[:3].sum()))<1e-9
    rec=dict(H=H,sH=sH,M=c0[r.iabs]-off.loc[m,'paired_offset'],
       b=c[-1],se=np.sqrt(V[-1,-1]),gain=chi-chi1,peak=gains[i],lo=F.e[i],hi=F.e[i+1],
       Hstep=10**c[r.ihub],sHstep=10**c[r.ihub]*(10**np.sqrt(V[r.ihub,r.ihub])-1))
    for k in host3:
        col=X[h[h.host==k].index[0]].argmax()
        rec['mu_'+k]=c0[col];rec['err_'+k]=np.sqrt(V0[col,col])
    return rec,geom,shift
def contrast_table():
    r,h,hf,f,X,Y,C,take=update('Pantheon+','li_all')
    h=h[(h.host.isin(host3))&(h.anchor=='N4258')].copy()
    h['total_error']=np.sqrt(C[h.index,h.index])
    h['error_without_maser']=np.sqrt(h.total_error**2-.032**2)
    h['Mpc']=dist(h.mu_host);h['eMpc']=h.Mpc*h.total_error*np.log(10)/5
    h['label']=h.host+'_'+h.method
    h['new']=h.index>=len(source('V99','Pantheon+')[4]['y'])
    B=C[np.ix_(h.index,h.index)]
    diffs=[];leaders=[];comparisons=[]
    for k in host3:
        a=h.index[(h.host==k)&(h.method=='ceph_hst')][0]
        for j in h.index[h.host==k]:
            b=Y[j]-Y[a];sb=np.sqrt(C[j,j]+C[a,a]-2*C[j,a])
            diffs.append(dict(host=k,indicator=h.loc[j,'method'],modulus=Y[j],distance=dist(Y[j]),
                e_mu=np.sqrt(C[j,j]),e_mu_nom0=np.sqrt(C[j,j]-.032**2),e_D=h.loc[j,'eMpc'],
                minus_HST=b,err_diff=sb,z=b/sb if sb>0 else np.nan))
        for sub in ['all','no_hst_ceph','cepheids','JWST']:
            use=(h.host==k)
            if sub=='no_hst_ceph':use&=h.method!='ceph_hst'
            if sub=='JWST':use&=h.method.str.endswith('jwst')
            if sub=='cepheids':use&=h.method.str.startswith('ceph')
            idx=h.index[use]
            val,V,T=gls(Y[idx],np.ones((len(idx),1)),C[np.ix_(idx,idx)])
            row=np.zeros(len(Y));row[idx]=T[0];row[a]-=1
            if sub=='no_hst_ceph':leaders.append(row)
            comparisons.append(dict(host=k,set=sub,mu=val[0],err=V[0,0]**.5,D=dist(val[0]),
                    minus_hst=row@Y,sigma=np.sqrt(max(0,row@C@row))))
    L=np.array(leaders);delta=L@Y;cov=L@C@L.T
    z,V,_=gls(delta,np.ones((3,1)),cov)
    q=delta-z[0]
    save([dict(common_shift=z[0],se=np.sqrt(V[0,0]),chi2=q@la.solve(cov,q),dof=2)],'comparison_mean')
    save(diffs,'measurements');save(comparisons,'combined_local')
    pd.DataFrame(B,index=h.label,columns=h.label).to_csv(P/'measurement_cov.csv')
    pd.DataFrame(cov,index=host3,columns=host3).to_csv(P/'comparison_cov.csv')
def main():
    contrast_table()
    cases=['original','add_two','li_all','four_new','maser_only','extra_sys','TRGB_alt','matched_HST',
           'only_hst','only_jagb','only_jwst','no_hst_trgb','longest']
    fits=[];hosts=[];changes=[];checks=[]
    prior=pd.read_csv(P/'reference.csv')
    for m in METH:
        for case in cases:
            if case not in ('original','add_two','li_all','only_hst','only_jagb','four_new') and m not in METH[:2]:continue
            directfit=direct(m,direct_data(m,case));hs,delta,cv=directfit[3:]
            hosts.extend([dict(method=m,case=case,**row) for row in hs])
            solutions=[('NGC4258',directfit[:3])]
            # Matched HST Cepheid errors can only replace the isolated positive-definite N4258 block.
            if case!='matched_HST':solutions.append(('V99',network(m,case)))
            for name,(result,rate,hrate) in solutions:
                info=dict(method=m,case=case,model=name)
                fits.append(dict(**info,**result))
                if case=='original':
                    a=prior[(prior.method==m)&(prior.model==name)].iloc[0]
                    check={k:abs(result[k]-a[k]) for k in ('H','b','gain','peak')}
                    checks.append(dict(**info,**check))
                    assert max(check.values())<1.e-7
                if case not in ['original','add_two','li_all']:continue
                b=result['b'];H=result['H']
                groups={'three':np.array([1.,1.,1.,0.]),'all_far':np.array([0.,0.,0.,1.])}
                for j,k in enumerate(host3):groups[k]=np.eye(4)[j]
                for kind,way in groups.items():
                    r=rate@way;v=hrate@way
                    need=-b/r
                    changes.append(dict(**info,which=kind,db_dmu=r,dlogH_dmu=v,mu_for_zero=need,
                        fractional_distance_for_zero=10**(need/5)-1,H_at_zero=H*10**(need*v),
                        H_at_0p10=H*10**(.1*v),b_at_0p10=b+.1*r,H_at_0p12=H*10**(.12*v),b_at_0p12=b+.12*r,
                        sigma_b_from_three=np.sqrt(rate[:3]@cv@rate[:3]) if name=='NGC4258' else np.nan,
                        H_if_four_aligned=H*10**(hrate[:3]@delta) if name=='NGC4258' else np.nan,
                        b_if_four_aligned=b+rate[:3]@delta if name=='NGC4258' else np.nan))
    save(fits,'refits');save(hosts,'required');save(changes,'response');save(checks,'validation')
    # Fixed-weights response to illustrative choices. No SN-derived target is used as actual data.
    trials=[]
    for m in METH:
        dd=direct_data(m,'li_all');fit,rate,hr,rows,gaps,cov=direct(m,dd)
        high=np.array([33.140,31.950,32.059])-dd[-2]
        same=-fit['b']/rate[:3].sum()
        for tag,cor in [('original',np.zeros(3)),('long_values',high),('force_alignment',gaps),
                        ('erase_three',np.full(3,same)),('common_0p10',np.full(3,.10))]:
            alt=list(dd);alt[1]=dd[1]-indicators(dd[0])@cor;alt[-2]=dd[-2]+cor
            res=direct(m,tuple(alt))[0]
            assert abs(fit['b']+rate[:3]@cor-res['b'])<1e-8
            assert abs(fit['H']*10**(hr[:3]@cor)-res['H'])<1e-8
            trials.append(dict(method=m,trial=tag,**dict(zip(host3,cor)),**res))
    save(trials,'counterfactuals')
if __name__=='__main__':main()
