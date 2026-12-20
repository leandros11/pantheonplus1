"""Sensitivity checks on the positive-definite NGC 4258 calibration."""
from test20 import *
def controls():
    res=[];pair=[]
    for m in METH:
        t,y,S,*_=direct_data(m,CASE)
        j=events('BayeSN').index
        far=(t.D.to_numpy()>=20).astype(float)
        fn=t.host.isin(['N1316','N1404','N1365']).astype(float).to_numpy()
        hi=t.host.isin(['N5468','N5584','N2525']).astype(float).to_numpy()
        d=t.D.to_numpy()
        z=np.log10(d/20.)
        one=np.ones_like(y)
        for tag,Z in [('baseline',[]),('Fornax',[fn]),('three_far',[hi]),('both_groups',[fn,hi]),('logD',[z]),('D',[d/20])]:
            A=np.column_stack([one,*Z,far])
            c,V,T=gls(y,A,S)
            v=y-A@c
            chi=v@la.solve(S,v,assume_a='pos')
            base_gain=direct_chi(y,S)
            gain=c[-1]**2/V[-1,-1]
            res.append(dict(method=m,case=tag,b=c[-1],se=V[-1,-1]**.5,gain_step_conditional=gain,
                         gain_control_only=base_gain-chi-gain,gain_joint=base_gain-chi,
                         c1=c[1] if Z else np.nan,se1=V[1,1]**.5 if Z else np.nan,
                         c2=c[2] if len(Z)>1 else np.nan,se2=V[2,2]**.5 if len(Z)>1 else np.nan))
        keep=(fn+hi)==0
        c,V,T=gls(y[keep],np.column_stack([one[keep],far[keep]]),S[np.ix_(keep,keep)])
        res.append(dict(method=m,case='omit_six_hosts',b=c[-1],se=V[-1,-1]**.5,gain_step_conditional=c[-1]**2/V[-1,-1]))
        if m=='Pantheon+':continue
        for match in ['all_pairwise','common50']:
            ids=j if match=='common50' else t.index
            p=events('Pantheon+').loc[ids]
            a=t.loc[ids]
            assert (p.host==a.host).all()
            # Average standardized same-event differences within each host, then
            # weight each host equally. A constant method offset cancels.
            dd=pd.DataFrame(dict(diff=p.mag-a.mag,host=p.host,far=p.D>=20)).groupby(['host','far']).mean().reset_index()
            l=dd.loc[~dd.far,'diff'].to_numpy();r=dd.loc[dd.far,'diff'].to_numpy()
            v=l.var(ddof=1)/len(l)+r.var(ddof=1)/len(r)
            resu=stats.ttest_ind(r,l,equal_var=False)
            ci=resu.confidence_interval()
            pair.append(dict(method='Pantheon+ minus '+m,sample=match,sn=len(ids),hosts=len(dd),n_near=len(l),n_far=len(r),
                             double_diff=r.mean()-l.mean(),se=v**.5,p=resu.pvalue,lo95=ci.low,hi95=ci.high))
    for name,y in [('controls',res),('paired',pair)]:
        pd.DataFrame(y).to_csv(HERE/(name+'.csv'),index=False,float_format='%.13g')
def direct_chi(y,S):
    v=y-gls(y,np.ones((len(y),1)),S)[0][0]
    return v@la.solve(S,v,assume_a='pos')
if __name__=='__main__':controls()
