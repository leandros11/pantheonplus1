"""Check whether the fitted host moduli give the same memberships as the stellar sorting distances.
The likelihood as written uses the latter. This test describes the limits of a literal physical interpretation.
"""
from refit import *
def boundaries(m):
    r,h,t,hf,R,f=sc.source('V00',m)
    fit=sc.prepare('V00',m,False)
    v=sc.fit(fit)
    B,W=fit['eb'],fit['ew']
    i,j=np.unravel_index(v['gain'].argmax(),v['gain'].shape)
    b20=sc.idx(B,20.);w20=sc.idx(W,20.)
    for tag,a,c in [('SN20',b20,None),('joint20',b20,w20),('SNpeak',v['no_W'].argmax(),None),('jointpeak',i,j)]:
        use=[a] if c is None else [a,c+len(B)-1]
        q=la.lstsq(np.column_stack([fit['A'],fit['K'][:,use]]),fit['y'])[0]
        mu=R['A'][:len(h)]@q[:fit['A'].shape[1]]
        Dhat=pd.Series(10**((mu-25.)/5.),index=h.host).groupby(level=0).first()
        for par,bounds,cut,hh in [('B',B,a,t.host.unique()),('W',W,c,h.loc[h.ceph,'host'].unique())]:
            if cut is None:continue
            ds=sc.orders('V00')['cut'].loc[hh]
            dd=Dhat.loc[hh]
            lo=bounds[cut] if cut else min(ds);hi=bounds[cut+1]
            close=ds<hi
            near=dd[close].max();far=dd[~close].min()
            fixed=20 if tag.endswith('20') else (lo+hi)/2
            changed=' '.join(dd[(dd<fixed)!=close].index)
            yield dict(method=m,tag=tag,par=par,lo=lo,hi=hi,near_host=dd[close].idxmax(),near_max_fit=near,far_host=dd[~close].idxmin(),far_min_fit=far,compare_at=fixed,switched=changed,values=' '.join([str(round(x,3)) for x in dd[(dd<fixed)!=close]]))
if __name__=='__main__':
    rows=pd.DataFrame([item for m in ['Pantheon+','SALT3','CSP','BayeSN'] for item in boundaries(m)])
    print(rows[rows.switched.ne('')].round(3).to_string(index=False))
    rows.to_csv(out/'membership_check.csv',index=False)
