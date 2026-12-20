from checks_v00 import *
from overlap import code
def cohorts(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    e=pd.read_csv(inp/('V00_'+r.tag+'_sn.csv'))
    data=pd.read_csv('revision/pantheon/Pantheon+SH0ES.dat',sep=r'\s+')
    ids=e.SN.map(code)
    data['event']=data.CID.map(code)
    orig=ids.isin(data.loc[data.IS_CALIBRATOR==1,'event']).to_numpy()
    far=H@d>=20.
    assert sum(far)==32 and sum(orig)==42 and (orig[far]).all()
    cluster=e.host.isin(['N1316','N1365','N1380','N1404']).to_numpy()
    cids=ids.isin(data.event).to_numpy()
    b=Z@(np.r_[d,fg]<20.)
    def est(near):
        X=np.column_stack([A,E[:,~(near|far)]])
        raw=b-X@np.linalg.lstsq(X,b,rcond=None)[0]
        a=raw/(raw@raw)
        # Direct unconstrained least-squares cross-check.
        q,V,ch=solve(np.column_stack([X,b]),y)
        assert np.isclose(q[-1],a@y) and np.isclose(V[-1,-1],a@a)
        return a
    groups={'original':orig&~far,'added':~orig,'catalogued':~orig&cids,'absent':~cids,
            'added_Fornax':~orig&cluster,'added_field':~orig&~cluster}
    weights={k:est(v) for k,v in groups.items()}
    co=pd.read_csv('revision/cohorts.csv').query("method==@m").iloc[0]
    assert np.allclose([weights[k]@y for k in ('original','added')],[co.b_orig,co.b_added])
    for key,u in weights.items():
        v=groups[key]
        yield dict(method=m,case=key,n_near=sum(v),n_hosts=e.host[v].nunique(),contrast=u@y,se=np.linalg.norm(u),z=(u@y)/np.linalg.norm(u))
    for k,j in [('catalogued','absent'),('added_Fornax','added_field'),('catalogued','original'),('absent','original')]:
        u=weights[k]-weights[j]
        yield dict(method=m,case=k+' minus '+j,contrast=u@y,se=np.linalg.norm(u),z=(u@y)/np.linalg.norm(u),rho=weights[k]@weights[j]/np.linalg.norm(weights[k])/np.linalg.norm(weights[j]))
    # Fit all events together. A common shift of both added subgroups would mean no difference between them.
    X=np.column_stack([A,b,E@groups['catalogued'],E@groups['absent']])
    vector=np.r_[np.zeros(X.shape[1]-2),-1.,1.]
    q,V,ch=solve(X,y)
    sd=np.sqrt(vector@V@vector)
    yield dict(method=m,case='joint_near_absent_minus_catalogued',contrast=q@vector,se=sd,z=q@vector/sd)
if __name__=='__main__':
    a=pd.DataFrame([item for m in ['Pantheon+','SALT3','CSP','BayeSN'] for item in cohorts(m)])
    print(a.round(5).to_string(index=False))
    a.to_csv(out/'cohort_checks.csv',index=False)
