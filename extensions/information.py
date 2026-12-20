from checks_v00 import *
def nested(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    e=pd.read_csv(inp/('V00_'+r.tag+'_sn.csv'))
    prev=pd.read_csv(inp/'previous_sn.csv').query("method==@m")
    orig=e.host.isin(prev.host).to_numpy()
    assert orig.sum()==42 and ((H@d)[~orig]<20.).all()
    assert np.array_equal(~orig,(H@T)>0)
    cluster=e.host.isin(['N1316','N1365','N1380','N1404']).to_numpy()
    fixed=Z@(np.r_[d,fg]<20.)
    def fit(keep):
        X=np.column_stack([A,E[:,~keep]])
        Q=la.orth(X)
        raw=fixed-Q@(Q.T@fixed)
        return raw,raw@raw
    for name,keep in [('all',np.ones(len(orig),bool)),('omit_four_Fornax',~cluster),('omit_three_TRGB_Fornax',~(cluster&~orig))]:
        a,ia=fit(keep);b,ib=fit(keep&orig)
        # Direct orthogonal decomposition verifies the information increment.
        u=a-b; ii=ia-ib
        assert np.isclose(b@u,0,atol=1.e-7) and np.isclose(u@u,ii)
        assert np.max(abs(A.T@u))<1.e-6
        if name=='all':
            ref=pd.read_csv('revision/cohorts.csv').query("method==@m").iloc[0]
            assert np.allclose([a@y/ia,b@y/ib],[ref.b_all,ref.b_orig])
        yield dict(method=m,case=name,original=(keep&orig).sum(),added=(keep&~orig).sum(),b_all=a@y/ia,se_all=ia**-.5,
                  b_orig=b@y/ib,se_orig=ib**-.5,fraction_information_added=ii/ia,b_inc=u@y/ii,se_inc=ii**-.5,z_inc=u@y/np.sqrt(ii))
def leave(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    key='V00_'+r.tag
    W=np.load(inp/(key+'.npz'))
    h=pd.read_csv(inp/(key+'_host.csv'))
    y0=W['y'];C0=W['C'];ce=h.method.str.startswith('ceph')
    O=hosts!='N5584';no=h.host.ne('N5584')
    order=np.zeros((sum(O),len(y0)))
    for sel in (h.index[no],h.index[ce&no]):
        group=np.unique(h.host.iloc[sel])
        D=(h.host.iloc[sel].to_numpy()[:,None]==group).astype(float)
        wh=mat(C0[np.ix_(sel,sel)])
        op=np.linalg.pinv(wh@D)@wh
        for j,k in enumerate(hosts[O]):
            if k in group:
                order[j]=0;order[j,sel]=op[np.searchsorted(group,k)]
    dnew=10**((order@y0-25)/5)
    delta=dnew-d[O];j=abs(delta).argmax()
    return dict(method=m,largest_change=delta[j],host=hosts[O][j],change_in_rank=sum(np.argsort(d[O])!=np.argsort(dnew)),changed_at_20=sum((d[O]<20)!=(dnew<20)))
if __name__=='__main__':
    methods=['Pantheon+','SALT3','CSP','BayeSN']
    for name,rows in [('information',[v for m in methods for v in nested(m)]),('ordering',[leave(m) for m in methods])]:
        a=pd.DataFrame(rows)
        print(a.round(6).to_string(index=False))
        a.to_csv(out/(name+'.csv'),index=False)
