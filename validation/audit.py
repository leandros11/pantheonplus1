"""Quick cross-checks for the report. Run from the extracted supplement root."""
from refit import *
def verify():
    sc.verify()
    pp=sc.source('V00','Pantheon+')[2].set_index('id')
    s3=sc.source('V00','SALT3')[2].set_index('id').loc[pp.index]
    assert len(pp)==55 and (s3.host==pp.host).all()
    assert np.array_equal(pp.sigma,s3.sigma)
    print('Identical calibrator uncertainties',int(np.count_nonzero(pp.sigma==s3.sigma)))
    assert pp.loc['1992A','host']=='N1380'
    assert '1992A' not in set(sc.source('V00','BayeSN')[2].id)
    def test(m):
        r,t,A,y,E,b,*_=fx.system(m)
        keep=fx.selection.reindex(t.index).low.eq(True).to_numpy()
        F=t.host.isin(fx.NEAR).to_numpy(float)
        assert keep.sum()==24 and (F@keep)==6 and np.sum(keep & (t.D<20))==12
        rows=[]
        for use in (False,True):
            x=np.column_stack([A,E[:,~keep],E@F,b]) if use else np.column_stack([A,E[:,~keep],b])
            coeff=la.lstsq(x,y)[0]
            c=la.pinv(x)
            val=coeff[-1];se=la.norm(c[-1])
            tag='low_FN' if use else 'low'
            ref=pd.read_csv('revision/fixed20.csv')
            q=ref[(ref.method==m)&(ref.case==tag)].iloc[0]
            assert np.isclose(val,q.b) and np.isclose(se,q.sb)
            rows.append(dict(method=m,n=24,test=tag,b=val,se=se))
        return rows
    return pd.DataFrame([row for m in ['Pantheon+','SALT3','CSP','BayeSN'] for row in test(m)])
def cluster_influence():
    for m in ['Pantheon+','SALT3']:
        r,t,A,y,E,b,*_=fx.system(m)
        mask=t.host.isin(fx.NEAR+['N1380']).to_numpy()
        assert mask.sum()==7
        w0=la.pinv(np.column_stack([A,b]))[-1]
        w1=la.pinv(np.column_stack([A,E[:,mask],b]))[-1]
        # Distinct calibrator rows have diagonal SN covariance here.
        # Removing them is equivalent to one nuisance per removed magnitude.
        d=w0-w1
        assert np.isclose(d@d,w1@w1-w0@w0)
        yield dict(method=m,b0=w0@y,b1=w1@y,difference=d@y,se=la.norm(d),ratio=(d@y)/la.norm(d))
if __name__=='__main__':
    rows=verify()
    print(rows.to_string(index=False))
    rows.to_csv(out/'low_extinction.csv',index=False)
    diff=pd.DataFrame(cluster_influence())
    print(diff.to_string(index=False))
    diff.to_csv(out/'fixed_cluster_difference.csv',index=False)
