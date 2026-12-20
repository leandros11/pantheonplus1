"""Fixed 20 Mpc cross-checks of the mixed Hubble calibration, gravity lines and mass flags."""
from checks_v00 import *
from overlap import code
def models():
    for m in ['Pantheon+','SALT3','CSP','BayeSN']:
        r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        b=Z@(np.r_[d,fg]<20.)
        bias=E@H@(d>=20.)
        ch0=solve(A,y)[2]
        q,V,ch=solve(np.column_stack([A,b,bias]),y)
        se=np.sqrt(V.diagonal())
        h=10**q[r.ihub]
        yield dict(method=m,bp=q[-2],bc=q[-1],sbp=se[-2],sbc=se[-1],rho=V[-2,-1]/se[-2]/se[-1],
                   bsum=q[-2:].sum(),ssum=V[-2:,-2:].sum()**.5,H0=h,H0se=h*np.expm1(np.log(10)*se[r.ihub]),gain=ch0-ch)
def gravity():
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get('Pantheon+')
    b=Z@(np.r_[d,fg]<20.)
    c0=solve(A,y)[2]
    q,V,cu=solve(np.column_stack([A,b,w]),y)
    print('b, w and covariance',q[-2:],V[-2:,-2:])
    for B in (4.,0.):
        for n in (1.,-1.):
            a=3.75*n;j=-2.5*(.65+B)
            v,L,c=solve(np.column_stack([A,a*b+j*w]),y)
            assert np.isclose(c-cu,(q[-1]*a-q[-2]*j)**2/(V[-1,-1]*a*a+V[-2,-2]*j*j-2*a*j*V[-1,-2]))
            yield dict(B=B,n=n,deltaG_over_G=10**v[-1]-1,gain=c0-c,cost=c-cu)
def flagged():
    m='Pantheon+'
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    e=pd.read_csv(inp/'V00_V00_sn.csv')
    data=pd.read_csv('sn23/event_table.csv').set_index('id').loc[e.SN.map(code)].reset_index(drop=True)
    assert e.host.equals(data.host)
    assert data.mass.eq(10).sum()==0
    b=Z@(np.r_[d,fg]<20.)
    use=data.mass.notna()
    group=data.loc[use].groupby('host').mass_row
    flags=set(group.max().index[(group.max()>=10)&(group.min()<10)])
    assert flags=={'N1404','N3147'}
    for omit in ([],['N1404'],['N3147'],sorted(flags)):
        k=(use&~data.host.isin(omit)).to_numpy()
        F=data.mass.ge(10).to_numpy()
        far=H@d>=20.
        U=np.column_stack([A,E[:,~k]])
        v0,R0,c0=solve(np.column_stack([U,b]),y)
        x=np.column_stack([data.c,data.x1,F])[k]
        cov=E[:,k]@(x-x.mean(0))
        v,R,c=solve(np.column_stack([U,cov,b]),y)
        yield dict(omit=','.join(omit) or 'none',used=k.sum(),high_near=(k&~far&F).sum(),near=(k&~far).sum(),
                   high_far=(k&far&F).sum(),far=(k&far).sum(),b=v0[-1],se=R0[-1,-1]**.5,b_adj=v[-1],se_adj=R[-1,-1]**.5)
if __name__=='__main__':
    for name,rows in [('mixed',models()),('gravity_fit',gravity()),('flags',flagged())]:
        df=pd.DataFrame(rows)
        print(df.round(5).to_string(index=False))
        df.to_csv(out/(name+'.csv'),index=False)
