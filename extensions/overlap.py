from checks_v00 import *
def code(t):
    x=str(t).upper().split('_')[0].removeprefix('SN').replace('ASASSN-','ASAS').replace('ASASSN','ASAS')
    return {'1994DRICHMOND':'1994D','ASAS15SO':'2015SO'}.get(x,x)
def match(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    e=pd.read_csv(inp/('V00_'+r.tag+'_sn.csv'))
    data=pd.read_csv('revision/pantheon/Pantheon+SH0ES.dat',sep=r'\s+')
    ids=e.SN.map(code)
    data['event']=data.CID.map(code)
    cals=data[data.IS_CALIBRATOR==1].event
    prev=e.host.isin(pd.read_csv(inp/'previous_sn.csv').query("method==@m").host).to_numpy()
    assert np.array_equal(prev,ids.isin(cals).to_numpy())
    old=ids.isin(data.event).to_numpy();assert (old[prev]).all()
    if m=='Pantheon+':
        co=e.copy()
        co['original_42']=prev;co['in_original_table']=old
        co['number_of_rows']=ids.map(data.event.value_counts()).fillna(0).astype(int)
        co['Fornax']=co.host.isin(['N1316','N1365','N1380','N1404'])
        print(co[~prev].to_string(index=False))
        co.to_csv(out/'event_overlap.csv',index=False)
    b=Z@(np.r_[d,fg]<20.)
    def fit(keep):
        X=np.column_stack([A,E[:,~keep]])
        Q=la.orth(X)
        raw=b-Q@(Q.T@b)
        return raw,raw@raw
    b0,ib=fit(prev)
    for name,keep in [('in_PantheonPlus',old),('outside_PantheonPlus',prev|~old)]:
        a,ia=fit(keep)
        v=a-b0;ii=v@v
        assert np.isclose(ia-ib,ii)
        yield dict(method=m,case=name,used=sum(keep),N_added=sum(keep)-42,b=a@y/ia,se=ia**-.5,
              b_inc=v@y/ii,se_inc=ii**-.5,z_inc=v@y/np.sqrt(ii))
def mass():
    m='Pantheon+'
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    tab=pd.read_csv('sn23/event_table.csv').set_index('id')
    e=pd.read_csv(inp/('V00_V00_sn.csv'))
    t=tab.loc[e.SN.map(code)].reset_index(drop=True)
    assert e.host.equals(t.host)
    t['z_mass_V00']=t.mass_scaled+2*np.log10((H@d)/t.D)
    far=H@d>=20
    b=Z@(np.r_[d,fg]<20.)
    data=pd.read_csv('revision/pantheon/Pantheon+SH0ES.dat',sep=r'\s+')
    data['event']=data.CID.map(code)
    data.loc[data.HOST_LOGMASS<0,'HOST_LOGMASS']=np.nan
    unc=data.groupby('event').HOST_LOGMASS.mean()
    assert np.allclose(t.mass_row,e.SN.map(code).map(unc),equal_nan=True)
    assert np.allclose(t.mass,t.groupby('host').mass_row.transform('median'),equal_nan=True)
    assert np.array_equal(t['c'].notna(),t.mass.notna())
    good=t.mass.notna()&t.z_mass_V00.notna()
    for col in ['mass','z_mass_V00']:
        for mask,k in [('matched48',good),('own',t[col].notna())]:
            val=(t[col]>10).to_numpy()
            X=np.column_stack([A,E[:,~k]])
            q,V,ch=solve(np.column_stack([X,b]),y)
            if k.sum()<=49:
                extra=np.column_stack([t.c,t.x1,val])[k]
            else:extra=val[k,None].astype(float)
            adj=E[:,k]@(extra-extra.mean(axis=0))
            v,M,loss=solve(np.column_stack([X,adj,b]),y)
            yield dict(mass=col,sample=mask,N=sum(k),near=sum(k&~far),near_high=sum(k&~far&val),far=sum(k&far),far_high=sum(k&far&val),n_covariates=extra.shape[1],b_raw=q[-1],se_raw=V[-1,-1]**.5,b_adj=v[-1],se_adj=M[-1,-1]**.5)
if __name__=='__main__':
    methods=['Pantheon+','SALT3','CSP','BayeSN']
    for name,rows in [('additions',[z for m in methods for z in match(m)]),('mass_check',list(mass()))]:
        a=pd.DataFrame(rows);a.to_csv(out/(name+'.csv'),index=False);print(a.round(5).to_string(index=False))
