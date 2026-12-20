from checks_v00 import *
def controls(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    S=E@H
    idx=np.r_[d,fg]
    M=np.column_stack([S@C,S@T]);q0=solve(A,y)[2]
    base,M0,ch0=solve(np.column_stack([A,M]),y)
    covonly=la.orth(A)
    rows=[]
    for cut in [20.,23.1]:
        b=Z@(idx<cut)
        q,V,ch=solve(np.column_stack([A,b]),y)
        q2,V2,ch2=solve(np.column_stack([A,M,b]),y)
        rows.append(dict(method=m,cut=cut,base_b=q[-1],base_se=V[-1,-1]**.5,ctrl_b=q2[-1],ctrl_se=V2[-1,-1]**.5,
            gain_over_coverage=ch0-ch2,step_info_fraction=V[-1,-1]/V2[-1,-1],gain_offsets_only=q0-ch0,
            gain_over_step=ch-ch2,offsetC=q2[-3],errorC=V2[-3,-3]**.5,offsetT=q2[-2],errorT=V2[-2,-2]**.5,
            fixed_partition_reference_chi2_2_tail=chi2.sf(ch-ch2,2)))
    return rows
def influence(m):
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
    rows=[]
    near=d<20.
    b=Z@(np.r_[d,fg]<20.)
    X=np.column_stack([A,b])
    q,V,ch=solve(X,y)
    Q=la.orth(X)
    O=E-Q@(Q.T@E)
    s=O.T@(y-X@q);G=O.T@O
    l=np.linalg.pinv(X)[-1]@E
    F=['N1316','N1365','N1380','N1404']
    for group in combinations(np.where(near)[0],4):
        omit=np.where(H[:,group].sum(1)>0)[0]
        M=G[np.ix_(omit,omit)]
        z=la.solve(M,l[omit],assume_a='pos')
        drop=z@s[omit];sig=np.sqrt(z@l[omit]);bb=q[-1]-drop
        isf=set(hosts[list(group)])==set(F)
        if isf:
            res=solve(np.column_stack([A,E[:,omit],b]),y)
            assert np.isclose(res[0][-1],bb) and np.isclose(res[1][-1,-1],V[-1,-1]+sig**2)
        rows.append([len(omit),isf,bb,sig,drop,drop/sig])
    arr=np.array(rows)
    fr=arr[arr[:,1]==1][0]
    for name,keep in [('four_hosts',np.ones(len(arr),bool)),('seven_SNe',arr[:,0]==7),('seven_SNe_same_mix',None)]:
        if keep is None:
            take=[sum(T[list(u)])==3 and sum(H[:,u].sum(1))==7 for u in combinations(np.where(near)[0],4)]
            keep=np.asarray(take)
        sub=arr[keep]
        yield dict(method=m,pool=name,N=keep.sum(),at_least_drop=np.count_nonzero(sub[:,4]>=fr[4]-1.e-9),at_least_z=np.count_nonzero(sub[:,5]>=fr[5]-1.e-9),
                   b_omitted=fr[2],sigma=fr[3],drop=fr[4],z=fr[5],median_drop=np.median(sub[:,4]))
if __name__=='__main__':
    a=pd.DataFrame([x for m in ['Pantheon+','SALT3','CSP','BayeSN'] for x in controls(m)])
    b=pd.DataFrame([x for m in ['Pantheon+','SALT3'] for x in influence(m)])
    for name,f in [('nuisance',a),('deletions',b)]:
        f.to_csv(out/(name+'.csv'),index=False);print(f.round(5).to_string(index=False))
