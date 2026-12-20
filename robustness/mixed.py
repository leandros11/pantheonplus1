"""V00 mixed H0 and independent direct fits. Run from the root of the supplement.
This check reconstructs the flow-free likelihood directly from V00 data, using an eigenbasis 
for the supported observations. Only the calibrator luminosity contrast is fitted without flow.
"""
from fornax import *
from scipy import linalg as la
from scipy.stats import chi2
def gls(D,y,W):
    U= W@D
    Q,R=la.qr(U,mode='economic')
    assert min(abs(R.diagonal()))>1.e-7
    right=la.solve_triangular(R,np.eye(len(R)))
    a=W@y
    q=right@(Q.T@a)
    err=a-U@q
    return q,right@right.T,err@err
def run():
    rows=[]; residuals=[]
    for m in METHODS:
        r,X,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        b=Z@(np.r_[d,fg]<20.)
        bias=E@H@(d>=20.)
        q,V,ch=solve(np.column_stack([X,b,bias]),y)
        idx=r.ihub
        def h(q,V):
            H0=10**q[idx]
            return H0,H0*np.expm1(np.log(10)*np.sqrt(V[idx,idx]))
        full,se=h(q,V)
        key='V00_'+r.tag
        inp=Path('full_H0DN/inputs')
        W=np.load(inp/(key+'.npz'))
        A,C0,Y=W['A'],W['C'],W['y']
        keep=np.arange(len(Y))!=r.ieq_h0_m1a
        lam,U=la.eigh(C0[np.ix_(keep,keep)])
        ok=lam>1.e-10
        R=(U[:,ok]/np.sqrt(lam[ok])).T
        ys=Y[keep]; Xs=A[keep]
        sf=pd.read_csv(inp/(key+'_sn.csv'))
        sn=r.ieq_sn1a_start+np.arange(len(sf))
        assert np.allclose(Y[sn],sf.m0_Bi)
        near=np.zeros(len(Y));near[sn]=sf.host.map(dict(zip(hosts,d)))<20.
        far=np.zeros(len(Y));far[sn]=1-near[sn]
        group=np.zeros(len(Y));group[sn]=sf.host.isin(FHOSTS)
        qs,Vs,cs=gls(np.c_[Xs,far[keep]],ys,R)
        cut,scut=h(qs,Vs)
        nflowin=int((fg<20).sum())
        if not nflowin:
            assert abs(full-cut)<1.e-8 and abs(se-scut)<1.e-8
            assert np.isclose(q[-2:].sum(),qs[-1]) and np.isclose(V[-2:,-2:].sum(),Vs[-1,-1])
        q0,V0,c0=gls(Xs,ys,R)
        qf,Vf,cf=gls(np.c_[Xs,group[keep]],ys,R)
        q2,V2,c2=gls(np.c_[Xs,group[keep],far[keep]],ys,R)
        # Reconstruct the one-mean and Fornax-only estimates independently with the 
        # original compressed release flow intercept for SALT methods (no overlap).
        if m in METHODS[:2]:
            lam,U=la.eigh(C0)
            ok=lam>1.e-10
            whole=(U[:,ok]/np.sqrt(lam[ok])).T
            qa,Va,ca=gls(A,Y,whole)
            qg,Vg,cg=gls(np.c_[A,group],Y,whole)
            qh,Vh,chh=gls(np.c_[A,group,-near],Y,whole)
            from_table=pd.read_csv(OUT/'models.csv').query("method==@m and model=='reference'").iloc[0]
            print(m,'compressed release',ca-cg,cg-chh,qh[-1])
            assert np.allclose([ca-cg,cg-chh,qh[-1]],[from_table.F_gain,from_table.g20,from_table.b20],atol=2.e-6)
        rows.append(dict(method=m,n_distinct_near_flow=nflowin,H_mixed=full,se_mixed=se,H_noSNflow=cut,se_noSNflow=scut,delta=full-cut,
                       b_sum=q[-2:].sum(),b_noSNflow=qs[-1],se_b_noSNflow=Vs[-1,-1]**.5,
                       noSNflow_step_gain=c0-cs,noSNflow_F_gain=c0-cf,noSNflow_b_given_F=q2[-1],
                       noSNflow_se_given_F=V2[-1,-1]**.5))
        # Conditional calibrator deviance from an offset per explosion after base nuisance fit. 
        for tag,M in [('one',X),('step',np.c_[X,b])]:
            Q=la.orth(M);R1=E-Q@(Q.T@E)
            u,s,_=la.svd(R1,full_matrices=False)
            k=sum(s>1.e-7)
            f=((u[:,:k].T@y)**2).sum()
            residuals.append(dict(method=m,model=tag,chi2_reduction=f,rank=k,reference_tail=chi2.sf(f,k)))
    for fn,data in [('mixed',rows),('residuals',residuals)]:
        df=pd.DataFrame(data);print(df.round(6).to_string(index=False))
        df.to_csv(OUT/(fn+'.csv'),index=False)
if __name__=='__main__':run()
