"""Separate the Hubble-flow shape residuals from the part sensitive to a step."""
from sensitivity import *
out=[]
for m in f.METH:
    r,t,hf,flo,X,Y,C,K,wh,wd,hosts,pos,ic=sc.rung(m)
    use=sc.maskflow(hf,'native',74.)
    L=la.cholesky(flo['C'][np.ix_(use,use)],lower=True)
    U=la.solve_triangular(L,np.column_stack([np.ones(sum(use)),flo['alpha'][use]+5]),lower=True)
    x,y=U.T
    z=y-x*(x@y)/(x@x)
    base=reduced(m,[])
    flow=z@z
    delta=base.chi-flow
    degrees=len(z)-1
    nflow=int(((flo['U'][use]/74.)<20).sum())
    out.append(dict(method=m,n_flow_in20=nflow,chi_full=base.chi,dof_full=base.dof,lower_tail_full=chi2.cdf(base.chi,base.dof),chi_internal_flow=flow,df_internal=degrees,lower_tail_internal=chi2.cdf(flow,degrees),chi_network_mean=delta,df_mean=base.dof-degrees,lower_tail_mean=chi2.cdf(delta,base.dof-degrees)))
df=pd.DataFrame(out)
print(df.round(6).to_string(index=False))
df.to_csv(here/'flow.csv',index=False,float_format='%.12g')
