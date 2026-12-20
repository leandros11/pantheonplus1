"""Fornax fixed effects in V00. Run at the root of the unpacked computational supplement.
Reads frozen V00 via extensions/checks_v00.py
and uses its scan() with new design columns in both null and alternative models.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(Path.cwd()/"extensions"))
from checks_v00 import get, solve, scan
OUT=Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)
METHODS=['Pantheon+','SALT3','CSP','BayeSN']
FHOSTS=['N1316','N1365','N1380','N1404']

def run(n=100000):
    output=[]
    for j,m in enumerate(METHODS):
        r,A,y,J,E,H,hosts,d,Z,fg,C,T,w=get(m)
        f=np.isin(hosts,FHOSTS)
        assert np.all(d[f]<20) and int(sum(H@f))==(6 if m=='BayeSN' else 7)
        b=Z@(np.r_[d,fg]<20.)
        S=E@H
        F=S@f
        # F is an unpenalized mean shift applied to the four named hosts' SN magnitudes only.
        # The Gaussian shared error in the paper instead regularizes this coefficient.
        base=solve(A,y)[2]
        print(m,flush=True)
        for k,(tag,M) in enumerate([('reference',A),('coverage',np.c_[A,S@C,S@T])]):
            c0=solve(M,y)[2]
            qb,Vb,cb=solve(np.c_[M,b],y)
            qf,Vf,cf=solve(np.c_[M,F],y)
            q,V,cbf=solve(np.c_[M,F,b],y)
            sd=np.sqrt(np.diag(V))
            for ix,cols in enumerate([M,np.c_[M,F]]):
                # Remeasure the stellar ordering and the step scores together, conditioning
                # on the named subset. No correction for selecting the subset after inspection.
                N=n if ix else 0
                seed=784113+10*j+k
                res=scan(cols,y,Z,d,J,fg,N,seed)
                assert np.isclose(res['g20'],(cf-cbf) if ix else (c0-cb))
                if not ix:
                    best_orig=res['peak']
                    continue
                assert np.isclose((q[-1]/sd[-1])**2,cf-cbf)
                assert np.isclose((q[-2]/sd[-2])**2,cb-cbf)
                line=dict(method=m,model=tag,nF=int(sum(H@f)),base_chi2=base,other_nuisance_gain=base-c0,
                    b_orig=qb[-1],seb_orig=Vb[-1,-1]**.5,step_gain=c0-cb,step_peak=best_orig,
                    F_offset=qf[-1],seF_offset=Vf[-1,-1]**.5,F_gain=c0-cf,
                    both_gain=c0-cbf,F_given_step=q[-2],seF_given_step=sd[-2],F_gain_given_step=cb-cbf,
                    corr=V[-1,-2]/sd[-1]/sd[-2],**res)
                print(tag,{k:round(line[k],6) for k in ('F_offset','seF_offset','F_gain','F_given_step','seF_given_step','F_gain_given_step','b20','se20','g20','peak','p','p20') if k in line},flush=True)
                output.append(line)
        pd.DataFrame(output).to_csv(OUT/'models.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 100000)
