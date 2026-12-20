"""Reproduce Table V from the V00 likelihood, with no external H0 prior.
Run python fornax_lightcurves/hubble.py at the root of the analysis archive.
Use --write on a separate copy to regenerate hubble.csv.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg as la
from numpy.testing import assert_allclose

here = Path(__file__).resolve().parent
os.chdir(here.parent)
sys.path.insert(0, str(Path("robustness").resolve()))
from fornax import METHODS, FHOSTS, get
# Both numbers refer to the rounded Planck 2018 base flat LCDM inference.
planck, planck_se = 67.4, 0.5
fixed = pd.read_csv("revision/fixed20.csv").set_index(["method","case"])
groups = pd.read_csv("robustness/models.csv").set_index(["method","model"])
mixed = pd.read_csv("robustness/mixed.csv").set_index("method")

def check(a,b):
    assert_allclose(a,b,rtol=0,atol=2e-7)

def fit(X,y):
    # Work in the supported, whitened data subspace. Check QR against SVD.
    Q,R = la.qr(X,mode="economic")
    L = la.solve_triangular(R,np.eye(len(R)))
    q = L@(Q.T@y)
    V = L@L.T
    u,s,vt = la.svd(X,full_matrices=False)
    assert min(s) > 1e-8
    check(q,vt.T@((u.T@y)/s))
    check(V,(vt.T/s**2)@vt)
    a = y-X@q
    return q,V,a@a

rows = []
for m in METHODS:
    r,A,y,J,E,H,hosts,d,Z,fg,C,T,w = get(m)
    i = int(r.ihub)
    f = H@np.isin(hosts,FHOSTS)
    assert sum(f)==(6 if m=="BayeSN" else 7)
    assert (H@d)[f==1].max()<20
    # Extra columns multiply f, b_p and b_c. The base SN intercept represents
    # the distant flow population. Z includes the nearer flow events, if any.
    F = E@f
    P = Z@(np.r_[d,fg]<20.)
    B = E@H@(d>=20.)
    designs = dict(common=A, fornax=np.c_[A,F], physical=np.c_[A,P],
                   calibrator_bias=np.c_[A,B], mixed=np.c_[A,P,B])
    for name,X in designs.items():
        q,V,chi = fit(X,y)
        eta = q[i]
        h = 10**eta
        se = h*np.expm1(np.log(10)*np.sqrt(V[i,i]))
        if name=="common":
            q0,V0,c0,H0 = q,V,chi,h
        if name in ("common","physical","calibrator_bias"):
            prev = fixed.loc[m,name]
            check([h,se,c0-chi],[prev.H0,prev.sH0,prev.gain])
        if name=="mixed":
            z = mixed.loc[m]
            check([h,se,sum(q[-2:])],[z.H_mixed,z.se_mixed,z.b_sum])
        extra = {}
        if name=="fornax":
            z = groups.loc[m,"reference"]
            sf = np.sqrt(V[-1,-1])
            check([q[-1],sf,c0-chi],[z.F_offset,z.seF_offset,z.F_gain])
            # Restricting the free fit to f=0 recovers the one-mean fit.
            k = V[i,-1]/V[-1,-1]
            check(eta-q0[i],k*q[-1])
            check(V[i,i]-V0[i,i],k*k*V[-1,-1])
            check(h-H0,H0*np.expm1(np.log(10)*k*q[-1]))
            extra = dict(f=q[-1],se_f=sf,delta_M=q[r.iabs]-q0[r.iabs],
                         k_eta=k,rho_eta_f=V[i,-1]/sf/np.sqrt(V[i,i]))
        # This external comparison does not enter the fit.
        tension = abs(h-planck)/np.hypot(se,planck_se)
        rows.append(dict(method=m,case=name,n_sn=len(f),n_F=int(sum(f)),
                         H0=h,sH0=se,shift=h-H0,eta=eta,s_eta=np.sqrt(V[i,i]),
                         gain=c0-chi,T_planck=tension,**extra))
    if m in METHODS[:2]:
        # Independent check using the original compressed flow observation.
        key = "V00_"+r.tag
        inp = Path("full_H0DN/inputs")
        raw = np.load(inp/(key+".npz"))
        events = pd.read_csv(inp/(key+"_sn.csv"))
        delta = np.zeros(len(raw["y"]))
        delta[r.ieq_sn1a_start+np.arange(len(events))] = events.host.isin(FHOSTS)
        lam,U = la.eigh(raw["C"])
        good = lam>1.e-10
        W = (U[:,good]/np.sqrt(lam[good])).T
        for fitrow,M in zip(rows[-5:-3],[raw["A"],np.c_[raw["A"],delta]]):
            q,V,chi = fit(W@M,W@raw["y"])
            check([q[i],np.sqrt(V[i,i])],[fitrow["eta"],fitrow["s_eta"]])
out = pd.DataFrame(rows)
assert len(out)==20
path = here/"hubble.csv"
if "--write" in sys.argv:
    out.to_csv(path,index=False,float_format="%.13g")
else:
    pd.testing.assert_frame_equal(out,pd.read_csv(path),check_dtype=False,
                                  check_exact=False,rtol=2.e-8,atol=2.e-9)
print(out[["method","case","H0","sH0","shift","T_planck"]].round(5).to_string(index=False))
