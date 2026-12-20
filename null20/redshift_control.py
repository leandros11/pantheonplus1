"""Redshift controls for the updated H0DN network, without an inverse-ladder prior.

Use the same inputs as null20/test20.py. Keep calibrators and the ordering
by stellar distances fixed. Restrict only the separate SN Ia flow sample.
A second fit uses only calibrated SNe and the NGC 4258 stellar measurements.
Run from SH0ES_audit with python null20/redshift_control.py.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "host3"))
from fit import update, events, maskflow, off, whiten, qr, gls, idx, inside_edges, METH

def profile(A, y, B, edges):
    """Fit the constant model and a separate step for each admissible split."""
    _, _, chi, Q, _ = qr(A, y)
    U = B - Q @ (Q.T @ B)
    sd = 1. / np.linalg.norm(U, axis=0)
    b = (y @ U) * sd**2
    gains = (b / sd)**2
    j, k = idx(edges, 20.), gains.argmax()
    p, V, chi1, _, _ = qr(np.column_stack([A, B[:, j]]), y)
    np.testing.assert_allclose([p[-1],V[-1,-1],chi-chi1],
                               [b[j],sd[j]**2,gains[j]],atol=1e-8)
    return dict(b=b[j], se=sd[j], gain=gains[j], peak=gains[k], lo=edges[k],
                hi=edges[k+1], peak_b=b[k], peak_se=sd[k])

def stellar(h, Y, C, t):
    """Direct GLS. No redshift distance, Hubble-flow row or H0 intercept."""
    hosts = np.unique(t.host)
    ix = h.index[(h.anchor=='N4258') & h.host.isin(hosts)].to_numpy()
    A = (h.loc[ix].host.to_numpy()[:,None] == hosts).astype(float)
    mu, V, _ = gls(Y[ix], A, C[np.ix_(ix, ix)])
    H = (t.host.to_numpy()[:,None] == hosts).astype(float)
    d = t.D.to_numpy()
    L = la.cholesky(np.diag(t.sigma.to_numpy()**2) + H@V@H.T, lower=True)
    e = inside_edges(d)
    R = np.column_stack([np.ones(len(t)),t.m0_Bi.to_numpy()-H@mu,d[:,None]>=e[1:]])
    R = la.solve_triangular(L, R, lower=True)
    return profile(R[:,:1], R[:,1], R[:,2:], e)

def controls(m):
    r,h,hf,f,X,Y,C,take = update(m,'li_all')
    t = events(m)
    d = t.D.to_numpy()
    base = dict(method=m, n_cal=len(t), n_host=t.host.nunique(), n_near=int(sum(d<20.)))
    yield dict(**base, selection='stellar_NGC4258', n_flow_rows=0,
               n_flow_unique=0, **stellar(h,Y,C,t))

    # Restore the release's flow-corrected redshifts and check the velocity coordinate.
    c = 299792.458
    beta = hf.vp_2mpp.to_numpy()/c
    z = (1 + hf.zcmb.to_numpy())/np.sqrt((1+beta)/(1-beta))-1
    q0, j0 = -.55, 1.
    k = 1 + .5*(1-q0)*z - (1-q0-3*q0**2+j0)*z**2/6
    U = (1+hf.zhel.to_numpy())/(1+z)*c*z*k
    np.testing.assert_allclose(U, f['U'], atol=1e-5, rtol=1e-9)
    native = maskflow(hf,'native',74.)
    # Replace the compressed intercept with the explicitly selected flow rows.
    take[r.ieq_h0_m1a] = False
    tr = np.zeros(len(Y))
    tr[r.ieq_coma_start:r.ieq_coma_start+r.ncoma] = 1.
    Y += off.loc[m,'paired_offset']*tr
    C += off.loc[m,'offset_se']**2*np.outer(tr,tr)
    W = whiten(C[np.ix_(take,take)])
    A0, y0 = W@X[take], W@Y[take]
    sn = r.ieq_sn1a_start + np.arange(len(t))
    for label, floor in [('V99',0.),('V99_z01',.01),('V99_z0233',.0233),('V99_no_Ia_flow',np.inf)]:
        keep = native & (z>=floor)
        n = keep.sum()
        fd = f['U'][keep]/74.
        e = inside_edges(np.r_[d, fd[fd<=max(d)]])
        B = np.zeros((len(Y),len(e)-1))
        B[sn] = -(d[:,None]<e[1:]).astype(float)
        A, y, B = A0, y0, W@B[take]
        if n:
            L = la.cholesky(f['C'][np.ix_(keep,keep)], lower=True)
            F = np.zeros((n,A0.shape[1]))
            F[:,r.ihub], F[:,r.iabs] = 1., -.2
            M = la.solve_triangular(L, np.column_stack(
                [F, f['alpha'][keep]+5., .2*(fd[:,None]<e[1:])]), lower=True)
            p = F.shape[1]
            A, y, B = np.vstack([A0,M[:,:p]]), np.r_[y0,M[:,p]], np.vstack([B,M[:,p+1:]])
        yield dict(**base,selection=label,n_flow_rows=n,n_flow_unique=hf.id[keep].nunique(),
                   min_z=z[keep].min() if n else np.nan, dropped=int(native.sum()-n),
                   **profile(A,y,B,e))

if __name__ == '__main__':
    out = pd.DataFrame([row for method in METH for row in controls(method)])
    ref = pd.read_csv(HERE/'fits.csv')
    for s, orig in [('V99','V99'),('stellar_NGC4258','NGC4258')]:
        cols = ['b','se','gain','peak','lo','hi','peak_b','peak_se']
        a = out[out.selection==s].set_index('method')
        b = ref[ref.model==orig].set_index('method')
        np.testing.assert_allclose(a[cols], b.loc[a.index,cols], atol=1.e-7,rtol=0.)
    out.to_csv(HERE/'redshift_control.csv',index=False,float_format='%.12g')
    print(out[['method','selection','n_flow_rows','dropped','b','se','gain','peak','lo','hi']].round(5).to_string(index=False))
