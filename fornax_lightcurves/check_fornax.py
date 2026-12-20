"""Fit the models in Table IV, using the unmodified V00 inputs.
Run python fornax_lightcurves/check_fornax.py from the extracted archive.
Use --write only to regenerate the three result tables.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
os.chdir(base.parent)
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path("extensions").resolve()))
from overlap import code, get

def output(frame,filename,precision):
    path = base/filename
    if "--write" in sys.argv:
        frame.to_csv(path,index=False,float_format=precision)
    else:
        expected=pd.read_csv(path)
        pd.testing.assert_frame_equal(frame,expected,check_dtype=False,
                check_exact=False,rtol=2e-8,atol=2e-10)
fn = ["N1316", "N1365", "N1380", "N1404"]
root = Path("full_H0DN/inputs")
r, A, y, J, E, H, hosts, d, Z, fg, C, T, w = get("Pantheon+")
events = pd.read_csv(root / "V00_V00_sn.csv")
idx = events.SN.map(code)
assert idx.is_unique
t = pd.read_csv("sn23/event_table.csv").set_index("id").loc[idx].reset_index(drop=True)
assert t.host.equals(events.host)
# Rebuild the catalogue quantities, with one entry per explosion.
cat = pd.read_csv("revision/pantheon/Pantheon+SH0ES.dat", sep=r"\s+")
cat.loc[cat.HOST_LOGMASS < 0, "HOST_LOGMASS"] = np.nan
x = cat.groupby(cat.CID.map(code))[["c", "x1", "HOST_LOGMASS"]].mean().loc[
    lambda a: a.index.isin(idx)].reindex(idx).reset_index(drop=True)
x["logmass"] = x.groupby(t.host).HOST_LOGMASS.transform("median")
np.testing.assert_allclose(x[["x1", "c", "logmass"]], t[["x1", "c", "mass"]], equal_nan=True)
x["high"] = (x.logmass >= 10).astype(float)
x["x1sq"] = x.x1**2
x["break_m1"] = np.maximum(0, x.x1+1)
# Use the live V00 ordering, not the legacy D or far columns of the event table.
D = H @ d
near = D < 20
f = t.host.isin(fn).to_numpy()
assert (near[f]).all() and f.sum() == 7
x["logmass_z"] = t.mass_scaled + 2*np.log10(D/t.D)
x["high_z"] = (x.logmass_z >= 10).astype(float)
keep = x[["x1","c","logmass"]].notna().all(axis=1).to_numpy()
assert (keep.sum(), (keep&near).sum(), (keep&f).sum()) == (49,17,7)
k48 = keep & x.logmass_z.notna().to_numpy()
assert k48.sum() == 48
x["population"] = np.where(f, "Fornax", np.where(near, "other_near", "far"))
x["D_Mpc"] = D
x["SN"], x["host"] = events.SN, events.host
x["included"] = keep
output(x,"events.csv","%.10g")
desc = []
for label, mask in [("near",near),("Fornax",f),("other_near",near&~f),("far",~near)]:
    z = x[keep & mask]
    desc.append(dict(group=label,n=len(z), hosts=z.host.nunique(), mean_x1=z.x1.mean(),
        median_x1=z.x1.median(), sd_x1=z.x1.std(), n_x1_below_minus1=(z.x1 < -1).sum(),
        mean_c=z.c.mean(), median_c=z.c.median(), n_high=int(z.high.sum())))
summary = pd.DataFrame(desc)
output(summary,"populations.csv","%.9g")
print(summary.round(4).to_string(index=False))
# f is an additive magnitude offset in seven calibrators. b means far minus near.
# Hubble-flow and stellar constraints are identical across the fits.
F = E @ f.astype(float)
b = Z @ (np.r_[d,fg] < 20.)
ref = pd.read_csv("revision/fixed20.csv").query("method=='Pantheon+'").set_index("case")
groups = pd.read_csv("robustness/models.csv").query("method=='Pantheon+' and model=='reference'").iloc[0]
rows = []
def fit(tag, k, columns):
    # A dummy parameter for each missing calibrator exactly marginalizes its SN row.
    # Retain all other network observations. The residual terms live only on SN rows.
    a = x.loc[k,columns].to_numpy(dtype=float)
    a = a - a.mean(axis=0)
    X = np.column_stack([A,E[:,~k],E[:,k]@a])
    assert np.linalg.matrix_rank(X) == X.shape[1]
    Q = np.linalg.qr(X, mode="reduced")[0]
    def regress(*cols):
        m = np.column_stack([y,*cols])
        residuals = m-Q@(Q.T@m)
        Y, design = residuals[:,0], residuals[:,1:]
        est = np.linalg.lstsq(design, Y, rcond=None)[0]
        V = np.linalg.inv(design.T@design)
        # Compare with a full SVD including all network nuisance parameters.
        U,s,Vt = np.linalg.svd(np.column_stack([X,*cols]),full_matrices=False)
        assert s.min() > 1e-10
        vt = Vt[:,-len(cols):]
        np.testing.assert_allclose(est, vt.T@((U.T@y)/s), atol=1e-8)
        np.testing.assert_allclose(V,(vt.T/s**2)@vt,atol=1e-9)
        return est,np.sqrt(np.diag(V)),V
    bb,sb,_ = regress(b)
    ff,sf,_ = regress(F)
    q,s,v = regress(b,F)
    row = dict(model=tag,n=k.sum(),near=(k&near).sum(),n_F=(f&k).sum(),
        b_only=bb[0],se_b_only=sb[0],f_only=ff[0],se_f_only=sf[0],
        joint_b=q[0],se_joint_b=s[0],joint_f=q[1],se_joint_f=s[1],
        corr=v[0,1]/s.prod(),gain_f_given_b=(q[1]/s[1])**2)
    if tag in ref.index:
        np.testing.assert_allclose([bb[0],sb[0]],ref.loc[tag,["b","sb"]].astype(float),atol=1e-8)
    if tag=="physical":
        np.testing.assert_allclose([ff[0],sf[0],q[0],s[0],q[1],s[1]],[
            groups.F_offset,groups.seF_offset,groups.b20,groups.se20,groups.F_given_step,groups.seF_given_step],atol=1e-8)
    rows.append(row)
lin = ["c","x1","high"]
fit("physical", np.ones(len(x), bool), [])
fit("with_properties",keep,[])
fit("covariates",keep,lin)
fit("x1_squared",keep,lin+["x1sq"])
fit("x1_broken",keep,lin+["break_m1"])
fit("catalogue48",k48,lin)
fit("z0MGS48",k48,["c","x1","high_z"])
results = pd.DataFrame(rows)
print(results.round(5).to_string(index=False))
output(results,"fits.csv","%.12g")
