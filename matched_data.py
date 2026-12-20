"""Match R22 calibrators by name AND host. Build relative IDL translations on shared flow events."""
import json, hashlib, shutil
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import linalg as la

BASE=Path(__file__).resolve().parent
SRC=BASE/'matched_input'
OUT=BASE/'matched_methods'
OUT.mkdir(exist_ok=True)
PIN='cc0a4b9f36e65470d514f254a3c5cffa463fbd94'
FILES={
 'Pantheon+':('sn1a_calib','sn1a_hf_pp','sn1a_covar_pp'),
 'SALT3':('rung3_salt3','hf_salt3','hf_salt3_cov'),
 'CSP':('sn1a_cal_csp_burns','hf_csp_lluis_v2','hf_csp_lluis_v2_cov'),
 'BayeSN':('sn1a_calib_bayessn','sn1a_hf_bayessn','sn1a_covar_bayessn')}
METHODS=list(FILES)
REF=-19.401
ERR=.027
def out(df,name):
    pd.DataFrame(df).to_csv(OUT/(name+'.csv'),index=False,float_format='%.14g')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(path):
    SRC.mkdir(exist_ok=True)
    records={}
    for group in FILES.values():
        for key in group:
            fn=key+'.dat'
            src=Path(path)/fn
            records[fn]=digest(src)
            shutil.copyfile(src,SRC/fn)
    (SRC/'sources.json').write_text(json.dumps(dict(commit=PIN,sha256=records),indent=2))
def cid(s):
    t=str(s).upper().removeprefix('SN').replace('ASASSN-','ASAS').replace('ASASSN','ASAS')
    return '2015SO' if t=='ASAS15SO' else t
def load():
    src=json.loads((SRC/'sources.json').read_text())
    assert src['commit']==PIN
    assert {k+'.dat' for group in FILES.values() for k in group}==set(src['sha256'])
    for file,h in src['sha256'].items(): assert digest(SRC/file)==h
    rows=[r.split() for r in (BASE/'input/paper_22.txt').read_text(encoding='utf-8').splitlines()
          if len(r.split())==9 and r.split()[-1].isdigit()][:37]
    lookup={cid(sn):(sn,r[0],float(r[5].replace(',','.'))) for r in rows for sn in r[1].split(',')}
    assert len(lookup)==42
    cal=[]; hf={}; cov={}
    for m,(c,f,v) in FILES.items():
        seen=set()
        for line in (SRC/(c+'.dat')).read_text().splitlines():
            if not line.partition('#')[0].strip():continue
            _,host,source_sn,value,err,*_=line.partition('#')[0].split()
            name=cid(source_sn)
            if name not in lookup:continue
            sn,g,D=lookup[name]
            assert host.replace('Mrk1337','M1337').replace('UGC9391','U9391')==g and name not in seen
            seen.add(name)
            sig=np.hypot(float(err), .15 if m=='BayeSN' else 0.)
            cal.append(dict(method=m,sn=sn,host=g,D_Mpc=D,source_name=source_sn,value=float(value),
                            quoted_error=float(err),sigma_used=sig))
        assert seen==set(lookup)
        d=pd.read_csv(SRC/(f+'.dat'),comment='#',header=None,sep=r'\s+',
                      names='name mb err zhel zcmb vp sdss mrs mpp'.split())
        a=np.loadtxt(SRC/(v+'.dat'))
        assert a[0]==len(d)
        cov[m]=a[1:].reshape(len(d),len(d))
        assert np.allclose(cov[m],cov[m].T)
        d['id']=d.name.map(cid)
        hf[m]=d
    table=pd.DataFrame(cal)
    assert len(table)==4*42 and table.host.nunique()==37
    common=sorted(set.intersection(*(set(df.id) for df in hf.values())))
    assert len(common)==14 and not (set(common)&set(lookup))
    out(table,'calibrators')
    # One mean per physical SN. This makes the common redshift and peculiar velocity cancel in paired differences.
    flow=pd.DataFrame(dict(CID=common))
    for m,d in hf.items():
        g=d[d.id.isin(common)].groupby('id')
        for field in ('mb','zhel','zcmb'):
            flow[m+'_'+field]=g[field].mean().loc[common].to_numpy()
        flow[m+'_rows']=g.size().loc[common].to_numpy()
    out(flow,'flow_objects')
    # Independent sensitivity check with different weights. Apply one common PP redshift and
    # 2M++ velocity to each event and propagate the respective flow covariance through the average.
    c=299792.458
    zhel=flow['Pantheon+_zhel'].to_numpy()
    zcmb=flow['Pantheon+_zcmb'].to_numpy()
    vp=hf['Pantheon+'].groupby('id').mpp.mean().loc[common].to_numpy()
    z=(1+zcmb)/(1+vp/c)-1
    assert min(z)>.023 and max(z)<.15
    q0,j0=-.55,1.
    dist=c*z*(1+zhel)/(1+z)*(1+.5*(1-q0)*z-(1-q0-3*q0*q0+j0)*z*z/6)
    vel2=(5*np.log10(1+240/(c*z)))**2
    offsets={}; records=[]
    for m,d in hf.items():
        A=(np.array(common)[:,None]==d.id.to_numpy()).astype(float)
        A/=A.sum(axis=1,keepdims=True)
        mag=A@d.mb.to_numpy()
        assert np.allclose(mag,flow[m+'_mb'])
        V=A@cov[m]@A.T+np.diag(vel2)
        w=la.solve(V,np.ones(len(V)),assume_a='pos'); w/=w.sum()
        intercept=w@(mag-5*np.log10(dist)-25)
        if m=='Pantheon+': ref=intercept
        delta=mag-flow['Pantheon+_mb'].to_numpy()
        if m=='Pantheon+': delta*=0.
        assert np.all(abs(delta-np.median(delta))<.5)
        offset=delta.mean()
        sem=delta.std(ddof=1)/np.sqrt(len(delta))
        gls=intercept-ref
        offsets[m]=dict(main=(offset,np.hypot(ERR,sem)),fixed_width=(offset,ERR),
                        median=(np.median(delta),np.hypot(ERR,sem)),gls=(gls,np.hypot(ERR,sem)))
        if m!='Pantheon+':
            for j,name in enumerate(common):
                part=np.delete(delta,j)
                offsets[m]['leave_out_'+name]=(part.mean(),np.hypot(ERR,part.std(ddof=1)/np.sqrt(len(part))))
            for t in [-.03,.03]:
                offsets[m][f'offset_{t:+.2f}']=(offset+t,np.hypot(ERR,sem))
        records.append(dict(method=m,n_flow=len(delta),paired_offset=offset,offset_se=sem,
                    IDL_center_in_source_units=REF+offset,IDL_sigma=np.hypot(ERR,sem),
                    median_offset=np.median(delta),gls_offset=gls))
    out(records,'calibration')
    return table,offsets
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:stage(sys.argv[1])
    load()
