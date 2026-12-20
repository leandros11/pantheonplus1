"""Capture the public H0DN network and undo just the one-number SN Ia flow compression."""
from pathlib import Path
import os,numpy as np,pandas as pd,sys,io,configparser,inspect,contextlib,json,hashlib,tempfile
from scipy.constants import c as c_si
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'full_H0DN'
IN=DIR/'inputs'
UP=ROOT.parent/'references/H0DN/source/StefCas789-H0DN-cc0a4b9'
PIN='cc0a4b9f36e65470d514f254a3c5cffa463fbd94'
METHODS={'Pantheon+':'V00','SALT3':'V24','CSP':'V22','BayeSN':'V23'}
def save(df,name):
    pd.DataFrame(df).to_csv(IN/(name+'.csv'),index=False,float_format='%.17g')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(code,m):
    src=UP/'h0_constrainer'
    sys.path.insert(0,str(src))
    from h0_constrainer import main,solver,equations
    base=configparser.ConfigParser();base.read(src/'configs/base_variants_config.ini')
    variants=configparser.ConfigParser();variants.read(src/'configs/variants.ini')
    opt=configparser.ConfigParser()
    opt['DEFAULT']=dict(base.defaults())
    for key in [code,METHODS[m]]:
        sec=next(s for s in variants.sections() if s.split(' - ')[0]==key)
        opt['DEFAULT'].update(dict(variants[sec]))
    opt['DEFAULT'].update(dict(datadir=os.path.relpath(UP/'data'),verbose='False',warn='False',logfile='none',savefile='none'))
    cap={}
    build,solve=equations.build_equations,solver.solve_system
    def capture(*a,**kw):
        cap['args']=inspect.signature(build).bind(*a,**kw).arguments
        cap['eq']=build(*a,**kw)
        return cap['eq']
    def grab(eq):
        cap['fit']=solve(eq)
        return cap['fit']
    equations.build_equations,solver.solve_system=capture,grab
    try:
        with tempfile.TemporaryDirectory(dir=IN) as tp:
            cf=Path(tp)/'run.ini'
            with cf.open('w',encoding='utf-8') as f:opt.write(f)
            with contextlib.redirect_stdout(io.StringIO()):
                main.main(str(cf))
    finally:equations.build_equations,solver.solve_system=build,solve
    return cap['args'],cap['eq'],cap['fit']
def flow(a,eq):
    hf=a['sn1a_hf_df'].copy()
    speed=c_si/1000.
    beta=hf[a['sn1a_vp_column']].to_numpy()/speed
    z=(1+hf.zcmb.to_numpy())/np.sqrt((1+beta)/(1-beta))-1
    v=speed*((1+z)**2-1)/((1+z)**2+1)
    q,j=a['q0'],a['j0']
    k=1+.5*(1-q)*z-(1-q-3*q*q+j)*z*z/6
    U=(1+hf.zhel.to_numpy())/(1+z)*speed*z*k
    alpha=np.log10(U)-.2*hf.mb.to_numpy()
    C=a['sn1a_hf_cov']/25.+np.diag(np.log10(1+a['vpec_error']/v)**2)
    assert not a['z_range_sn1a'] and not a['sn1a_ignore_offdiag']
    w=np.linalg.solve(C,np.ones(len(C)))
    aa=w@alpha/w.sum(); sa=1/np.sqrt(w.sum())
    ss=(alpha-aa)@np.linalg.solve(C,alpha-aa)
    assert abs(aa-eq['a_sn1a'])<1.e-10 and abs(sa-eq['a_sn1a_err'])<1.e-10
    assert abs(ss-eq['chisq_sn1a_hf'])<1e-7
    return U,alpha,C
def main():
    IN.mkdir(exist_ok=True,parents=True)
    summ=[]
    for code in ['V00','V99','V99a','V97']:
        for m,tag in METHODS.items():
            a,e,f=get(code,m)
            h=a['host_df'];s=a['sn1a_calib_df'];hf=a['sn1a_hf_df']
            U,alpha,FC=flow(a,e)
            key=code+'_'+tag
            fields='iabs ihub ieq_sn1a_start ieq_h0_m1a ieq_coma_start ncoma nmm nepm ntf nsbf nsn2'.split()
            info={k:int(e[k]) if e[k] is not None else -1 for k in fields}
            res=dict(network=code,method=m,tag=tag,n_hostrows=len(h),host_count=h.host.nunique(),
                    sn=len(s),SNhosts=s.host.nunique(),HFrows=len(hf),H0=f['h0_value'],sH=f['h0_error'],
                    chi2=f['chi2'],dof=f['ndof'],rank=f['covar_rank'],neq=len(e['yval']),npar=e['npars'],
                    alpha=e['a_sn1a'],sa=e['a_sn1a_err'],hf_chi=e['chisq_sn1a_hf'],**info)
            summ.append(res)
            save(h,key+'_host');save(s,key+'_sn')
            np.savez_compressed(IN/(key+'.npz'),A=f['coeffs'],C=f['covar'],y=f['yval'],params=f['params'],V=f['invsolmat'])
            if code=='V00':
                save(hf.assign(flow_U=U,alpha=alpha),tag+'_flow')
                np.savez_compressed(IN/(tag+'_flow.npz'),U=U,alpha=alpha,C=FC)
            else:
                ref=np.load(IN/(tag+'_flow.npz'))
                assert np.allclose(U,ref['U']) and np.allclose(alpha,ref['alpha']) and np.allclose(FC,ref['C'])
            if code=='V99' and m=='Pantheon+':save(a['coma_df'],'coma')
            if m=='Pantheon+':
                print('method coverage',h.groupby('method').host.nunique().to_dict(),'calib',s.columns.tolist(),hf.columns.tolist())
            print(key,'H0',round(f['h0_value'],5),'chi2',round(f['chi2'],4),'ndof',f['ndof'],'cal',len(s),'hosts',s.host.nunique(),
                'flow',len(hf),sum(U/74<50.),'below 50', 'min',round((U/74).min(),2),flush=True)
    save(summ,'released')
    for src,name in [(ROOT/'cepheid_cuts/host_distances.csv','previous_hosts'),(ROOT/'cepheid_cuts/comparisons.csv','previous_grid'),
            (ROOT/'cepheid_cuts/calibration.csv','offsets'),(ROOT/'cepheid_cuts/flow_objects.csv','transfer_objects'),
            (ROOT/'matched_methods/calibrators.csv','previous_sn')]:
        (IN/(name+'.csv')).write_bytes(src.read_bytes())
    hashes={str(p.relative_to(UP)).replace(chr(92),'/'):digest(p) for key in ('data','h0_constrainer/configs','h0_constrainer/h0_constrainer')
            for p in (UP/key).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    (IN/'sources.json').write_text(json.dumps(dict(H0DN_commit=PIN,source_hashes=hashes),indent=2))
    (IN/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in IN.iterdir() if p.is_file() and p.name!='manifest.json'},indent=2))
if __name__=='__main__':
    if len(sys.argv)>1: UP=Path(sys.argv[1]).resolve()
    main()
