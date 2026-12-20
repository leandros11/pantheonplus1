"""Read-only checks on an unmodified extraction. Run at the archive root."""
from pathlib import Path
import json
import hashlib,os,sys,subprocess
root=Path(__file__).resolve().parent
os.chdir(root)
env=os.environ.copy()
env['PYTHONDONTWRITEBYTECODE']='1'
env['PYTHONIOENCODING']='utf-8'
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    env[name]='2'
count=0
for line in Path('SHA256SUMS').read_text(encoding='ascii').splitlines():
    digest,name=line.split('  ',1)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
        raise ValueError('Changed archive file '+name)
    count+=1
print('Verified',count,'checksums.',flush=True)
for item in json.loads(Path('upstream.json').read_text(encoding='utf-8')):
    path=Path(item['path'])
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise SystemExit('Missing or changed input '+str(path)+'. Run python fetch_inputs.py on a fresh checkout.')
for f in ['fornax_lightcurves/hubble.py' ,'short_paper/verify_short.py','fornax_lightcurves/check_fornax.py','short_paper/verify_supplement.py']:
    subprocess.run([sys.executable,'-B',f],env=env,check=True)
print('All checks passed.')
