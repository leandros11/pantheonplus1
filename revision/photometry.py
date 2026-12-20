"""Small, auditable readers and scaled GLS for the pinned SH0ES primary FITS arrays."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent

from scipy import linalg

HOSTS = ['M101','M1337','N0691','N1015','N0105','N1309','N1365','N1448',
         'N1559','N2442','N2525','N2608','N3021','N3147','N3254','N3370',
         'N3447','N3583','N3972','N3982','N4038','N4424','N4536','N4639',
         'N4680','N5468','N5584','N5643','N5728','N5861','N5917','N7250',
         'N7329','N7541','N7678','N0976','U9391']
FAR = ['N0105','N0976']

def primary_fits(path):
    """Read only unscaled floating-point primary images; reject other FITS layouts.

    The release uses big-endian float32, no extensions or scaling. This avoids
    a dependency on astropy; header, byte length, dimensions and finiteness checked.
    """
    b = Path(path).read_bytes()
    header = {}
    for i in range(0, len(b), 80):
        card = b[i:i+80].decode('ascii')
        if card[:8].strip() == 'END':
            offset = ((i+80+2879)//2880)*2880
            break
        if card[8:10] == '= ':
            header[card[:8].strip()] = card[10:].split('/')[0].strip()
    assert header['SIMPLE'] == 'T'
    assert int(header['BITPIX']) in (-32, -64)
    assert float(header.get('BSCALE','1')) == 1 and float(header.get('BZERO','0')) == 0
    dims = [int(header[f'NAXIS{j+1}']) for j in range(int(header['NAXIS']))]
    dtype = '>f4' if int(header['BITPIX']) == -32 else '>f8'
    size = int(np.prod(dims))
    assert len(b) == ((offset+size*np.dtype(dtype).itemsize+2879)//2880)*2880
    a = np.frombuffer(b, dtype=dtype, count=size, offset=offset).reshape(dims[::-1]).astype(float)
    assert np.isfinite(a).all()
    return a

def load():
    p = ROOT/'fits' if (ROOT/'fits').exists() else ROOT.parents[1]/'references/SH0ES_2022'
    tag = 'shoes_ceph_topantheonwt6.0_112221.fits'
    y,L,C = [primary_fits(p/f'all{k}_{tag}') for k in ['y','l','c']]
    L = L.T
    assert y.shape == (3492,) and L.shape == (3492,47) and C.shape == (3492,3492)
    assert np.max(abs(C-C.T)) < 1e-12
    return y,L,C

def whiten(y,A,C,semidefinite=False):
    if semidefinite:
        ev,U=linalg.eigh(C)
        keep=ev>1e-10
        W=U[:,keep].T / np.sqrt(ev[keep])[:,None]
        return W@y,W@A,W
    K=linalg.cholesky(C,lower=True)
    return linalg.solve_triangular(K,y,lower=True),linalg.solve_triangular(K,A,lower=True),K

def solve_white(yw,Aw):
    scale=np.linalg.norm(Aw,axis=0)
    if np.any(scale==0): raise ValueError('Inactive column')
    u,s,vt=linalg.svd(Aw/scale,full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-11))
    if rank != Aw.shape[1]: raise ValueError(f'Unidentified: rank {rank}/{Aw.shape[1]}')
    estimator=((vt.T/s)@u.T)/scale[:,None]
    q=estimator@yw
    S=(vt.T/s**2)@vt/scale[:,None]/scale[None,:]
    r=yw-Aw@q
    return q,S,float(r@r),estimator

def solve(y,A,C,semidefinite=False,weights=False):
    yw,Aw,K=whiten(y,A,C,semidefinite)
    q,S,chi,E=solve_white(yw,Aw)
    J=E@K if semidefinite else linalg.solve_triangular(K.T,E.T,lower=False).T
    return q,S,chi,J if weights else None

if __name__=='__main__':
    y,L,C=load()
    for i in range(3207,3215):
        print('prior',i,'y',y[i],'sigma',np.sqrt(C[i,i]),'correlated rows',np.sum(C[i]!=0))
    q,S,c,_=solve(y,L,C)
    print('baseline H0',10**(q[46]/5),'sigma',10**(q[46]/5)*np.log(10)/5*np.sqrt(S[46,46]),'chi2',c,flush=True)
    print('last10',q[37:])
