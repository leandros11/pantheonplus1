from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.stats import norm
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import fixed as f
r,h,t,hf,R,F=f.source('V00','Pantheon+')
df=f.events('Pantheon+').groupby('host').agg(D=('D','first'),n=('D','size')).sort_values('D')
cols=['ceph_hst','ceph_jwst','trgb_hst','trgb_jwst']
for k in cols:df[k]=df.index.isin(h.host[h.method==k]).astype(int)
df.insert(0,'rank',np.arange(1,len(df)+1))
df.to_csv(here/'coverage_v00.csv',float_format='%.13g')
assert (len(df),df.n.sum(),sum(df.D<20),df.n[df.D<20].sum())==(47,55,18,23)
both=df[cols[:2]].any(axis=1)&df[cols[2:]].any(axis=1)
assert (both.sum(),df.n[both].sum())==(20,22)
print('Host ranks')
for k in cols:print(','.join(str(v) for v in df.loc[df[k].eq(1),'rank']))
print(','.join(str(i)+'/'+str(v) for i,v in enumerate(df.n,1)))
print(','.join('%i/%.1f'%(v,d) for v,d in zip(df['rank'],df.D) if v in [1,6,12,18,24,30,36,42,47]))
