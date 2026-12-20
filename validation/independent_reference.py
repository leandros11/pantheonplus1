"""Gaussian maximum check with the independent score construction in tails.py."""
from tails import *
rows=[]
for i,m in enumerate(['Pantheon+','SALT3']):
    r=robust(m,0,990041+100*i,1000000)
    print(r,flush=True)
    rows.append(r)
pd.DataFrame(rows).to_csv(out/'independent_reference.csv',index=False)
