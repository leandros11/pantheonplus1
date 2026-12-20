"""Regenerate the five TikZ graphics from the numerical tables."""
import os,subprocess,sys,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent
os.chdir(base)
def run(*a):
    subprocess.run([sys.executable,'-B',*a],check=True)
run('validation/figure_hosts.py')
run('revision/coverage.py')
run('short_paper/draw_hosts.py')
run('-c',"import sys; sys.path.insert(0,'revision'); import figures; figures.panels()")
run('extensions/plot_cohorts.py')
run('robustness/plot_fornax.py')
for k in ('Profiles','Cohorts','Fornax'):
    shutil.copyfile(base/'revision'/('SH0ES_'+k+'.tex'),here/('Fig_'+k+'.tex'))
run('short_paper/draw_joint.py')
print('Wrote all five figure inputs in short_paper.')
