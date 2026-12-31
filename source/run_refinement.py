"""Reconstruct contact and complete hidden fingers after the upstream run."""
from pathlib import Path
import argparse,sys,subprocess,os
D=Path(__file__).resolve().parent
def run(script,*args,cwd=None):
    p=D/script
    print('Processing',script,flush=True)
    subprocess.run([sys.executable,'-s','-B','-u','-X','utf8',str(p),*args],check=True,cwd=cwd or D)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--objects',action='store_true',help='Regenerate the supplied calibrated scene proxies')
    parser.add_argument('--selected',action='store_true',help='Use the supplied parameters for the final articulated pinch')
    opts=parser.parse_args()
    for key in ('OPENBLAS','BLIS','NUMBA','MKL','OMP','NUMEXPR'):
        os.environ[key+'_NUM_THREADS']='1'
    for key in ('PYTHONPATH','PYTHONOPTIMIZE'):os.environ.pop(key,None)
    os.environ['DATASET']=str(opts.recording.resolve(strict=True))
    if not (D/'tracking/pose-tracking-30hz.npz').is_file():raise SystemExit('Run run_upstream.py first')
    if (D/'pinch/pose.npz').exists():raise SystemExit('Use a fresh working copy to preserve the completed output')
    if opts.objects:
        run('objects/stick.py')
        for folder,steps in [('objects/door','data fit export'),('objects/drawer','data ridge solve size export'),
                             ('objects/handle','decode track geometry'),('interaction/shaft','data line fit export')]:
            for s in steps.split():run(folder+'/'+s+'.py',cwd=(D/folder if folder.endswith('handle') else D))
    for name in ['objects/outlines','objects/object_fit','objects/assemble','interaction/pad',
                 'interaction/silhouette','interaction/grip','interaction/surfaces']:
        run(name+'.py')
    run('interaction/contactik.py','7,-2,0,-3')
    for name in ['interaction/freeze','completion/visibility/estimate','completion/prior/suggest']:
        run(name+'.py')
    run('completion/gap/gap.py','--mode','fill')
    run('completion/fusion.py')
    run('pinch/prior/apply_thumb.py')
    if not opts.selected:run('pinch/fit.py')
    run('pinch/assemble.py',*(['--selected'] if opts.selected else []))
    print('Saved pinch/pose.npz')
if __name__=='__main__':main()
