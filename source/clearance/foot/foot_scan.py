"""Test the unchanged landmarks triangle meshes under a world-vertical ankle swivel."""
import os,sys,csv,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parent.parent
sys.dont_write_bytecode=True
for key in ('OPENBLAS','BLIS','NUMBA','MKL','OMP','NUMEXPR'):
    os.environ[key+'_NUM_THREADS']='1'
os.environ['NUMBA_CACHE_DIR']=str(P/'numba-cache')
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'landmarks'/'diagnosis'))
import surfaces as sf
from stereo import project
import numpy as np
J=sf.J.copy()
body=np.load('body/pose-body.npz')
stance=body['stance'];swing=np.load('body/legs-auto.npz')['swing']
assert np.array_equal(J[:,14:],body['J'][:,14:])
eligible=(stance<.5)&(swing>.01)
def contacts(file):
    with open(file,encoding='utf-8') as f:
        return sorted({int(r['frame']) for r in csv.DictReader(f) if r['class']=='cross_legs' and r.get('mode','5')=='5'})
targets=contacts('landmarks/diagnosis/full.csv')
def rot(point,anchor,angle):
    t=np.radians(angle)
    x,y=np.cos(t),np.sin(t)
    return (point-anchor)@np.array([[x,y,0],[-y,x,0],[0,0,1.]])+anchor
def clear_angles(i,s,angles):
    side='LR'[s]
    parts={k:v for k,v in sf.get(i).items() if sf.classify(k)[1] in sf.legs}
    anchor=J[i,16+4*s]
    def moved(name,part,angle):
        if name not in {side+'.shoe',side+'.sole'}:return part
        return rot(part[0],anchor,angle),part[1]
    valid=[]
    for a in angles:
        meshes={n:moved(n,p,a) for n,p in parts.items()}
        if not any(r[0]=='cross_legs' for r in sf.hits(meshes)):valid.append(a)
    return valid
if __name__=='__main__':
    for i in targets:
        for s in [0,1]:
            if stance[i,s]>=.5:continue
            valid=clear_angles(i,s,range(-45,46))
            print(i,'LR'[s],'eligible',eligible[i,s], 'solutions',valid,flush=True)

