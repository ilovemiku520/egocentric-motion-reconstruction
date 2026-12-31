from pathlib import Path
import sys,hashlib,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'objects'))
from core import *
from physical import rad,load,probe
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
# This portable copy accepts regenerated intermediate archives after checking the required frame range.
V=dict(np.load(P/'pose-objects.npz'));O=load('stirrer');F=O['frames'];N=len(F);HH=V['hands'][F,1]
assert np.array_equal(F,np.arange(1319,1396)) and np.isfinite(HH).all()
def img(x,eye=0):return st.project((x-C[F,None])@R[F],eye)*2.5
def stickframe(o):
    z=unit(o['b']-o['a']);center=(o['a']+o['b'])*.5
    x=unit(np.cross(z,center-C[F]));y=np.cross(x,z)
    return np.stack([x,y,z],2)
