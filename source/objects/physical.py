"""MuJoCo replay. A reset before each probe avoids accumulating invented motion."""
from core import *
import mujoco as mj
scenes=['drawer','stirrer','door','handle']
rad=np.array([10.6,8.9,9.2,8.6,7.4])[:,None]*np.array([1.,.88,.79])
def load(scene):
    o=dict(np.load(P/scene/'object.npz'))
    s=int(scene!='handle')
    ok=v['status'][o['frames'],s]>0
    o={k:a[ok] for k,a in o.items()}
    assert np.all(np.diff(o['frames'])==1)
    o.update(scene=scene,side=s)
    return o
from distance import probe as _probe
def probe(o,hand,shift=0.,steps=12):
    return _probe(o,hand,v['lengths_mm'],C,shift,steps)
if __name__=='__main__':
    for scene in scenes:
        if not (P/scene/'object.npz').exists():continue
        o=load(scene);f=o['frames'];g,k,n=probe(o,H[f,o['side']])
        print(scene,len(f),f[[0,-1]],g.min(),k.max(),n.max(),np.sum(g.min((1,2))< -3))
