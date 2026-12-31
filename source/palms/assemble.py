"""Resolve cuff overlap with the measured forearm mesh, retaining rigid phalanges."""
from pathlib import Path
import sys,numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'clearance'))
import wrists
d=dict(np.load(P/sys.argv[1]))
rot=wrists.solve(d)
d['cuff_rad']=rot
h=d['hands']
up=wrists.unit(h[:,:,[5,9,13,17]].mean(2)-h[:,:,0])
r=h[:,:,5]-h[:,:,17]
rad=wrists.unit(r-(r*up).sum(-1,keepdims=True)*up)
d['axes']=np.stack((rad,up,np.cross(rad,up)*np.array([-1.,1.])[None,:,None]),axis=-1)
p=h[d['status']>0][:,1:].reshape(-1,5,4,3)
lengths=np.linalg.norm(np.diff(p,axis=2),axis=-1)*1000
print('max length residual mm',np.max(abs(lengths-d['lengths_mm'])))
assert np.max(abs(lengths-d['lengths_mm']))<1e-7
np.savez_compressed(P/sys.argv[2],**d)
