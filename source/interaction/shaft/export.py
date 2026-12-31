"""Fit the shaft with an explicit free-end-to-capsule offset."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import *
fit=np.load(P/'fit.npz')
p,d,ev,le,w=(fit[k] for k in ('p','d','ev','le','w'))
radius=float(np.nanmedian(w)/2)
a=p+d*radius
b=a+d*L
confidence=.94*(.55+.45*np.minimum(1,support.mean((1,2))/.76))*np.exp(-np.mean(ev**2,axis=1)/4.-np.mean((le*support)**2,axis=(1,2))/.20)
assert np.all(np.isfinite(a+b)) and np.allclose(norm(b-a),L,atol=1e-10)
assert np.all((confidence>0)&(confidence<=1))
print('radius mm',radius*1000,'length mm',L*1000,'confidence',np.percentile(confidence,[0,50,100]))
print('axis changes deg',np.percentile(np.rad2deg(np.arccos(dot(d,unit(b0-a0)))),[0,50,95,100]))
print('depth corrections mm',np.percentile(1000*(a-a0)[:,2],[0,50,95,100]),np.percentile(1000*(b-b0)[:,2],[0,50,95,100]))
print('shaft extension in native px',np.percentile((uv(b)-uv(p))[:,:,1],[0,50,100]))
np.savez_compressed(P/'object.npz',frames=F,a=world(a),b=world(b),radius=np.full(n,radius),confidence=confidence,direct=np.ones(n,dtype=bool))
