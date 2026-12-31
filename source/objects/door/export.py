"""Box and compact vertical contact capsule for the switch-like fitting."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import *
d=dict(np.load(P/'fit.npz'))
g=d['g'];mid=d['front']
phi,wid,thick,h=g
axis=axes(phi)
A=np.broadcast_to(axis,(len(T),3,3)).copy()
half=np.tile(g[1:]/2,(len(T),1))
cen=mid+axis[:,1]*thick/2
rd=np.full(len(T),thick/2)
a=cen+axis[:,2]*(thick-h)/2
b=cen+axis[:,2]*(h-thick)/2
# Reliability combining temporal support, stereo seed residuals and visibility change.
valid=[0,1,2,4,5]
e=d['error'][:,:,valid]
support=d['lk'].mean((1,2))
res=np.interp(T,F,np.median(e,axis=(1,2)))
conf=.89*(.57+.43*support)*np.exp(-.5*(res/4.)**2)*np.where(T<d['change'],1,.72)
assert np.allclose(np.linalg.det(A),1.) and np.allclose(A@A.transpose(0,2,1),np.eye(3))
assert np.allclose(cen-A[:,:,1]*half[:,1,None],mid)
assert np.allclose(st.mag(a-b)+2*rd,h)
assert np.all(np.isfinite(cen)) and np.all((conf>0)&(conf<=1))
np.savez_compressed(P/'object.npz',frames=T,center=cen,axes=A,halfsize=half,a=a,b=b,radius=rd,confidence=conf)
# Compare to projecting a rigid stationary median center with the original camera path.
stat=uv(F,points(g,np.broadcast_to(np.median(mid,axis=0),(len(F),3))))
er=st.mag(stat-obs)[:,:,valid]
S={'frames':[int(T[0]),int(T[-1])],'n':len(T),'dimensions_mm':(g[1:]*1000).tolist(),
   'outward_normal':(-axis[:,1]).tolist(),'front_range_mm':(np.ptp(mid,axis=0)*1000).tolist(),
   'seed_reprojection_px_p50_p95_max':np.percentile(e,[50,95,100]).tolist(),
   'all_seed_reprojection_px_p50_p95_max':np.percentile(d['error'],[50,95,100]).tolist(),
   'epi_px_p50_p95_max':np.percentile(d['epi'][:,valid],[50,95,100]).tolist(),
   'static_reprojection_px_p50_p95_max':np.percentile(er,[50,95,100]).tolist(),
   'confidence_min_median_max':np.percentile(conf,[0,50,100]).tolist(),
   'first_dark':int(d['change'])}
print(S)
(P/'summary.json').write_text(json.dumps(S,indent=2)+'\n')
np.savetxt(P/'measurements.csv',np.c_[T,mid,support,conf],header='source_frame,front_x_m,front_y_m,front_z_m,flow_support,confidence',fmt=['%d']+['%.6f']*5,delimiter=',',comments='')
