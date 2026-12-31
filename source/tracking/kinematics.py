"""Preserve arm lengths, project into both eyes and align intact hand configurations."""
from pathlib import Path
import numpy as np,sys,os
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path[:0]=[str(ROOT),str(ROOT/'landmarks'),str(ROOT/'palms/qa')]
import stereo as st
from stereo import mag,unit,dot
palms=dict(np.load(ROOT/'palms/pose-palms.npz'));n=len(palms['J'])
def both(x):
    return np.stack([st.project(x,e) for e in (0,1)])
def parallel(a,b):
    a=unit(a);b=unit(b);axis=np.cross(a,b);ang=np.arctan2(mag(axis),dot(a,b))
    return Rot.from_rotvec(unit(axis)*ang[...,None]).as_matrix()
def arm(S,E,W,goal,rayorigin=None):
    L=mag(S-E);l=mag(E-W)
    if rayorigin is not None:
        z=unit(goal-rayorigin);h=S-rayorigin;u=dot(z,h)
        disc=(L+l-.0009)**2-dot(h,h)+u*u
        if disc>0 and u+np.sqrt(disc)>.19:
            goal=rayorigin+z*min(mag(goal-rayorigin),u+np.sqrt(disc))
    a=unit(goal-S);src=unit(W-S);dist=np.clip(mag(goal-S),max(.12,abs(L-l)+.002),L+l-.0005)
    t=(L*L-l*l+dist*dist)/(2*dist)
    perp=parallel(src,a)@unit((E-S)-src*dot(E-S,src))
    return S+t*a+np.sqrt(max(0,L*L-t*t))*perp,S+dist*a

def align(hand,origin,targets,weights,reg=13.,bound=.45):
    # Camera coordinates. Reorientation keeps the joint angles intact.
    wt=np.sqrt(weights)[:,:,None]
    def residual(x):
        mat=Rot.from_rotvec(x).as_matrix()
        return np.r_[((both(origin+hand@mat.T)-targets)*wt).ravel(),reg*x]
    opt=least_squares(residual,np.zeros(3),method='lm',max_nfev=9,ftol=.00006)
    return Rot.from_rotvec(opt.x*min(1,bound/max(1e-8,mag(opt.x)))).as_matrix()
def update(d,i,s,wrist,local,source,rotation):
    k=8+4*s
    h=wrist+local@rotation.T
    d['hands'][i,s]=h;d['J'][i,k+1]=h[[5,9,13,17]].mean(0)
    d['axes'][i,s]=rotation@palms['axes'][source,s]
    for name in ['angles','thumb_cmc']:d[name][i,s]=palms[name][source,s]
    d['template'][i,s]=source
def fresh():
    d={k:v.copy() for k,v in palms.items() if k not in ('cuff_rad','crosshand_rot')}
    d['source_status']=d['status'].copy()
    d['method']=np.where(d['status']>0,1,0).astype(np.uint8)
    d['wrist_method']=np.zeros((n,2),np.uint8)
    d['template']=np.where(d['status']>0,np.arange(n)[:,None],-1)
    return d
def guard(d,ids=None):
    import geometry
    if ids is None:ids=np.arange(n)
    bad=[]
    for i in ids:
        parts=geometry.get(d['J'][i],d['yaw'][i],d['hands'][i])
        hits=list(geometry.hits(parts))
        if hits:bad.append((int(i),[(str(t[0]),t[1],t[2]) for t in hits]))
    return bad
