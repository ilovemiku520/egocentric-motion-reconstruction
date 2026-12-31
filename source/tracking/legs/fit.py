"""Stationary-foot correction with temporal feature consensus and two-bone IK."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from observations import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
def anchors(records):
    for seg in segments:
        for s in range(2):
            r=records[(records[:,1]==s)&np.isin(records[:,0],seg)]
            if len(r)<8:continue
            # Keep the highest-voting mode in ground coordinates. Never pool separated heel/forefoot modes.
            a=r[:,6:8];d=cdist(a,a);e=np.exp(-(d/.035)**2)*r[:,9][None,:]
            t=r[:,0].astype(int);ids,rev=np.unique(t,return_inverse=True)
            # One vote per distinct time even if multiple thresholds hit.
            weights=np.zeros((len(r),len(ids)))
            np.maximum.at(weights.T,rev,e.T)
            scores=weights.sum(1);peak=scores.argmax()
            support=r[(d[peak]<.041)&(r[:,9]>.18)]
            if len(support)==0:continue
            hits=np.array([g[np.argmax(g[:,9])] for stamp in np.unique(support[:,0]) for g in [support[support[:,0]==stamp]]])
            counts=len(hits);wid=np.ptp(hits[:,0])
            if counts<9 or scores[peak]<6.0 or counts<.16*len(seg) or wid<.45*len(seg):continue
            center=np.average(hits[:,6:8],axis=0,weights=hits[:,9])
            # A rigid foot point is accepted only if there is no strong competing movement of similar appearance.
            conflict=(d[peak]>.08)&(r[:,9]>.65)&(r[:,15]>.11)
            if (r[:,9]*conflict).sum()>.65*scores[peak]:continue
            baseline=J[seg,17+s*4,:2]
            error=mag(baseline-center)
            # Preserve already consistent quiet feet rather than smoothing each detection twice.
            if np.percentile(error,85)<.04 or np.percentile(error,90)>.215:continue
            yield s,seg,hits,center
def ik(base,target,angle=0.):
    hip,knee,ankle,toe=base.transpose(1,0,2)
    a=ankle+(target-toe)
    axis=unit(a-hip);length=mag(a-hip)
    assert length.max()<.895 and length.min()>.05
    dist=(.45**2-.445**2+length**2)/(2*length)
    mid=hip+axis*dist[:,None]
    radius=np.sqrt(np.maximum(0,.45**2-dist**2))
    pole=unit(knee-mid-axis*dot(knee-mid,axis)[:,None])
    u=np.asarray(angle)
    k=mid+radius[:,None]*(pole*np.cos(u)[...,None]+np.cross(axis,pole)*np.sin(u)[...,None])
    return np.stack((hip,k,a,target),1)
def targets(s,t,g,center):
    toe=J[t,17+s*4].copy()
    # Permit slight calibrated camera drift while rejecting the rear patch.
    dist=np.abs(t[:,None]-g[None,:,0])
    w=np.exp(-.5*(dist/9.)**2)*g[None,:,9]
    loc=(w@g[:,6:8]+center*8)/(w.sum(1,keepdims=True)+8)
    fade=np.minimum(t-t[0]+1,t[-1]-t+1)
    strength=(.5-.5*np.cos(np.pi*np.minimum(fade/11.,1.)))*np.clip((36-dist.min(1))/12.,0,1)
    toe[:,:2]+=(loc-toe[:,:2])*strength[:,None]
    return toe
def proposal():
    r=np.load(P/'candidates.npy',allow_pickle=False)
    result=J.copy();info=[]
    for s,t,g,c in anchors(r):
        target=targets(s,t,g,c);k=14+4*s
        leg=ik(J[t,k:k+4],target)
        result[t,k:k+4]=leg
        info.append(dict(side='LR'[s],from_frame=int(t[0]),to_frame=int(t[-1]),support=len(g),center=c.tolist(),
                 samples=g[:,0].astype(int).tolist(),peak_shift_mm=np.round(1000*mag(leg-J[t,k:k+4]).max(0),3).tolist()))
    return result,info
if __name__=='__main__':
    out,info=proposal()
    print(info)
    np.savez_compressed(P/'proposal.npz',J=out)
    (P/'support.json').write_text(json.dumps(info,indent=2)+'\n')

