"""Heuristic image support. Run with DATASET pointing at the original calibration directory.
No human marks, future targets, extra training sets, or network access. Offline smoothing.
"""
import sys,json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1];sys.path.insert(0,str(root))
import stereo as st
mag=st.mag
def nz(x):
    return np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
def fall(dist,s):
    return np.exp(-np.minimum((dist/s)**2,25))
def blocked(x,origin):
    # Test fingertip lines of sight against sampled bone capsules and the palm in both hands.
    v=x-origin
    f=np.arange(1,21).reshape(5,4)
    # 20 landmarks, 30 interior phalanx samples, and a 5 x 7 palm lattice per hand
    samples=[v[:,:,1:]]
    radii=[np.repeat([.0098,.0085,.0085,.008,.007],4)]
    owners=[np.repeat(np.arange(5),4)]
    for t in (1/3,2/3):
        samples.append(((1-t)*v[:,:,f[:,:3]]+t*v[:,:,f[:,1:]]).reshape(len(x),2,15,3))
        radii.append(np.repeat([.010,.009,.009,.0085,.0075],3))
        owners.append(np.repeat(np.arange(5),3))
    mcp=v[:,:,[5,9,13,17]]
    bones=np.stack([mcp[:,:,0],.5*(mcp[:,:,0]+mcp[:,:,1]),mcp[:,:,1],.5*(mcp[:,:,1]+mcp[:,:,2]),mcp[:,:,2],.5*(mcp[:,:,2]+mcp[:,:,3]),mcp[:,:,3]],2)
    for t in (.18,.36,.54,.72,.90):
        samples.append((1-t)*v[:,:,:1]+t*bones)
        radii.append(np.full(7,.0125))
        owners.append(np.full(7,-1))
    blockers=np.concatenate(samples,2).reshape(len(x),-1,3)
    radii=np.tile(np.concatenate(radii),2)
    owners=np.repeat([0,10],len(radii)//2)+np.tile(np.concatenate(owners),2)
    targets=v[:,:,1:].reshape(len(x),40,3)
    distance=mag(targets)
    rays=targets/np.maximum(distance[:,:,None],1e-7)
    depth=rays@blockers.transpose(0,2,1)
    lateral2=np.sum(blockers**2,axis=-1)[:,None,:]-depth**2
    own=np.repeat(np.r_[0:5,10:15],4)[:,None]==owners[None,:]
    palm=(owners%10==9)[None,:]&(np.arange(40)[:,None]%4==0)
    overlap=(depth<distance[:,:,None]-.012)&(depth>0)&~own&~palm
    risk=np.where(overlap,np.clip((1.4-lateral2/radii**2)/1.2,0,1),0).max(2)
    return np.concatenate([np.zeros((len(x),2,1)),risk.reshape(len(x),2,20)],axis=-1)
def calculate():
    d=dict(np.load(root/'interaction/pose-interaction.npz'));p=d['hands']
    n=len(p)
    X=(p-d['cam'][:,None,None])@d['R'][:,None]
    uv=np.stack([st.project(X,i) for i in (0,1)],1)
    finite=np.isfinite(p).all((2,3))
    assert np.array_equal(finite,d['status']>0)
    assert np.array_equal(np.flatnonzero(d['is_anchor']),np.arange(0,n,3))
    valid=np.all((uv>[3,3])&(uv<[765,477]),axis=-1)
    oc=np.stack([np.concatenate([blocked(X[i:i+96],eye) for i in range(0,n,96)]) for eye in (0,st.base)],1)
    det=np.load(root/'landmarks/detections.npz');q=det['conf'][...,2].copy();pts=det['points'].copy()
    # Redetection is available only during silhouette recovery. Keep its highest quality crop.
    retry=np.load(root/'tracking/redetect.npz')
    qr=retry['quality'].transpose(0,2,1,3);ip=np.indices(q.shape)
    take=qr.max(-1)>.15+q
    pts[take]=retry['points'][ip[0][take],ip[2][take],ip[1][take],qr.argmax(-1)[take]]
    q[take]=qr.max(-1)[take]
    q=np.clip(q,0,1)
    err=mag(pts-uv[::3])
    observed=np.all((pts>[3,3])&(pts<[765,477]),axis=-1)&(q[...,None]>.19)
    err[~observed]=np.nan
    # Errors at 768x480 per eye. Decrease support near the crop boundary and with disagreement.
    depth=mag(X[::3])
    tol=np.clip(4.1/np.maximum(depth,.18),6.,13.)
    match=nz(fall(err,tol[:,None])*q[...,None])*valid[::3]
    _,z,epi=st.triangulate(pts[:,0],pts[:,1])
    both=observed.all(1)
    stereo=nz(fall(epi,4.3)*fall(z-depth,.135))*both
    epi[~both]=np.nan
    # A single reliable camera can constrain the image, but it cannot earn strong status.
    weight=match*(1.-.82*oc[::3])
    anchor=.42*weight.max(1)+.58*np.sqrt(weight[:,0]*weight[:,1])*stereo
    support=np.zeros((n,2,21),np.float32)
    support[::3]=anchor
    flow=nz(d['flow_confidence'][...,:21])
    for k in (1,2):
        idx=np.arange(k,n-2,3)
        t=k/3
        interpolated=(1-t)*anchor[:-1]+t*anchor[1:]
        fc=flow[idx]*(1-.82*oc[idx])*valid[idx]
        track=.28*fc.max(1)+.72*fc.mean(1)
        support[idx]=interpolated*(.53+.47*track)
    support[~finite]=0
    support[~valid.any(1)]=0
    trust=(support[:,:,1:].reshape(n,2,5,4)@np.array([.07,.16,.27,.5])).astype(np.float32)
    strong=(trust>=.60)
    weak=(trust<=.25)
    assert np.isfinite(trust).all() and 0<=trust.min()<=trust.max()<=1
    np.savez_compressed(out/'support.npz',trust=trust,strong=strong,weak=weak,
         joint_trust=support,finite=finite,anchor=d['is_anchor'],occlusion=oc.astype('f'),
         inside=valid,anchor_error_px=err.astype('f'),anchor_epipolar_px=epi.astype('f'),
         anchor_detected=observed,anchor_weight=weight.astype('f'),anchor_retry=take)
    print('strong (left,right)',strong.sum(0),'strong at anchors',strong[::3].sum(0),'weak on finite',(weak&finite[...,None]).sum(0))
    for label,a,b in [('cup',1200,1250),('stick',1319,1396)]:
        print(label,np.median(trust[a:b],0).round(3),'occl',np.mean(oc[a:b,:,:,4::4],(0,1)).round(2))
    print('median by method',[(m,np.median(trust[d['method']==m]).round(3)) for m in range(7)])
if __name__=='__main__':calculate()

