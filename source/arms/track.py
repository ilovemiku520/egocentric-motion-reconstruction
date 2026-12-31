"""Recording-specific 2D forearm measurements. All coordinates in per-view resized pixels."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[n]='1'
from pathlib import Path
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
os.chdir(Path(__file__).resolve().parent)
def read(i):
    src=cv.imread('../frames/%04d.jpg'%i)
    assert src.shape==(480,1536,3)
    return src[:,768:],src[:,:768]

def skin(img):
    a=cv.GaussianBlur(img,(5,5),1.0)
    ycc=cv.cvtColor(a,cv.COLOR_BGR2YCrCb)
    mask=cv.inRange(ycc,(12,132,88),(255,166,126))
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    return cv.morphologyEx(mask,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))

def short_arm(mask,d,side):
    uv=np.zeros((2,2),dtype=np.float32)
    score=np.zeros(2,dtype=np.float32)
    _,q,_,(x,y)=cv.minMaxLoc(np.minimum(d,21)*priors[side])
    if q<3.9: return uv,score
    blob=mask.copy()
    n,_,_,(x0,y0,w,h)=cv.floodFill(blob,None,(x,y),127)
    if n<290 or n>4400 or h>133 or h<30 or w>103 or w<11 or w>1.9*h: return uv,score
    yy,xx=np.nonzero(blob[y0:y0+h,x0:x0+w]==127)
    # Descending principal axis from the cuff toward the hand.
    p=np.stack([xx+x0+X0,yy+y0+Y0],1).astype(np.float32)
    mean,axes=cv.PCACompute(p,mean=None)
    axis=axes[0] if axes[0,1]<0 else -axes[0]
    if axis[1]>-.4: return uv,score
    proj=p@axis
    l=proj.max()-proj.min()
    if l<36 or n/l<9 or n/l>43: return uv,score
    proximal=proj.min()+5
    distal=proj.max()-min(29,.37*l)
    uv[0]=p[np.abs(proj-proximal)<4].mean(0)
    uv[1]=p[np.abs(proj-distal)<5].mean(0)
    score[:]=min(.56,.066*(q-2.8))*np.clip(l/62,.4,1)
    if y0+h>=407:
        score[0]=0
    return uv,score
# Crop common to the two views. Band chosen for visible arms in this recording.
X0,Y0=144,72
angles=np.deg2rad(np.arange(-72,105,2)).astype(np.float32)
r=np.arange(4,264,4,dtype=np.float32)[:,None]
grid=np.stack((np.sin(angles)*r,-np.cos(angles)*r),2)
arcs=np.stack((np.sin(angles),-np.cos(angles)),1)
xx,yy=np.meshgrid(np.arange(520,dtype=np.float32)+X0,np.arange(408,dtype=np.float32)+Y0)
priors=[]
for side,xc in enumerate([300,490]):
    priors.append(np.exp(-.5*(((xx-xc)/59)**2+((yy-426)/55)**2))*(yy>317)*(xx>210)*(xx<597)*((xx<379) if side==0 else (xx>408)))
def trace(mask,d,side):
    score=np.zeros(2,np.float32)
    uv=np.zeros((2,2),np.float32)
    # Choose a broad proximal seed within the likely elbow band.
    peak=np.minimum(d,21)*priors[side]
    _,q,_,(x,y)=cv.minMaxLoc(peak)
    if q<3.3: return uv,score
    seed=np.array([x,y],dtype='f')
    radius=d[y,x]
    rp=cv.remap(d,grid+seed, None, cv.INTER_LINEAR)
    if side==1:
        rp=rp[:,::-1].copy()
    # Prefer lines with a sustained section of solid skin support.
    den=np.clip(rp/12,0,1)
    axis=(den[:18].sum(0)+.35*den[18:30].sum(0))-(np.maximum(0,np.abs(angles-.30)-.45)*1.9)
    if side==1:
        axis=(den[:18].sum(0)+.35*den[18:30].sum(0))-(np.maximum(0,np.abs(-angles[::-1]-.30)-.45)*1.9)
    k=int(axis.argmax())
    if axis[k]<3: return uv,score
    if side==1:
        k=len(angles)-1-k
        rp=rp[:,::-1]
    angles_cost=((angles[None,:]-angles[k])*r)
    cost=rp-np.minimum(60,(angles_cost/21)**2*2)
    idx=cost.argmax(1)
    vals=rp[np.arange(len(idx)),idx]
    # Stop at first break in support or a change in direction at contact.
    valid=(vals>=2.7)&(np.abs(angles_cost[np.arange(len(idx)),idx])<47)
    stop=np.flatnonzero((~valid[:-1]) & (~valid[1:]))
    end=int(stop[0]) if stop.size else len(idx)
    if end<4: return uv,score
    line=seed+grid[np.arange(end),idx[:end]]
    # Find the proximal edge of the bare arm, near the elbow on this subject.
    tangent=arcs[k]
    neg=cv.remap(d,seed-r[:22,:,None]*tangent,None,cv.INTER_LINEAR).ravel()
    out=np.flatnonzero(neg<=1)
    tail=4*((int(out[0])+.5) if len(out) else len(neg))
    length=tail+4*end
    elbow=seed-min(tail-2,66)*tangent
    if length<31 or q<4: return uv,score
    # Use wrist minima on the distance-to-contour profile supported by widening in the palm.
    local=np.arange(end)
    width=vals[:end]
    hand=np.clip(0.30*length,24,48)
    offsets=4*(end-local-1)
    future=width[np.minimum(end-1,local[:,None]+np.array([3,5,7]))].max(1)
    costw=((offsets-hand)/13)**2 + 0.26*(width-future)
    w=int(costw.argmin())
    wrist=line[max(0,w-1):w+2].mean(0)
    if np.linalg.norm(wrist-elbow)<17:return uv,score
    conf=np.clip((q-3)/10,0.15,1)*np.clip((length-15)/60,.2,1)
    if radius>29 or max(width)>32: conf*=.35
    if length>260 or length<50:conf*=.4
    if np.mean(width)<7: conf*=.45
    uv[0]=elbow+(X0,Y0)
    uv[1]=wrist+(X0,Y0)
    if 325<=uv[0,1]<478 and tail<78:
        score[0]=.78*conf
    if uv[1,1]<475 and length>=37:
        score[1]=.88*conf
    return uv,score

def observe(img):
    mask=skin(img[Y0:,X0:664])
    d=cv.distanceTransform(cv.copyMakeBorder(mask,0,1,0,0,cv.BORDER_CONSTANT,value=0),cv.DIST_L2,3)[:-1]
    res=[]
    for s in range(2):
        co,q=trace(mask,d,s)
        if q[1]<.18:
            alt,aq=short_arm(mask,d,s)
            if aq[1]>q[1]:
                co,q=alt,aq
        res.append((co,q))
    return res
def measure(indices):
    uv=np.zeros((len(indices),2,2,2,2),np.float32)
    score=np.zeros(uv.shape[:-1],np.float32)
    for j,i in enumerate(indices):
        for v,img in enumerate(read(i)):
            for a,(co,q) in enumerate(observe(img)):
                uv[j,v,a]=co
                score[j,v,a]=q
    return uv,score
def filter_tracks(uv,score):
    from scipy.ndimage import gaussian_filter1d
    import warnings
    uv=uv.copy()
    score=score.copy()
    # Keep true missing entries masked even after smoothing.
    score[~np.isfinite(uv).all(-1)]=0
    score[(uv[...,0]<140)|(uv[...,0]>660)|(uv[...,1]<100)|(uv[...,1]>479)]=0
    score[score<.075]=0
    # Median residual excludes isolated excursions but allows rapid movement.
    flags=(score>0)
    tmp=np.pad(np.where(flags[...,None],uv,np.nan),((2,2),(0,0),(0,0),(0,0),(0,0)),constant_values=np.nan)
    window=np.stack([tmp[k:k+len(uv)] for k in range(5)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med=np.nanmedian(window,axis=0)
    count=np.isfinite(window[...,0]).sum(0)
    err=np.linalg.norm(uv-med,axis=-1)
    score[(count<2)|(err>[34,49])]=0
    score[err>[18,32]]*=.4
    # Loose image-domain consistency gate. Raw fisheye mappings have
    # nonzero vertical offsets. Calibration is handled separately downstream.
    dxy=uv[:,0]-uv[:,1]
    dxy[...,1]-=6-.053*(uv[:,0,...,0]-390)
    disparity=np.linalg.norm(dxy,axis=-1)
    both=(score[:,0]>0)&(score[:,1]>0)
    for v in range(2):
        score[:,v][both&(disparity>[17,23])]=0
        score[:,v][both&(disparity>[10,14])]*=.55
    # Symmetric weights on both views wherever available, avoiding
    # disparity changes due to different smoothing support.
    both=(score[:,0]>0)&(score[:,1]>0)
    score[:,0][~both]*=.58
    score[:,1][~both]*=.58
    def filt(x):return gaussian_filter1d(x,sigma=.78,axis=0,mode='nearest',truncate=2.6)
    weight=np.minimum(score[:,0],score[:,1])
    for v in range(2):
        single=score[:,v,...,None]
        for w,keep in [(single,~both),(weight[...,None],both)]:
            z=filt(w*uv[:,v])/np.maximum(filt(w),1e-6)
            uv[:,v][keep]=z[keep]
    uv[score<=0]=0
    return uv,score

def save_tracks(uv,score):
    uv,score=filter_tracks(uv,score)
    assert uv.shape==(1503,2,2,2,2) and score.shape==uv.shape[:-1]
    assert (0<=score).all() and (score<=1).all()
    assert np.isfinite(uv).all() and (uv[score==0]==0).all()
    assert (uv[...,0]<768).all() and (uv[...,1]<480).all()
    np.savez('arms.npz',uv=uv,score=score)
    return uv,score

if __name__=='__main__':
    uv,score=measure(range(1503))
    uv,score=save_tracks(uv,score)
    print('Paired observations by arm and joint', ((score[:,0]>0)&(score[:,1]>0)).sum(0))

