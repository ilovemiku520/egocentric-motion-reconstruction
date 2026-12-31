"""Recover visible wrist and approximate hand centres in palms gaps via calibrated stereo."""
from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import cv2 as cv,numpy as np
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from stereo import ray,project,triangulate,mag,unit,dot,matchpair
h=np.load(ROOT/'palms/pose-palms.npz')
J,R,cam,status=h['J'],h['R'],h['cam'],h['status']
local=(J-cam[:,None])@R
uv=np.stack([project(local,v) for v in range(2)],1)
def frame(i):
    src=cv.imread(str(ROOT/'frames'/f'{i:04d}.jpg'))
    return src[:,768:],src[:,:768]
def mask(img):
    a=cv.GaussianBlur(img,(5,5),1.)
    ycc=cv.cvtColor(a,cv.COLOR_BGR2YCrCb)
    m=cv.inRange(ycc,(12,132,88),(255,166,126))
    m=cv.morphologyEx(m,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    return cv.morphologyEx(m,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
def candidates(img):
    n,id,stats,c=cv.connectedComponentsWithStats(mask(img))
    rows=[]
    for k in range(1,n):
        x,y,w,z,area=stats[k]
        if not(670<area<11200 and 46<z<285 and 13<w<211 and w<1.55*z and y+z>315 and 195<c[k,0]<595):continue
        pts=np.column_stack(np.nonzero(id[y:y+z,x:x+w]==k))[:,::-1]+[x,y]
        centre,axes=cv.PCACompute(pts.astype('f'),mean=None)
        axis=axes[0].astype(float)
        if axis[1]<0:axis=-axis
        if axis[1]<.42:continue
        perp=np.array([axis[1],-axis[0]])
        d=pts@axis
        low,high=np.percentile(d,[.30,99.7])
        length=high-low
        if length<55 or length>286 or not 12<area/length<43: continue
        t=d-low
        b=pts@perp
        bins=np.clip(np.round(t).astype(int),0,round(length))
        width=np.convolve(np.bincount(bins),np.ones(9)/9,mode='same')
        # Compare the distal pad, its narrowing at the wrist, and the forearm.
        # Suppress spurious splits and overly broad components.
        L=len(width)
        if width.max()>62 or np.percentile(width[7:-7],9)<7:continue
        palm_zone=np.arange(int(.09*L),int(.24*L)+1)
        palm_i=int(palm_zone[np.argmax(width[palm_zone])])
        chosen=np.arange(int(.214*L),int(.403*L)+1)
        mid=int(chosen[np.argmin(width[chosen]+9*((chosen/L-.29)/.113)**2)])
        pad=width[palm_i];wrist_width=width[mid]
        if not (13<=pad<52 and 9<wrist_width<43):continue
        # Use a band centre. Avoid tracing any single extended fingertip.
        def point(t0):
            sel=np.abs(t-t0)<=max(.047*length,4)
            return (low+t0)*axis+np.median(b[sel])*perp
        # The hand-to-wrist transition can precede the static width minimum.
        # Look for the taper between the distal bulb and narrow wrist band.
        # Reduce the correction on foreshortened or nearly cylindrical arms.
        tol=int(np.clip(round(.20*pad),3,7))
        knots=np.arange(max(tol,palm_i),mid+1)
        if len(knots):
            fall=np.maximum(width[knots-tol]-width[knots+tol],0)
            if fall.sum()>.1:
                edge=np.average(knots,weights=fall**2)
                factor=np.clip((length/wrist_width-4.)/2.5,0,1)*np.clip((pad/wrist_width-1.05)*3.,0,1)
                mid=mid-factor*min(mid-edge,.46*wrist_width)
        wrist=point(mid)
        palm=point(.49*mid)
        end=point(.85*length)
        if mag(wrist-palm)<7 or mag(wrist-palm)>50:continue
        if pad<.72*wrist_width or mag(end-wrist)<24:continue
        line_err=np.abs(b-np.interp(t,[0,mid,.85*length,length],[palm@perp,wrist@perp,end@perp,end@perp]))
        if np.percentile(line_err,94)>24:continue
        obs=np.stack((wrist,palm,end))
        rows.append((obs,axis,length,wrist_width,pad,pts))
    return rows
def sidepick(i,s,pairs):
    idx=8+4*s
    picks=[]
    for eye in [0,1]:
        w0=uv[i,eye,idx]
        peer=uv[i,eye,12-4*s]
        best=1e5;p=None
        for cand in pairs[eye]:
            (wrist,palm,end),axis,L,ww,pad,pts=cand
            delta=mag(w0-wrist)
            if delta>88 or delta+10>mag(wrist-peer):continue
            if (end[0]-390)*(s*2-1)<9:continue
            d=delta+.15*mag(end-uv[i,eye,idx-1])-.13*L
            if d<best:best=d;p=cand
        if p is None:return
        picks.append(p)
    (obs,axis,L,ww,pad,pts),(other,axis1,L1,ww1,pad1,_) = picks
    if abs(L1-L)>max(.29*L,27) or dot(axis1,axis)<.9 or abs(pad-pad1)>14:return
    prior=mag(local[i,idx])
    initial=project(ray(obs)*prior,1)
    if mag(initial-other).max()>27:return
    return obs,other,axis,L,ww,pad,pts,prior
def fit(i,s,args,gray):
    obs,other,axis,L,ww,pad,pts,prior=args
    # Track points on the actual hand. Use multiple texture correspondences near
    # the projected distal and proximal bands for independent stereo support.
    dist=(pts-obs[0])@axis
    pts=pts[dist<.34*L]
    pts=pts[(pts[:,0]%4==0)&(pts[:,1]%4==0)].astype('f')
    if len(pts)<19:return
    xyz,ok,err,v=matchpair(*gray,pts,project(ray(pts)*prior,1),13,1)
    depth=mag(xyz)
    ok &= (depth>.265)&(depth<1.22)&(np.abs(depth-prior)<.335)
    if ok.sum()<10:return
    a=(pts[ok]-obs[0])@axis
    z=depth[ok]
    # Fit the local change in radial distance across patches on this arm.
    med=np.median(z)
    A=np.column_stack((np.ones(len(a)),a))
    b=np.array([med,0.])
    for scale in (.075,.047,.031,.025):
        weight=1/(1+((z-A@b)/scale)**2)
        b=np.linalg.solve(A.T@(weight[:,None]*A)+np.diag([0.,500.]),A.T@(weight*z))
        b[1]=np.clip(b[1],-.005,.003)
    selected=np.abs(z-A@b)<.047
    rw,rd=np.abs(a)<.10*L,a<-.08*L
    if (selected.mean()<.51 or selected.sum()<10 or (selected&rw).sum()<2 or (selected&rd).sum()<5):return
    # Texture is on the visible surface. Offset toward joint centres.
    r=b[0]+.020
    tip_r=r+((obs[1]-obs[0])@axis)*b[1]
    d=np.array([r,tip_r])
    if min(d)<.32 or max(d)>1.20 or abs(r-prior)>.294:return
    model=ray(obs[:2])*d[:,None]
    reproj=project(model,1)
    delta=other[:2]-reproj
    # Allow left/right slices at slightly different locations along the same limb.
    if mag(delta).max()>max(13,.104*L) or np.abs((delta@axis)-np.mean(delta@axis)).max()>6:return
    if np.abs(delta@np.array([-axis[1],axis[0]])).max()>8:return
    # Blend the independently identified silhouettes at fixed stereo range.
    uw=obs[:2]+.40*delta
    model=ray(uw)*d[:,None]
    if not .026<mag(model[0]-model[1])<.105:return
    reach=mag(model[0]-local[i,6+4*s])
    if reach>.675 or reach<.22:return
    if mag(uw[0]-uv[i,0,8+4*s])>68:return
    if mag(model[0]-local[i,8+4*s])>.245:return
    q=(.55+.45*min(1,len(a)/55))*np.sqrt(selected.mean())*np.exp(-.5*(mag(delta).mean()/10)**2)
    world=model@R[i].T+cam[i]
    return world,float(q),np.array([L,ww,pad,r,b[1],selected.sum(),selected.mean(),mag(delta).mean(),reach])
def run():
    raw=np.full((len(J),2,2,3),np.nan)
    score=np.zeros((len(J),2))
    aux=np.full((len(J),2,9),np.nan)
    for i in np.nonzero((status==0).any(1))[0]:
        im=frame(i)
        pairs=[candidates(pic) for pic in im]
        gray=None
        for s in np.nonzero(status[i]==0)[0]:
            args=sidepick(i,s,pairs)
            if args is None:continue
            if gray is None:gray=[cv.cvtColor(pic,cv.COLOR_BGR2GRAY) for pic in im]
            f=fit(i,s,args,gray)
            if f is None:continue
            raw[i,s],score[i,s],aux[i,s]=f
    np.savez(HERE/'measurements2.npz',raw=raw,score=score,aux=aux)
    return raw,score,aux
def refine(raw,score,aux):
    out=np.full_like(raw,np.nan)
    for i,s in np.argwhere(score>.38):
        ids=np.arange(max(0,i-2),min(len(raw),i+3))
        ids=ids[score[ids,s]>.38]
        dt=ids-i
        deltas=raw[ids,s,0]-raw[i,s,0]
        inlier=mag(deltas)<.04+.149*abs(dt)
        if inlier.sum()<3 or not np.any(inlier&(abs(dt)==1)):continue
        ids=ids[inlier];dt=ids-i
        wt=score[ids,s]*np.exp(-.5*(dt/.85)**2)
        A=np.column_stack((np.ones(len(dt)),dt))
        model=np.linalg.solve(A.T@(wt[:,None]*A),A.T@(wt[:,None]*raw[ids,s].reshape(-1,6)))
        if mag(model[0,:3]-raw[i,s,0])>.053:continue
        out[i,s]=model[0].reshape(2,3)
    score=np.where(np.isfinite(out[:,:,0,0]),score,0.)
    print('accepted L/R',np.sum(score>0,axis=0))
    assert not np.any((score>0)&(status>0))
    np.savez(HERE/'result2.npz',wrist=out[:,:,0],palm=out[:,:,1],score=score,aux=aux)
if __name__=="__main__":
    if '--cached' in sys.argv:
        v=np.load(HERE/'measurements2.npz')
        raw,score,aux=[v[key] for key in ('raw','score','aux')]
    else:raw,score,aux=run()
    refine(raw,score,aux)

