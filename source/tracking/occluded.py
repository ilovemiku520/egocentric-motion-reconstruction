"""Suppress a transient elbow-pole excursion only on completely untracked arms.
Do not extrapolate this filter to a visible wrist, a toe, or an elbow-knee branch change."""
from kinematics import *
from scipy.ndimage import gaussian_filter1d,binary_dilation
d=dict(np.load(P/'pose-tracking-path.npz'));j=d['J']
applied=np.zeros_like(d['status'],dtype=bool)
for s in (0,1):
    k=8+4*s
    # Use yaw-relative coordinates to keep turning motion separate from elbow configuration.
    frame=Rot.from_euler('z',d['yaw']).as_matrix()
    S=j[:,k-2];arm0=(j[:,k-1:k+2]-S[:,None])@frame
    speed=mag(np.diff(arm0[:,0],axis=0))
    missing=(d['status'][:,s]==0)&(d['wrist_method'][:,s]==0)
    mask=binary_dilation(np.r_[False,speed>.076],iterations=5)&missing
    where=np.flatnonzero(mask)
    for ids in np.split(where,np.where(np.diff(where)>1)[0]+1):
        if len(ids)<7 or ids[0]<1 or ids[-1]+1>=len(j):continue
        a=ids[0]-1;b=ids[-1]+1
        if not (missing[a] and missing[b]):continue
        old=j[ids,k-1:k+2].copy()
        start=arm0[a];end=arm0[b]
        # Test a bypass only on brief out-and-back excursions. Limit distortion of held endpoints.
        if mag(start[0]-end[0])>.20 or mag(start[1]-end[1])>.18:continue
        before=mag(np.diff(j[a:b+1,k-1:k+1],axis=0)).max()
        for mix in (1.,.8,.6):
            for i in ids:
                t=(i-a)/(b-a);g=start*(1-t)+end*t
                w=S[i]+((1-mix)*arm0[i,1]+mix*g[1])@frame[i].T
                el,wr=arm(S[i],S[i]+start[0]@frame[i].T,S[i]+start[1]@frame[i].T,w)
                # Preserve both bone lengths while steering the bend toward the interpolated pole.
                axis=unit(wr-S[i]);want=g[0]@frame[i].T
                radius=el-S[i];along=dot(axis,radius)
                el=S[i]+along*axis+mag(radius-along*axis)*unit(want-axis*dot(want,axis))
                j[i,k-1:k+2]=[el,wr,wr+mag(arm0[i,2]-arm0[i,1])*unit((g[2]-g[1])@frame[i].T)]
            after=mag(np.diff(j[a:b+1,k-1:k+1],axis=0)).max()
            if after<.72*before and not guard(d,ids):
                applied[ids,s]=True
                print('accepted',s,a,b,mix,before,after);break
            j[ids,k-1:k+2]=old
        else:print('rejected',s,a,b)
d['pole_corrected']=applied
print('changed untracked',applied.sum())
assert not (applied&(d['status']!=0)).any()
np.savez_compressed(P/'pose-tracking-30hz.npz',**d)
