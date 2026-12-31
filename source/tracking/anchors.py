"""Correct supported anchors using both camera detections, explicit reach and bidirectional tracking."""
from kinematics import *
from scipy.ndimage import gaussian_filter1d
def supported(d):
    v=palms; r=v['R']; c=v['cam']; j=v['J'];h=v['hands'];status=v['status']
    det=np.load(ROOT/'landmarks/detections.npz');q=det['conf'][...,2];pts=det['points']
    a=np.load(P/'tracks.npz');f=a['f'];b=a['b'];seed=a['seed']
    w=(j[:,[8,12]]-c[:,None])@r
    x,depth,epi=st.triangulate(pts[:,0,:,0],pts[:,1,:,0])
    viable=(status>0)&(q.min(1)>.63)&(epi<4.3)&(abs(depth-mag(w))<.14)
    err=mag(pts[:,0,:,0]-seed[:,0,:,0])
    gain=np.clip((err-2.2)/5.8,0,1)*viable
    # Correct a sustained wrist bias, but exclude tiny fluctuations and isolated outliers.
    adjust=(pts[:,0,:,0]-seed[:,0,:,0])*gain[...,None]
    smooth=gaussian_filter1d(adjust,.86,axis=0)
    factor=np.clip(mag(smooth)*.25,0,1)
    dy=(.69*adjust+.31*smooth)*factor[...,None]
    gap=(status==1)&viable
    dy[gap]=.78*adjust[gap]
    corrections=[]
    for side in [0,1]:
        carry=0
        for i in np.flatnonzero(status[:,side]>0):
            k=8+4*side;S,E,W=j[i,k-2:k+1]; ww=W.copy();z=r[i];cam=c[i]
            uv=seed[i,:,side,:21]; anchor=uv[0,0]
            u=pts[i,:,side].astype(float);rx=mag(dy[i,side])
            if rx>.15 and viable[i,side]:
                desired=anchor+dy[i,side]
                dist=mag(w[i,side])+.18*np.clip(depth[i,side]-mag(w[i,side]),-.06,.06)*min(rx/8,1)
                g=cam+(st.ray(desired)*dist)@z.T
                e,ww=arm(S,E,W,g,cam)
                if mag(ww-W)>.11 or mag(e-E)>.098:ww=W;rx=0.
                else:
                    d['J'][i,k-1:k+1]=[e,ww];d['wrist_method'][i,side]=1
            else:rx=0.
            wt=np.tile(np.array([0.]+[.12,.2,.38,1.]*5),(2,1));o=(ww-cam)@z
            # Resolve orientation jumps only with agreement of the two tracked thumb patches.
            prev=i-1; valid=i>0 and status[prev,side]>0
            src=i; bridge=False
            if not valid:carry=0
            else:
                prevaxis=v['axes'][prev,side,:,2];axis=v['axes'][i,side,:,2]
                flow=f[prev,:,-1,side,:21]
                change=flow[:,4,:2]-uv[:,4]
                high=(flow[:,4,2]>.65).all() and mag(change).min()>11 and mag(change[0]-change[1])<5.
                rotate=dot(prevaxis,axis)<.81 and q[i,:,side].min()<.92
                if high and rotate and status[i,side]>=2 and not carry:
                    carry=4
                if carry and q[i,:,side].min()>.93:carry=0
                if carry:
                    src=int(d['template'][prev,side])
                    ph=(d['hands'][prev,side]-d['hands'][prev,side,0])@r[prev]
                    prior=both(o+ph)
                    # Transfer trustworthy patch velocities locally. Do not follow a detector identity flip.
                    target=prior.copy()
                    for e in (0,1):
                        last=(d['hands'][prev,side]-c[prev])@r[prev]
                        prevuv=st.project(last,e)
                        start=seed[prev,e,side,:21]
                        dif=flow[e,:,:2]-start;good=flow[e,:,2]>.55
                        if not good.any():continue
                        dist=mag(prevuv[:,None]-start[None,good])
                        weights=np.exp(-dist**2/100)*flow[e,good,2][None]
                        lifted=(weights@dif[good])/np.maximum(1e-6,weights.sum(1,keepdims=True))
                        okay=(weights.sum(1)>.18)&(mag(lifted)<45)
                        target[e,okay]=prevuv[okay]+lifted[okay]
                    wt[:,4]=9.
                    if mag(prior[:,4]-uv[:,4]).max()>32 or mag(prior[:,8]-uv[:,8]).max()>32:
                        carry=0;src=i
                    else:
                        mat=align(ph,o,target,wt,reg=12.,bound=.36)
                        rot=z@mat@r[prev].T@d['axes'][prev,side]@v['axes'][src,side].T
                        local=h[src,side]-h[src,side,:1]
                        update(d,i,side,ww,local,src,rot)
                        d['method'][i,side]=3
                        carry-=1;bridge=True
            if bridge:continue
            if not rx and not gap[i,side]:continue
            target=.87*u+.13*uv
            src=i
            if gap[i,side] and valid and q[i,:,side].min()>.8:
                # Compare intact previous, current and following shapes instead of trusting a filled frame.
                candidate=[]
                for m in [prev,i,i+1]:
                    if m>=n or status[m,side]==0:continue
                    local=h[m,side]-h[m,side,:1];ph=local@r[m]
                    mat=align(ph,o,target,wt,reg=8.,bound=.56)
                    residual=mag(both(o+ph@mat.T)-target)
                    lost=(np.minimum(20,residual)**2*wt).sum()
                    candidate.append((lost,m,mat))
                _,src,mat=min(candidate,key=lambda x:x[0]);d['method'][i,side]=4
            else:
                local=h[i,side]-h[i,side,:1];ph=local@z
                mat=align(ph,o,target,wt,reg=14.,bound=min(.44,.035*rx))
                d['method'][i,side]=2
            local=h[src,side]-h[src,side,:1]
            update(d,i,side,ww,local,src,z@mat@r[src].T)
    print('methods',np.unique(d['method'],return_counts=True),'transport',np.argwhere(d['method']==3).tolist())
if __name__=='__main__':
    d=fresh();supported(d)
    np.savez(P/'supported.npz',**d)
