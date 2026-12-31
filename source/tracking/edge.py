"""Stereo near-border detection for backlit, downward arms with a truncated silhouette.
No fingertip evidence is inferred from this wrist-localization stage."""
from kinematics import *
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
cv.setNumThreads(1)
def cand(im,side):
    x0=405 if side else 170
    cut=im[330:,x0:x0+188]
    hi=(cut.min(axis=2)>201)
    if hi.sum()<80:return []
    b,g,r=cv.GaussianBlur(cut,(3,3),.6).astype(float).transpose(2,0,1)
    warm=(r>b*1.03)&(r>=g*.98)&(g>b*.9)&(r<226)
    q=cv.morphologyEx(warm.astype('u1'),cv.MORPH_CLOSE,np.ones((5,5),'u1'))
    count,idx,stats,cent=cv.connectedComponentsWithStats(q)
    out=[]
    for k in range(1,count):
        x,y,w,h,area=stats[k];cx,cy=cent[k]
        if not(70<area<1100 and 7<w<42 and 9<h<62 and y>13 and y+h>=80 and 0<x<187-w):continue
        if hi[max(y-10,0):y+h+26,max(x-18,0):x+w+18].sum()<65:continue
        # A dark arm silhouette must continue below the warm hand.
        yy=int(min(146,y+.77*h))
        xs=np.flatnonzero(g[yy:yy+4].mean(0)<88)
        if not len(xs):continue
        run=min(np.split(xs,np.where(np.diff(xs)>1)[0]+1),key=lambda a:np.min(abs(a-cx)))
        if np.min(abs(run-cx))>14 or len(run)<6 or len(run)>69:continue
        dark=run.mean()
        if abs(dark-cx)>23:continue
        if np.median(g[idx==k])>158:continue
        wrist=np.array([.58*dark+.42*cx+x0, yy+330])
        out.append((wrist,np.array([x0+cx,330+y+.2*h]),area))
    return out
def detect(d):
    out=np.full((n,2,3),np.nan)
    for i in range(n):
        if not (d['status'][i*3]==0).any():continue
        im=cv.imread(str(ROOT/'frames'/f'{i:04d}.jpg'))
        for s in np.flatnonzero(d['status'][i*3]==0):
            k=s*4+8;z=d['R'][3*i];c=d['cam'][3*i];S,E,W=d['J'][i*3,k-2:k+1]
            if st.project((W-c)@z)[1]<300:continue
            a=cand(im[:,768:],s);b=cand(im[:,:768],s)
            best=1e4
            for u,tip,count in a:
                pred=st.project(st.ray(u)*mag(W-c),1)
                for v,other,N in b:
                    err=mag(pred-v);shift=mag((tip-u)-(other-v))
                    if err>13 or shift>15 or max(N/count,count/N)>3:continue
                    loss=err+.35*shift+abs(count-N)*.006
                    if loss>=best:continue
                    best=loss
                    x,depth,epi=st.triangulate(u,v)
                    distance=mag(W-c)
                    if epi<3 and abs(distance-depth)<.15:distance=.8*distance+.2*depth
                    out[i,s]=c+distance*st.ray(u)@z.T
    return out
def chained(d,out):
    target=np.zeros((len(d['J']),2,3)); strength=np.zeros(target.shape[:2])
    # Require repeated detections with compatible 3D displacements. Short holes are filled by the local track.
    for s in range(2):
        ids=np.flatnonzero(np.isfinite(out[:,s,0]))
        jump=(np.diff(ids)>4)|(mag(np.diff(out[ids,s],axis=0))>.065+.085*np.diff(ids))
        for seq in np.split(ids,np.where(jump)[0]+1):
            if len(seq)<5 or len(seq)<.5*(seq[-1]-seq[0]+1):continue
            print('sequence',s,seq.tolist())
            dense=np.arange(3*seq[0]-4,3*seq[-1]+5);dense=dense[(dense>=0)&(dense<len(target))]
            trajectory=np.stack([np.interp(dense,seq*3,v) for v in out[seq,s].T],1)
            strength[dense,s]=np.minimum(1,np.minimum(dense-dense[0]+1,dense[-1]-dense+1)/6.)
            target[dense,s]=gaussian_filter1d(trajectory,1.4,axis=0)
    return target,strength
def apply(d,target,strength):
    import geometry
    changed=np.zeros_like(strength)
    for i,s in np.argwhere((strength>0)&(d['status']==0)):
        k=8+4*s;S,E,W,M=d['J'][i,k-2:k+2].copy()
        c=d['cam'][i];z=d['R'][i];prev=d['J'][i].copy()
        # A swivel can move the elbow away from the torso without changing wrist location.
        for gain in [1.,.76,.49,.24]:
            factor=gain*strength[i,s]
            el,wr=arm(S,E,W,W+factor*(target[i,s]-W),c)
            fore=unit(wr-el);axis=unit(wr-S)
            new=(M-W)@parallel(W-E,wr-el).T
            for swing in [0,.24,-.24,.5,-.5,.79,-.79,1.,-1.]:
                ee=S+Rot.from_rotvec(axis*swing).apply(el-S)
                d['J'][i,k-1:k+2]=[ee,wr,wr+new]
                if not guard(d,[i]):
                    changed[i,s]=factor;d['wrist_method'][i,s]=4;break
            if changed[i,s]:break
            d['J'][i]=prev
    d['edge_weight']=changed
    print('changes',np.sum(changed>0),np.sum(changed[::3]>0))
if __name__=='__main__':
    d=dict(np.load(P/'pose-tracking.npz'))
    obs=detect(d);np.save(P/'edge-raw.npy',obs)
    targets,weights=chained(d,obs)
    print('initial',np.isfinite(obs[:,:,0]).sum(),np.sum(weights>0))
    if '--diagnostic' in sys.argv:
        apply(d,targets,weights)
        np.savez_compressed(P/'diagnostic-greedy.npz',**d)
