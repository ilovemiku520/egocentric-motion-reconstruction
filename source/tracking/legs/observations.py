"""Automatic dark toe observations at low camera heights. All coordinates in original resized camera pixels."""
import os,sys,json,hashlib,csv
from pathlib import Path
for key in ['OMP','NUMBA','OPENBLAS','MKL','BLIS','NUMEXPR']:os.environ[key+'_NUM_THREADS']='1'
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
os.environ['NUMBA_CACHE_DIR']=str(P/'cache')
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from stereo import np,cv,mag,ray,project,unit,dot,base
cv.setNumThreads(1)
from scipy.ndimage import maximum_filter1d
from functools import lru_cache
def load(k):
    with np.load(k,allow_pickle=False) as z:return dict(z)
v=load('palms/pose-palms.npz');auto=load('body/legs-auto.npz')
J=v['J'];R=v['R'];cam=v['cam'];N=len(J);time=np.arange(N)
stance=load('body/pose-body.npz')['stance']
# Only infer new support within extended low stationary episodes. Protect gait and all old supports.
no_walk=maximum_filter1d(abs(auto['gait'][:,0]),15)<.05
safe=no_walk&(cam[:,2]<1.25)&(J[:,0,2]<.59)&(np.max(stance,1)<.02)&(np.max(auto['swing'],1)<.001)
def runs(mask):
    ids=np.flatnonzero(mask)
    return [x for x in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(x)]
segments=[r for r in runs(safe) if len(r)>=14]
@lru_cache(5)
def image(i):
    g=cv.imread(f'frames/{i:04d}.jpg',cv.IMREAD_GRAYSCALE)
    return g[:,768:].copy(),g[:,:768].copy()
def floor_ray(i,p,eye=0):
    d=R[i]@ray(p,eye);o=cam[i]+(R[i]@base if eye else 0)
    return o+d*((o[2]-.036)/max(.3,-d[2]))
def back(i,w,eye=0):return project((w-cam[i])@R[i],eye)
def patches(i):
    # A black cap is moderately compact with a pale rim and sock fabric proximal to it.
    g,r=image(i); crop=g[248:442,220:548]; scale=1./cam[i,2]
    xlist=[]
    for cut in [51,64,77]:
        mask=np.uint8(crop<cut)
        total,lab,stat,cent=cv.connectedComponentsWithStats(mask)
        for k in range(1,total):
            a,b,w,h,n=stat[k]
            if not (25*scale**2<n<315*scale**2 and min(w,h)>4*scale and max(w,h)<30*scale and .48<w/h<2.4 and n/(w*h)>.36):continue
            p=cent[k]+[220,248]
            if min([mag(p-z[1]) for z in xlist]+[99])<5:continue
            x,y=np.rint(p).astype(int)
            fy,fx=np.where(lab[b:b+h,a:a+w]==k)
            dark=np.median(crop[fy+b,fx+a])
            patch=g[y-11:y+12,x-11:x+12]
            toward=(p[0]-384)/105
            # Measure intensity of pale fabric directly behind the cap, with room for outward yaw.
            proximal=g[y+8:y+22,x-13:x+14]
            contrast=float(np.percentile(proximal,72)-dark)
            if dark>66 or contrast<24:continue
            # Test disparity against the calibrated plane and require a sharp match.
            world=floor_ray(i,p);other=back(i,world,1)
            u,vv=np.rint(other).astype(int);search=r[vv-15:vv+16,u-16:u+17]
            if search.shape!=(31,33):continue
            _,corr,_,(dx,dy)=cv.minMaxLoc(cv.matchTemplate(search,patch,cv.TM_CCOEFF_NORMED))
            pr=p+[u+dx-5-x,vv+dy-4-y]
            residual=mag(other-pr)
            if corr<.52 or residual>4.4:continue
            right=floor_ray(i,pr,1)
            world=.70*world+.30*right
            # Keep left/right attribution conservative in the absence of walking cues.
            d=mag(world-J[i,[17,21]])
            side=int(d.argmin())
            if d[side]>.275 or d[1-side]-d[side]<.055:continue
            if (side*2-1)*(x-384)<-36:continue
            # Prefer the front of the sock, not an ankle band.
            ankle=J[i,16+4*side];toe=J[i,17+4*side]
            forward=unit((toe-ankle)*[1.,1.,0.])
            ahead=dot(world-ankle,forward)
            score=np.clip((contrast-20)/60,.15,1)*np.clip((corr-.45)/.45,.2,1)*np.exp(-.5*(residual/2.9)**2)
            score*=np.clip((ahead+.04)/.15,.1,1)
            xlist.append([side,p,pr,world,score,contrast,corr,residual,n,ahead])
    return xlist
def forward_backward(i,j,xy):
    a,b=image(i)[0],image(j)[0]
    pts=np.array(xy,dtype=np.float32).reshape(-1,1,2)
    opt=dict(winSize=(17,17),maxLevel=2,criteria=(3,16,.025))
    q,u,e=cv.calcOpticalFlowPyrLK(a,b,pts,None,**opt)
    p,s,f=cv.calcOpticalFlowPyrLK(b,a,q,None,**opt)
    ok=(s.ravel()&u.ravel()).astype(bool)&(mag(pts-p).ravel()<.95)&(e.ravel()<19)
    return q[:,0],ok
def detect(seg):
    records=[]
    for i in seg:
        cand=patches(i)
        if not cand:continue
        points=[c[1] for c in cand]
        votes=np.zeros(len(cand))
        for j in (i-1,i+1):
            if j not in seg:continue
            q,ok=forward_backward(i,j,points)
            error=mag(q-np.array([back(j,c[3]) for c in cand]))
            votes+=ok*np.exp(-.5*(error/2.6)**2)
        for c,vote in zip(cand,votes):
            s,p,pr,w,score,contrast,corr,residual,n,ahead=c
            records.append([i,s,*p,*pr,*w,score*(.12+.44*vote),vote,contrast,corr,residual,n,ahead])
    return np.array(records)
if __name__=='__main__':
    r=np.concatenate([detect(seg) for seg in segments],axis=0)
    np.save(P/'candidates.npy',r)
    np.savetxt(P/'candidates.csv',r,delimiter=',',fmt='%.6f',comments='',header='frame,side,left_x,left_y,right_x,right_y,world_x,world_y,world_z,weight,flow_support,contrast,corr,disp_residual,area,ahead')
    print('Candidates',r.shape)
    for seg in segments:
        for side in range(2):
            a=r[(r[:,1]==side)&np.isin(r[:,0],seg)]
            if not len(a):continue
            print('segment',seg[0],seg[-1],'LR'[side],len(a),'effective',a[:,9].sum().round(2))
            print(a[np.argsort(-a[:,9])[:4]][:,[0,2,3,6,7,9,10,15]].round(3))

