"""Joint stereo adjustment of a small switch housing on an upright."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from init import *
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d as gf
F=F[1:-1]
obs=obs[1:-1]
T=np.arange(F[0],F[-1]+1)
n=len(F)
def axes(phi):
    return np.array([[-np.sin(phi),-np.cos(phi),0.],[np.cos(phi),-np.sin(phi),0.],[0.,0.,1.]])
# front center, top section of housing, right-handed (width inward up)
sign=np.array([[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1],[-1,2,1],[1,2,1]])
def points(g,mid):
    phi,W,D,H=g
    return mid[:,None]+(sign*[W,D,H]/2)@axes(phi).T
def uv(k,w):
    x=(w-c[k,None])@r[k]
    return np.stack([project(x,e) for e in range(2)],1)
def weight():
    wt=np.ones((len(F),6))
    # Lower opposite corners can be inferred behind occlusion, so suppress them.
    wt[:,3]=.45
    wt[(F>=3702)&(F<=3727),3]=0.
    wt[F>=3727]*=.65
    return wt
def error(x):
    mid=x[4:].reshape(-1,3);g=x[:4]
    res=uv(F,points(g,mid))-obs
    return np.r_[(res*weight()[:,None,:,None]/1.75).ravel(),np.diff(mid,axis=0).ravel()/.009]
def begin():
    mid=np.median(w[1:-1,:4],axis=1)
    fit=least_squares(error,np.r_[.18,.038,.027,.085,mid.ravel()],loss='soft_l1',f_scale=1,ftol=1e-9)
    g=fit.x[:4];mid=fit.x[4:].reshape(-1,3)
    err=st.mag(uv(F,points(g,mid))-obs)
    print('spec',g,'front',mid.round(4),'err',np.round(err,1))
    return g,mid
def track(g,mid):
    base=PchipInterpolator(F,mid,axis=0)(T)
    source=images()
    ims=[source[f-frames[0]] for f in T]
    avg=np.array([v[0,100:200,:85].mean() for v in ims])
    shift=int(np.argmin(np.diff(avg)))+1
    print('light step',T[shift],avg[shift-4:shift+5])
    # Track only the visible top face. No use of front-face finger regions.
    seed=uv(T,points(g,base))[:,:,[1,2,4,5]]
    seeds=np.concatenate([seed,seed.mean(2,keepdims=True)],axis=2)
    x=seeds.copy();q=np.zeros(x.shape[:-1])
    for anchor in F:
        i=anchor-T[0]
        for di in [1,-1]:
            for e in range(2):
                pt=seeds[i,e].astype(np.float32).copy()
                qq=np.ones(len(pt))*.92
                for j in range(i,i+di*14,di):
                    if j<0 or j>=len(T) or (i<shift)!=(j<shift):break
                    if j!=i:
                        a=ims[j-di][e];b=ims[j][e]
                        kw=dict(winSize=(15,15),maxLevel=2,flags=cv.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,20,.01))
                        nxt,st1,err=cv.calcOpticalFlowPyrLK(a,b,pt,pt.copy()+(seeds[j,e]-seeds[j-di,e]).astype(np.float32),**kw)
                        back,st2,_=cv.calcOpticalFlowPyrLK(b,a,nxt,pt.copy(),**kw)
                        qq=np.minimum(qq,st1[:,0]*st2[:,0]*np.exp(-np.minimum(80,(st.mag(back-pt)/1.5)**2+(err[:,0]/24)**2)))
                        pt=nxt
                    wt=qq*np.exp(-abs(j-i)/6)*np.exp(-np.minimum(80,(st.mag(pt-seeds[j,e])/12)**2))
                    ok=wt>q[j,e];q[j,e,ok]=wt[ok];x[j,e,ok]=pt[ok]
    # Correct quasi-static registration drift using stereo top tracks only.
    delta=[]
    for i,k in enumerate(T):
        def cost(v):
            pred=uv([k],points(g,(base[i]+v)[None]))[0,:,[1,2,4,5],:].transpose(1,0,2)
            pred=np.concatenate([pred,pred.mean(1,keepdims=True)],1)
            return np.r_[((pred-x[i])*np.sqrt(q[i])[...,None]).ravel()/1.4,v/.003]
        delta.append(least_squares(cost,np.zeros(3),loss='soft_l1').x)
    actual=gf(base+np.array(delta),1.35,axis=0,mode='nearest')
    pred=uv(T,points(g,actual))
    xyz,t,epi=st.triangulate((obs[:,0]+off)/2.5,(obs[:,1]+off)/2.5)
    err=st.mag(pred[F-T[0]]-obs)
    print('epi',np.percentile(epi[weight()>.5]*2.5,[50,95,100]),'residual',np.percentile(err[:, :, :][:, :, [0,1,2,4,5]],[50,95,100]))
    print('disp',np.ptp(actual,axis=0),'tracking',np.mean(q,axis=(1,2)).round(2))
    np.savez(P/'fit.npz',frames=T,front=actual,g=g,pred=pred,lk=q,error=err,illum=avg,change=T[shift],epi=epi*2.5)
if __name__=='__main__':track(*begin())
