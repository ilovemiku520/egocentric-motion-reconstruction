"""Compute sparse stereo-temporal observations in Double Sphere ray coordinates."""
from head import *
import time
def intr(e):
    p=K[e]
    f=np.array([p['fx'],p['fy']])*.4
    c=(np.array([p['cx'],p['cy']])+.5)*.4-.5
    return f,c,p['alpha'],p['xi']
def project(x,e=0):
    f,c,al,xi=intr(e)
    z=x[:,2]+xi*norm(x)
    den=al*np.sqrt(z*z+(x[:,:2]**2).sum(1))+(1-al)*z
    return np.asarray(c+x[:,:2]*f/den[:,None],np.float32)
def rays(p,e=0):
    f,c,al,xi=intr(e)
    m=(p-c)/f
    r=(m*m).sum(1)
    mz=(1-al*al*r)/(al*np.sqrt(np.maximum(0,1-(2*al-1)*r))+1-al)
    scale=(mz*xi+np.sqrt(mz*mz+(1-xi*xi)*r))/(mz*mz+r)
    return np.column_stack((m*scale[:,None],scale*mz-xi))
def read(i):
    img=cv2.imread(str(frames/f'{i:04}.jpg'),cv2.IMREAD_GRAYSCALE)
    assert img.shape==(480,1536)
    return img[:,768:],img[:,:768]
yy,xx=np.indices((480,768))
mask=(((yy-248)**2+(xx-377)**2<348**2)&((yy<285)|(abs(xx-377)>155))&(yy>13)&(yy<455)).astype('uint8')*255
def track(left,right,future,U):
    p=cv2.goodFeaturesToTrack(left,270,.0025,13,mask=mask,blockSize=5).reshape(-1,2)
    x=rays(p)
    def lk(im,q,L):
        out,st,err=cv2.calcOpticalFlowPyrLK(left,im,p,q,winSize=(17,17),maxLevel=L,criteria=(3,18,.025),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        return out,st[:,0].astype(bool)&(err[:,0]<26)&(out[:,0]>10)&(out[:,0]<758)&(out[:,1]>10)&(out[:,1]<470)
    stereo,ok=lk(right,project((x*1.7-B)@Q[0].T@Q[1],1),2)
    y=rays(stereo,1)@Q[1].T@Q[0]
    # Estimate inverse radial range from calibrated epipolar rays
    yt=y-x*(x*y).sum(1)[:,None]
    bt=B-x*(x@B)[:,None]
    inv=-(bt*yt).sum(1)/np.maximum((bt*bt).sum(1),1e-12)
    inv=inv/np.maximum(.5,(x*y).sum(1)+inv*(x@B))
    err=norm(yt+bt*(-(bt*yt).sum(1)/np.maximum((bt*bt).sum(1),1e-12))[:,None])
    ok&=(inv>.06)&(inv<2.7)&(err<.005)&(norm(bt)>.018)
    target,ok2=lk(future,project(x@U),3)
    ok&=ok2&(norm(target-project(x@U))<75)
    return np.column_stack((x[ok],rays(target[ok]),inv[ok],err[ok]))
def main():
    R=np.load(HERE/'rotation.npy')
    start=time.monotonic()
    obs=[]
    left,right=read(0)
    for i in range(len(R)-1):
        future,fright=read(i+1)
        obs.append(track(left,right,future,R[i].T@R[i+1]))
        left,right=future,fright
        if i%200==0:
            print(i,time.monotonic()-start,np.percentile([len(o) for o in obs],[5,50]),np.percentile(1/obs[-1][:,6],[10,50,90]) if len(obs[-1]) else '-')
    np.savez(HERE/'observations.npz',data=np.vstack(obs).astype('f'),bounds=np.cumsum([0]+[len(o) for o in obs]))
if __name__=='__main__': main()
