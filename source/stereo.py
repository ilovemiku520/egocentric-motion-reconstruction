"""Calibrated double sphere camera model. Coordinates are unrectified 768x480 pixels per eye."""
import os, json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d as smooth,median_filter
cv.setNumThreads(1)
root=Path(os.environ['DATASET'])
cal=json.loads(next(root.glob('*-calibration.json')).read_text(encoding='utf8'))
assert cal['eye_order']['layout']=='right-left' and cal['eye_order']['cam0_eye']=='left'
data=cal['value0']
intr=np.array([[i['intrinsics'][k] for k in ('fx','fy','cx','cy','xi','alpha')] for i in data['intrinsics']])
intr[:,:4]*=.4
extr=np.array([[t[k] for k in ('px','py','pz','qx','qy','qz','qw')] for t in data['T_imu_cam']])
rot=Rotation.from_quat(extr[:,3:]).as_matrix()
R01=rot[0].T@rot[1]
base=rot[0].T@(extr[1,:3]-extr[0,:3])
def mag(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(mag(x)[...,None],1e-9)
def dot(x,y):return (x*y).sum(axis=-1)
def ray(p,i=0):
    fx,fy,cx,cy,xi,a=intr[i]
    x,y=np.moveaxis((np.asarray(p,dtype=float)-[cx,cy])/[fx,fy],-1,0)
    q=x*x+y*y
    z=(1-a*a*q)/(a*np.sqrt(np.maximum(0,1-(2*a-1)*q))+1-a)
    k=(z*xi+np.sqrt(np.maximum(0,z*z+(1-xi*xi)*q)))/(z*z+q)
    u=np.stack([k*x,k*y,k*z-xi],axis=-1)
    return u@R01.T if i else u
def project(p,i=0):
    fx,fy,cx,cy,xi,a=intr[i]
    u=unit((p-base)@R01 if i else p)
    z=u[...,2]+xi
    m=a*np.sqrt(u[...,0]**2+u[...,1]**2+z*z)+(1-a)*z
    return u[...,:2]*np.array([fx,fy])/np.maximum(.0001,m[...,None])+[cx,cy]
def triangulate(ul,ur):
    l,r=ray(ul),ray(ur,1)
    c=dot(l,r)
    t=(dot(l,base)-c*dot(r,base))/np.maximum(1-c*c,1e-12)
    v=(l*t[...,None]-base)
    err=mag(project(l*t[...,None],1)-ur)
    return l*t[...,None],t,err
def image(j):
    f=cv.imread(f'frames/{j:04d}.jpg',cv.IMREAD_GRAYSCALE)
    return f[:,768:],f[:,:768]
def matchpair(L,R,pt,guess,sz=13,levels=2):
    pt=np.ascontiguousarray(pt,dtype='float32').reshape(-1,2)
    init=np.ascontiguousarray(guess,dtype='float32').reshape(-1,2).copy()
    kw=dict(winSize=(sz,sz),maxLevel=levels,flags=cv.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,16,.025))
    right,st,e=cv.calcOpticalFlowPyrLK(L,R,pt,init,**kw)
    back,s2,e2=cv.calcOpticalFlowPyrLK(R,L,right,pt.copy(),**kw)
    xyz,t,err=triangulate(pt,right)
    ok=(st[:,0]>0)&(s2[:,0]>0)&(mag(back-pt)<1.1)&(e[:,0]<23)&(err<1.7)&(t>0.19)&(t<4)
    return xyz,ok,err,right
if __name__=='__main__':
    import time
    t0=time.time()
    R=np.load('motion/rotation.npy')
    # Grid of independent, textured candidates. Project a height hypothesis to initialise LK.
    pts=np.mgrid[65:720:20,25:410:18].reshape(2,-1).T
    u=ray(pts)
    valid=mag(u)>.999
    check=np.max(mag(project(u[valid])-pts[valid]))
    print('roundtrip',check,base,flush=True)
    H=np.arange(.4,2.11,.025)
    votes=[]
    for j in range(0,len(R),3):
        l,r=image(j)
        g=-(u@R[j,2]);idx=(g>.60)&valid
        p,d=pts[idx],g[idx]
        xy=project(u[idx]*(1.42/d[:,None]),1)
        x,ok,err,v=matchpair(l,r,p,xy,15)
        z=-x[ok]@R[j,2]
        votes.append(np.histogram(z,bins=H)[0])
    D=smooth(smooth(np.array(votes,float),1.7,axis=1),1.35,axis=0)
    np.savez('floor.npz',d=D,h=(H[:-1]+H[1:])/2)
    print('runtime',time.time()-t0)
    for j in range(0,len(D),25):
        print(j*3,' '.join('%3d'%round(100*H[i]) for i in D[j:j+25:3].argmax(1)))
