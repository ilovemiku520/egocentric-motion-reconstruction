"""Stereo lever tracking. Uses object-only visual corner and angle seeds in native crop pixels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decode import *
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
# Visible outer corner in each eye. Last field approximates angle in degrees
# of outer edge from downward vertical, positive toward the image left.
from clip_inputs import read_annotations
control = read_annotations("handle.csv", 6)
frames=np.arange(int(control[0,0]),int(control[-1,0])+1)
def toview(p):return (p+[x0,y0])*.4
def project_crop(x,e):return project(x,e)*2.5-[x0,y0]
def perp(x):return np.stack([x[...,1],-x[...,0]],-1)
def vec(a):return np.stack([-np.sin(a),np.cos(a)],-1)
def unpack(j,e):return control[j,1+2*e:3+2*e].copy()
def guided(img,e):
    n=len(frames); xy=np.zeros((n,2))
    for j in range(len(control)-1):
        i0,i1=(control[j:j+2,0]-frames[0]).astype(int)
        t=np.linspace(0,1,i1-i0+1)[:,None]
        line=unpack(j,e)*(1-t)+unpack(j+1,e)*t
        paths=[]
        for sign in [1,-1]:
            path=line.copy()
            for i in (range(i0,i1) if sign==1 else range(i1,i0,-1)):
                k=i-i0
                p=path[k].reshape(1,2).astype('f')
                g=(p+line[k+sign]-line[k]).astype('f')
                b,s,er=cv.calcOpticalFlowPyrLK(img[i],img[i+sign],p,g,winSize=(25,25),maxLevel=2,flags=cv.OPTFLOW_USE_INITIAL_FLOW)
                if s[0,0] and mag(b[0]-line[k+sign])<65: path[k+sign]=b[0]
            paths.append(path)
        xy[i0:i1+1]=paths[0]*(1-t)+paths[1]*t
    return xy
def sample(img,pts):
    return cv.remap(img,np.array(pts,'f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def ridge(img,origin,tan,norm,dist,band):
    # Inside of the silvery bar is lighter than its outer background.
    d=np.arange(-band,band+.1,.5)
    grid=origin+dist[:,None,None]*tan+d[None,:,None]*norm
    intens=sample(img,grid)
    grad=(intens[:,:-6]-intens[:,6:])*.5+(intens[:,1:-5]-intens[:,5:-1])*.5
    d=d[3:-3]
    weight=np.exp(-.5*(d/(band*.65))**2)
    k=np.argmax(grad*weight,axis=1)
    heights=grad[np.arange(len(k)),k]
    z=d[k]
    valid=np.clip(heights-4,0,68)*weight[k]
    return z,valid,heights
def refine(im,seed,angle):
    img=cv.GaussianBlur(im.astype('f'),(5,5),.95)
    xy=seed.copy()
    a=angle
    for band in [15.,9.,6.,4.]:
        axis=vec(a);side=perp(axis)
        t=np.arange(5.,61.,1.)
        offs,w,ht=ridge(img,xy,axis,side,t,band)
        A=np.stack((np.ones_like(t),t),-1)
        h=np.zeros(2)
        for scale in (4.,2.,1.5):
            z=w/(1+((offs-A@h)/scale)**2)
            h=np.linalg.solve(A.T@(z[:,None]*A)+np.diag([22.,22000.]),A.T@(z*offs))
        xy+=side*h[0]
        a=np.clip(a-np.arctan(h[1]),angle-.18,angle+.18)
        axis=vec(a);side=perp(axis)
        t=np.arange(2.,22.)
        offs,w,top=ridge(img,xy,-side,-axis,t,band)
        z=np.average(offs,weights=w+.25)
        for _ in range(2):
            z=np.sum(w*offs/(1+((offs-z)/2.5)**2))/(np.sum(w/(1+((offs-z)/2.5)**2))+8.)
        xy-=axis*z
    return np.r_[xy,a,np.median(ht),np.median(top),mag(xy-seed)]
def run():
    pics=np.load('images.npy',mmap_mode='r')
    ang=np.deg2rad(np.interp(frames,control[:,0],control[:,-1]))
    coords=[]
    for e in (0,1):
        g=[cv.cvtColor(pics[i-start,e],cv.COLOR_BGR2GRAY) for i in frames]
        seed=guided(g,e)
        coords.append([refine(img,p,a) for img,p,a in zip(g,seed,ang)])
    data=np.array(coords).transpose(1,0,2)
    np.save('corners.npy',data)
    return data
def check(z):
    x,r,er=triangulate(toview(z[:,0,:2]),toview(z[:,1,:2]))
    for j,i in enumerate(frames):
        if i%4==0 or i in control[:,0]:
            print(i,z[j,:,:2].round(1).ravel(),np.degrees(z[j,:,2]).round(1),round(r[j],3),round(er[j]*2.5,2),z[j,:,3:].round().astype(int).ravel())
if __name__=='__main__':check(run())
