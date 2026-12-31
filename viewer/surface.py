"""Shaded 3D hand panels with OpenCV BGR colors."""
import numpy as np
import cv2 as cv,sys
import skin
from skin import P,Q,unit,F,norm,dot
import handview as hv
import material
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
palette=np.array([(34,24,17),(150,173,190),(173,195,210),(159,183,219),(174,192,224),(169,230,152),(96,139,213),(83,116,135),(90,162,222),(166,243,99),(121,144,162)])
theta=np.arange(9)*np.pi*2/9
lights=np.concatenate([np.stack([np.cos(theta+j*.39),np.sin(theta+j*.39)],1)*d for j,d in enumerate([.002,.006,.013])])
def normals(v):
    a,b,c=v[F].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    return unit(np.stack([np.bincount(F.ravel(),weights=np.repeat(k,3),minlength=len(v)) for k in n.T],1))
def project(center,eye,up,w,h,s):
    eye=unit(eye);right=unit(np.cross(up,eye));down=np.cross(right,eye)
    rot=np.stack([right,down,eye],-1)
    shift=np.array([w/2,h/2,0])
    return rot,lambda p:(p-center)@rot*s+shift

frames=Q['frames']
a,b,r=Q['a'],Q['b'],Q['radius']
z=unit(b-a)
x=unit(np.cross(z,(a+b)*.5-P['cam'][frames]))
y=np.cross(x,z)
def render(i,w=510,h=510,yaw=1.08,angle=.12,size=.232,view='palm',highlight=False,alpha=1.,aa=1.15,cached=None,digit=0,sim=None,side=1,frame=None):
    k=frames[i] if frame is None else frame
    if frame is not None:i=int(k-frames[0])
    H0=Hb=P['hands'][k,side]
    if cached is None:
        v=skin.mesh(P,k,side,skin.rod_at(k) if side==1 else None)
    else:v=cached
    W=int(w*aa);Y=int(h*aa)
    if view=='palm':
        right,up,palm=P['axes'][k,side].T
        eye=np.cos(yaw)*palm+np.sin(yaw)*right-angle*up
        center=H0[0]+P['axes'][k,side]@np.array([.0,.077,.014])
    else:
        up=z[i]
        eye=-np.cos(yaw)*x[i]-np.sin(yaw)*y[i]-angle*up
        center=a[i]+up*(dot(.5*(H0[4]+H0[8])-a[i],up)+.003)
    scale=min(W,Y)/size
    rot,proj=project(center,eye,up,W,Y,scale)
    buf=np.zeros((Y,W,6),np.float32);buf[:,:,0]=-1.e6
    p=proj(v)
    # OpenCV projection uses a downward y axis. Use world-space face normals.
    faces=skin.F if not digit else skin.F[(skin.labels[skin.F]==digit).all(1)]
    hv._tris(buf,p,(1 if side else -1)*normals(v)@rot,faces,3)
    out=np.empty((Y,W,3),np.uint8)
    def shade():
        hv._shade(buf,out,np.rint(lights*scale).astype(np.int64),palette,scale)
        material.finish(buf,out,p,material.uv,material.sel)
    if alpha<1 or highlight:
        shade()
        if highlight:
            yy,xx=np.where(buf[:,:,4]==3)
            points=(np.stack([xx+.5-W/2,yy+.5-Y/2,buf[yy,xx,0]],1)@rot.T)/scale+center
            gap,_=skin.distance(points,a[i],b[i],r[i])
            m0=(gap<=.0002)&(gap>=-.000002)
            if m0.any():
                pts=points[m0]
                # Assign the two colours by nearest distal finger link.
                ds=[]
                for j in (4,8):
                    u=Hb[j]-Hb[j-1];s=pts-Hb[j-1]
                    ds.append(norm(s-np.clip(s@u/(u@u),0.,1.)[:,None]*u))
                c=np.where((ds[0]<ds[1])[:,None],np.array([100,174,255]),np.array([236,222,26]))
                out[yy[m0],xx[m0]]=(.1*out[yy[m0],xx[m0]]+.90*c).astype('uint8')
        bare=out.copy()
    if side==1 and skin.rod_at(k) is not None:hv._capsule(buf,proj(a[i]),proj(b[i]),r[i]*scale,8)
    shade()
    if alpha<1 or highlight:
        shaft=buf[:,:,4]==8
        if alpha<1:out[shaft]=cv.addWeighted(out,alpha,bare,1-alpha,0)[shaft]
        out[~shaft]=bare[~shaft]
    if sim is not None:
        pts=proj(sim)[:,:2]
        def xy(t):return tuple(np.rint(pts[0]*(1-t)+pts[1]*t).astype(int))
        for t in np.arange(0,1,.0625):
            for col,th in [((64,39,8),6),((245,235,76),3)]:
                cv.line(out,xy(t),xy(t+.0375),col,round(aa*th),cv.LINE_AA)
        cv.circle(out,xy(.5),round(aa*6),(64,39,8),-1,cv.LINE_AA)
        cv.circle(out,xy(.5),round(aa*4),(245,235,76),-1,cv.LINE_AA)
    return cv.resize(out,(w,h),interpolation=cv.INTER_AREA)
