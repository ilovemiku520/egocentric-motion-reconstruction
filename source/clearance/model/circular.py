"""Wrist-fixed offline hand refinement for landmarks. All internal distances are in mm."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d as smooth

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'landmarks'/'pose-landmarks.npz'
BASE=np.array([1,5,9,13,17])
PARENT=np.array([0,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19])
RADII=np.array([10.6,8.9,9.2,8.6,7.4])
# Lower mobility at the wrist, knuckles, and thumb/index tips.
M=np.array([0.,.52,1.,1.,.39, .14,1.,1.,.39, .14,1.,1.,.6, .14,1.,1.,.63, .14,1.,1.,.65])
def length(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(length(x)[...,None],1e-7)
def along(x,y):return (x*y).sum(-1,keepdims=True)
def prepare(ref,ok):
    # Up follows the metacarpal fan. The transverse component of the thumb
    # supports the frame orientation in poorly resolved edge-on views.
    top=ref[:,:,[5,9,13,17]].mean(2)
    up=unit(top)
    lat=ref[:,:,5]-ref[:,:,17]
    lat-=along(lat,up)*up
    thumb=ref[:,:,1]
    thumb=unit(thumb-along(thumb,up)*up)
    def filt(v,sigma=.8):return smooth(v,sigma,axis=0,mode='nearest')
    w=length(lat)
    across=lat+np.maximum(0.,22-w)[...,None]*thumb
    across+=filt(lat)*np.clip((35-w)/15,.18,1.4)[...,None]
    across-=along(across,up)*up
    radial=unit(across)
    normal=np.cross(radial,up)*np.array([-1.,1.])[None,:,None]
    # Correct hand frames where the observed thumb would be forced through
    # the palm. Rotate about the hand's longitudinal axis, leaving it free
    # to oppose the other fingers at large positive thumb angles.
    v=ref[:,:,2]
    phi=np.arctan2(along(v,normal),along(v,radial))
    # Circular dead zone around the original opposition range. A smooth gate
    # rejects the unreliable antipodal direction instead of wrapping it.
    d=phi-np.radians(51.)
    gap=np.arccos(np.cos(d).clip(-1,1))
    amp=np.clip((np.pi-gap)/np.radians(76.),0,1)
    amp=amp*amp*(3-2*amp)
    raw=np.sign(np.sin(d))*np.minimum(1.15,np.maximum(0.,gap-np.radians(41.))*.84)*amp
    weight=ok[...,None]*np.clip(length(v-along(v,up)*up)[...,None]/21.,.1,1.)
    angle= .55*raw+.45*filt(raw*weight,.90)/np.maximum(filt(weight,.90),1.e-6)
    radial=radial*np.cos(angle)+normal*np.sin(angle)
    normal=np.cross(radial,up)*np.array([-1.,1.])[None,:,None]
    axes=np.stack((radial,up,normal),axis=-1)
    assert np.min(length(normal[ok]))>.98
    # Adapt the four-knuckle arch to the observed wrist-to-hand reach.
    py=ref[:,:,BASE[1:]]@axes
    scale=np.clip(length(top)/89,.93,1.065)[...,None]
    arch=np.empty_like(py)
    arch[...,0]=np.array([32.5,10.1,-11.65,-31.4])*(.80+.20*scale)
    arch[...,1]=.81*scale*[96,94,88,76]+.19*py[...,1]
    arch[...,2]=.83*np.array([2.,-1.9,-2.1,2.])+.17*py[...,2]
    anchor=arch@axes.swapaxes(-1,-2)
    # Use robust lengths from the recording, keeping some per-frame variation.
    raw=length(ref-ref[:,:,PARENT])
    typical=np.median(raw[ok],axis=0)
    target=.52*raw+.48*typical
    tar=ref.copy()
    for j,i in enumerate(BASE[1:]):
        correction=anchor[:,:,j]-ref[:,:,i]
        for k,a in enumerate((1.,.52,.25,.0)):
            tar[:,:,i+k]+=a*correction
    # A thumb is hinged at the palm side, not behind the dorsum.
    q=(ref[:,:,1,None,:]@axes)[:,:,0]
    q[...,0]=np.maximum(q[...,0],16.)
    q[...,2]=np.maximum(q[...,2],9.)
    q=unit(q)*target[:,:,1,None]
    tar[:,:,1]=(q[:,:,None,:]@axes.swapaxes(-1,-2))[:,:,0]
    tar[:,:,2]+=.32*(tar[:,:,1]-ref[:,:,1])
    thumbdot=along(tar[:,:,2],normal)
    tar[:,:,2]+=normal*np.maximum(0,12-thumbdot)
    return axes,target,tar

@njit(cache=True,inline='always')
def line(x,a,b,d,weight):
    u=x[b,0]-x[a,0]; v=x[b,1]-x[a,1]; w=x[b,2]-x[a,2]
    l=(u*u+v*v+w*w)**.5
    f=weight*(l-d)/max(1.e-7,l)/(M[a]+M[b])
    x[a,0]+=u*f*M[a];x[a,1]+=v*f*M[a];x[a,2]+=w*f*M[a]
    x[b,0]-=u*f*M[b];x[b,1]-=v*f*M[b];x[b,2]-=w*f*M[b]

@njit(cache=True,inline='always')
def distance(x,a,b):
    u=x[b,0]-x[a,0];v=x[b,1]-x[a,1];w=x[b,2]-x[a,2]
    return (u*u+v*v+w*w)**.5

@njit(cache=True)
def bones(x,target,axes):
    line(x,0,1,target[1],.85)
    for base in BASE:
        for k in (2,1,0):
            i=base+k
            line(x,i,i+1,target[i+1],.87)
        for k in (0,1):
            i=base+k
            u=target[i+1];v=target[i+2]
            # Flexion limits expressed through two consecutive link lengths.
            cosine=(-.01 if k==0 else .07) if base==1 else (-.33 if k==0 else .07)
            lim=(u*u+v*v+2*u*v*cosine)**.5
            if distance(x,i,i+2)<lim:line(x,i,i+2,lim,.82)
        if base>1:
            # Limit dorsal and lateral excursions of the proximal phalanx.
            for col in (0,2):
                t=0.
                for j in range(3):t+=(x[base+1,j]-x[base,j])*axes[j,col]
                bound=target[base+1]
                err=t-max(-(.58 if col==0 else .39)*bound,min(t,(.58 if col==0 else 1.)*bound))
                if abs(err)>0.:
                    for j in range(3):x[base+1,j]-=.56*err*axes[j,col]

@njit(cache=True,inline='always')
def casing(x):
    a=0.;b=0.;c=0.
    for j in range(3):
        u=(x[5,j]+x[9,j]+x[13,j]+x[17,j])*.25-x[0,j]
        v=x[5,j]-x[17,j]
        a+=u*u;b+=v*v;c+=u*v
    return min(1.18,max(.65,.62*a**.5/85+.38*max(0.,b-c*c/max(1e-7,a))**.5/55))

@njit(cache=True,inline='always')
def radius(base,k,t,scale):
    r=RADII[(base-1)//4]*scale
    # A conservative envelope of the renderer's tapered segments.
    if k==0:return r
    if k==1:return r*.88
    return r*.79

@njit(cache=True,inline='always')
def repel(a,b,i,j,ra,rb,shift,margin):
    # Closest points on the two bone axes. Project the violation onto
    # their four endpoints with the same barycentric interpolation weights.
    u0=a[i+1,0]-a[i,0];u1=a[i+1,1]-a[i,1];u2=a[i+1,2]-a[i,2]
    axis_x=b[j+1,0]-b[j,0];axis_y=b[j+1,1]-b[j,1];axis_z=b[j+1,2]-b[j,2]
    # Stop each capsule partway up the rounded fingertip. Keep a full-size
    # radius here so parallel distal links cannot leak through the tapered end.
    if (i-1)%4==2:
        f=max(.81,1.-4.2/(u0*u0+u1*u1+u2*u2+1.e-8)**.5)
        u0*=f;u1*=f;u2*=f
    if (j-1)%4==2:
        f=max(.81,1.-4.2/(axis_x*axis_x+axis_y*axis_y+axis_z*axis_z+1.e-8)**.5)
        axis_x*=f;axis_y*=f;axis_z*=f
    w0=a[i,0]-b[j,0]-shift[0];w1=a[i,1]-b[j,1]-shift[1];w2=a[i,2]-b[j,2]-shift[2]
    aa=u0*u0+u1*u1+u2*u2+1e-8;bb=u0*axis_x+u1*axis_y+u2*axis_z;cc=axis_x*axis_x+axis_y*axis_y+axis_z*axis_z+1e-8
    dd=w0*u0+w1*u1+w2*u2;ee=w0*axis_x+w1*axis_y+w2*axis_z
    s=min(1.,max(0.,(bb*ee-cc*dd)/max(1e-7,aa*cc-bb*bb)))
    t=(bb*s+ee)/cc
    if t<0.:t=0.;s=max(0.,min(1.,-dd/aa))
    if t>1.:t=1.;s=max(0.,min(1.,(bb-dd)/aa))
    dx=w0+s*u0-t*axis_x;dy=w1+s*u1-t*axis_y;dz=w2+s*u2-t*axis_z
    l2=dx*dx+dy*dy+dz*dz
    if l2>720:return
    l=max(1e-5,l2**.5)
    ai=(i-1)%4;bj=(j-1)%4
    gap=radius(i-ai,ai,s,ra)+radius(j-bj,bj,t,rb)+margin-l
    if gap<=0:return
    m0=M[i]*(1.-s);m1=M[i+1]*s;m2=M[j]*(1.-t);m3=M[j+1]*t
    f=.87*gap/l/(m0*(1.-s)+m1*s+m2*(1.-t)+m3*t)
    for c in range(3):
        delta=f*(dx if c==0 else dy if c==1 else dz)
        a[i,c]+=delta*m0;a[i+1,c]+=delta*m1
        b[j,c]-=delta*m2;b[j+1,c]-=delta*m3

# Fixed directions for support planes of the *actual* landmarks palm shell.
# The ordering follows the renderer's loft from wrist to metacarpals.
import sys
sys.path.insert(0,str(HERE.parents[1]/'landmarks'))
from finger_studio import _palm_rows, _ix, _frac, _tx, _ty
from itertools import product
directions=unit(np.array([v for v in product(range(-2,3),repeat=3)
                         if max(map(abs,v))==2],dtype=float))
@njit(cache=True)
def supports(x,basis,r):
    # For each fixed normal, use the exact maximum over the shell vertices.
    # This leaves the open grasp unconstrained outside the convex envelope.
    up=(x[5]+x[9]+x[13]+x[17])*.25
    up=up/np.sqrt(np.dot(up,up))
    radial=x[5]-x[17]
    radial-=up*np.dot(up,radial)
    radial=radial/np.sqrt(np.dot(radial,radial))
    thick=np.cross(up,radial)
    planes=np.zeros((len(directions),4))
    for m in range(len(directions)):
        for j in range(3):
            planes[m,j]=directions[m,0]*basis[j,0]+directions[m,1]*basis[j,1]+directions[m,2]*basis[j,2]
        # The support starts at the wrist origin (conservative closure).
    for k in range(len(_ix)):
        a=17-4*_ix[k];b=a-4
        f=_frac[k,0]
        for m in range(len(_palm_rows)):
            t=_palm_rows[m,0]
            width=_palm_rows[m,1]*1000*r*_tx[k]
            depth=_palm_rows[m,2]*1000*r*_ty[k]
            u=t*(x[a,0]*(1-f)+x[b,0]*f)+width*radial[0]+depth*thick[0]
            v=t*(x[a,1]*(1-f)+x[b,1]*f)+width*radial[1]+depth*thick[1]
            w=t*(x[a,2]*(1-f)+x[b,2]*f)+width*radial[2]+depth*thick[2]
            for q in range(len(planes)):
                h=u*planes[q,0]+v*planes[q,1]+w*planes[q,2]
                if h>planes[q,3]:planes[q,3]=h
    return planes

@njit(cache=True)
def avoid_shell(x,planes,g,other=False):
    for bi in range(5):
        a=BASE[bi]
        for k in range(0 if other else 1,3):
            i=a+k
            # Keep both endpoints of the segment outside the same plane.
            # A rounded fingertip needs less support at the very end.
            r=RADII[bi]*(1. if k==0 else .88 if k==1 else .79)*g
            best=1.e5;which=0
            for q in range(len(planes)):
                p=planes[q]
                h1=r+.97+p[3]-(p[0]*x[i,0]+p[1]*x[i,1]+p[2]*x[i,2])
                h2=r*(1. if k<2 else .80)+.97+p[3]-(p[0]*x[i+1,0]+p[1]*x[i+1,1]+p[2]*x[i+1,2])
                if h1<0 and h2<0:
                    best=0.
                    break
                cost=max(0.,h1)**2+max(0.,h2)**2
                if cost<best:
                    best=cost;which=q
            if best==0.:continue
            p=planes[which]
            for u in (0,1):
                j=i+u
                depth=r*(.80 if u==1 and k==2 else 1.)+.97+p[3]-(p[0]*x[j,0]+p[1]*x[j,1]+p[2]*x[j,2])
                if depth<=0:continue
                for m in range(3):
                    x[j,m]+=.72*depth*p[m]

@njit(cache=True)
def solve(x,tar,target,axes,ok,wrist,view,nsteps):
    zero=np.zeros(3)
    plane_set=np.zeros((len(x),2,len(directions),4))
    # End with a short clearance-only pass. Tethers and length projection
    # are soft where they conflict with the nonpenetration constraints.
    for step in range(nsteps+18):
        progress=step/nsteps
        attract=.16*min(1.,max(0.,(1.-progress)*1.7))**2
        margin=.83
        for t in range(len(x)):
            for side in (0,1):
                if not ok[t,side]:continue
                p=x[t,side]
                for i in range(1,21):
                    s=attract
                    if i%4==1:s*=1.85
                    if i==4 or i==8:s*=1.70
                    depth=0.
                    for k in range(3):depth+=(p[i,k]-tar[t,side,i,k])*view[t,side,k]
                    for k in range(3):
                        delta=p[i,k]-tar[t,side,i,k]
                        reg=0.
                        for adj in (t-1,t+1):
                            if adj>=0 and adj<len(x) and ok[adj,side]:
                                reg+=delta-(x[adj,side,i,k]-tar[adj,side,i,k])
                        p[i,k]-=s*(delta-.68*view[t,side,k]*depth)+.5*attract*reg
                if step<nsteps:
                    bones(p,target[t,side],axes[t,side])
                r=casing(p)
                if step in (0,10,25,45,60,70,75,79,81,88,94,97):
                    plane_set[t,side]=supports(p,axes[t,side],r)
                avoid_shell(p,plane_set[t,side],r)
                if step>1 and ok[t,1-side]:
                    shift=wrist[t,1-side]-wrist[t,side]
                    if np.dot(shift,shift)<310.**2:
                        rel=p-shift
                        avoid_shell(rel,plane_set[t,1-side],r,True)
                        for ix in range(1,21):
                            for j in range(3):p[ix,j]=rel[ix,j]+shift[j]
                for b in BASE:
                    for a in BASE:
                        if a>=b:continue
                        for i in range(a,a+3):
                            for j in range(b,b+3):repel(p,p,i,j,r,r,zero,margin)
            if ok[t,0] and ok[t,1]:
                shift=wrist[t,1]-wrist[t,0]
                if np.dot(shift,shift)<410.**2:
                    a0=x[t,0];a1=x[t,1]
                    r0=casing(a0);r1=casing(a1)
                    for a in BASE:
                        for b in BASE:
                            for i in range(a,a+3):
                                for j in range(b,b+3):repel(a0,a1,i,j,r0,r1,shift,margin)
    return x

def refine(d):
    h=d['hands']
    ok=d['status']>0
    wrist=d['J'][:,[8,12]]
    view=unit(wrist-d['cam'][:,None])
    ref=np.nan_to_num((h-wrist[:,:,None,:])*1000.)
    axes,target,tar=prepare(ref,ok)
    x=solve(tar.copy(),tar,target,axes,ok,wrist*1000,view,80)
    answer=wrist[:,:,None,:]+x*.001
    answer[~ok]=np.nan
    assert np.array_equal(np.isfinite(h),np.isfinite(answer))
    assert np.array_equal(answer[:,:,0][ok],h[:,:,0][ok])
    return answer
if __name__=='__main__':
    import time
    t=time.perf_counter()
    d=np.load(SOURCE,allow_pickle=False)
    answer=refine(d)
    print('elapsed',time.perf_counter()-t)
    print('mm displacement median and p95 by joint')
    print(np.nanpercentile(length(answer-d['hands'])*1000,[50,95],axis=(0,1)).round(2))
    np.savez_compressed(HERE/'circular.npz',hands=answer)
