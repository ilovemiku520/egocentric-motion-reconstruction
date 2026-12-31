"""Analytic penalty gradients over the unchanged neutral clearance hand casing."""
import numpy as np,sys
from pathlib import Path
from numba import njit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'clearance'/'hand'))
from solve import RADII,BASE,supports,casing
@njit(cache=True,inline='always')
def radius(base,k,t,scale):
    r=RADII[(base-1)//4]*scale
    # A conservative envelope of the renderer's tapered segments.
    if k==0:return r
    if k==1:return r*.88
    return r*.79

@njit(cache=True,inline='always')
def penalty(a,b,i,j,ra,rb,shift,margin,ga,gb):
    # Closest points on the two bone axes. Project the violation onto
    # their four endpoints with the same barycentric interpolation weights.
    u0=a[i+1,0]-a[i,0];u1=a[i+1,1]-a[i,1];u2=a[i+1,2]-a[i,2]
    axis_x=b[j+1,0]-b[j,0];axis_y=b[j+1,1]-b[j,1];axis_z=b[j+1,2]-b[j,2]
    # Stop each capsule partway up the rounded fingertip. Keep a full-size
    # radius here so parallel distal links cannot leak through the tapered end.
    f1=f2=1.
    if (i-1)%4==2:
        f=max(.81,1.-4.2/(u0*u0+u1*u1+u2*u2+1.e-8)**.5)
        f1=f;u0*=f;u1*=f;u2*=f
    if (j-1)%4==2:
        f=max(.81,1.-4.2/(axis_x*axis_x+axis_y*axis_y+axis_z*axis_z+1.e-8)**.5)
        f2=f;axis_x*=f;axis_y*=f;axis_z*=f
    w0=a[i,0]-b[j,0]-shift[0];w1=a[i,1]-b[j,1]-shift[1];w2=a[i,2]-b[j,2]-shift[2]
    aa=u0*u0+u1*u1+u2*u2+1e-8;bb=u0*axis_x+u1*axis_y+u2*axis_z;cc=axis_x*axis_x+axis_y*axis_y+axis_z*axis_z+1e-8
    dd=w0*u0+w1*u1+w2*u2;ee=w0*axis_x+w1*axis_y+w2*axis_z
    s=min(1.,max(0.,(bb*ee-cc*dd)/max(1e-7,aa*cc-bb*bb)))
    t=(bb*s+ee)/cc
    if t<0.:t=0.;s=max(0.,min(1.,-dd/aa))
    if t>1.:t=1.;s=max(0.,min(1.,(bb-dd)/aa))
    dx=w0+s*u0-t*axis_x;dy=w1+s*u1-t*axis_y;dz=w2+s*u2-t*axis_z
    l2=dx*dx+dy*dy+dz*dz
    if l2>720:return 0.
    l=max(1e-5,l2**.5)
    ai=(i-1)%4;bj=(j-1)%4
    gap=radius(i-ai,ai,s,ra)+radius(j-bj,bj,t,rb)+margin-l
    if gap<=0:return 0.
    for c in range(3):
        q=-2.*gap/l*(dx if c==0 else dy if c==1 else dz)
        ga[i,c]+=q*(1-s*f1);ga[i+1,c]+=q*s*f1
        gb[j,c]-=q*(1-t*f2);gb[j+1,c]-=q*t*f2
    return gap*gap

@njit(cache=True)
def shell(x,planes,g,grad,other=False):
    ret=0.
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
            ret+=best
            p=planes[which]
            for u in (0,1):
                j=i+u
                depth=r*(.80 if u==1 and k==2 else 1.)+.97+p[3]-(p[0]*x[j,0]+p[1]*x[j,1]+p[2]*x[j,2])
                if depth<=0:continue
                for m in range(3):grad[j,m]-=2*depth*p[m]
    return ret

@njit(cache=True)
def check(x,r,planes):
    zeros=np.zeros(3)
    grad=np.zeros_like(x);loss=0.
    for i in range(len(x)):
        a=x[i];ga=grad[i]
        for d in range(5):
            for e in range(d):
                for k in range(3):
                    for l in range(3):
                        loss+=penalty(a,a,4*d+k+1,4*e+l+1,r,r,zeros,1.05,ga,ga)
        loss+=shell(a,planes,r,ga)
    return loss,grad
