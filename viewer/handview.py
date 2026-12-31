"""Orthographic close-ups of measured joint chains and collision proxies.
Camera and framing use only the shared scene focus and object geometry.
Rasterization and directional shading.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
import numpy as np
import cv2 as cv
from numba import njit
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)

@njit(cache=True)
def _capsule(buf,a,b,r,mat):
    """Front intersection of parallel camera rays with the barrel and spherical ends."""
    h,w=buf.shape[:2]
    l=max(0,int(min(a[0],b[0])-r-1));u=min(w,int(max(a[0],b[0])+r+2))
    t=max(0,int(min(a[1],b[1])-r-1));d=min(h,int(max(a[1],b[1])+r+2))
    dx=b[0]-a[0];dy=b[1]-a[1];dz=b[2]-a[2]
    dd=dx*dx+dy*dy
    length2=dd+dz*dz
    rr=r*r
    for j in range(t,d):
        y=j+.5-a[1]
        for i in range(l,u):
            x=i+.5-a[0]
            best=-1.e7
            param=0.
            # The entry point on a cylindrical surface can lie outside
            # the range suggested by an image-plane closest point.
            if dd>1.e-8:
                cross=x*dy-y*dx
                q=dd*rr-cross*cross
                if q>=0.:
                    h0=np.sqrt(q/length2)
                    k=(x*dx+y*dy+dz*h0)/dd
                    if 0.<=k<=1.:
                        best=dz*k+h0
                        param=k
            q=rr-x*x-y*y
            if q>0.:
                z=np.sqrt(q)
                if z>best:best=z;param=0.
            q=rr-(x-dx)**2-(y-dy)**2
            if q>0.:
                z=dz+np.sqrt(q)
                if z>best:best=z;param=1.
            if best+a[2]<=buf[j,i,0]:continue
            buf[j,i,0]=best+a[2]
            buf[j,i,1]=(x-dx*param)/r
            buf[j,i,2]=(y-dy*param)/r
            buf[j,i,3]=(best-dz*param)/r
            buf[j,i,4]=mat
            buf[j,i,5]=param

@njit(cache=True)
def _tris(buf,p,ns,tri,mat):
    h,w=buf.shape[:2]
    for f in tri:
        i,j,k=f
        x,y,z=p[i]
        a=p[j,0]-x;b=p[j,1]-y;c=p[k,0]-x;d=p[k,1]-y
        det=a*d-b*c
        if abs(det)<.0001:continue
        l=max(0,int(min(x,p[j,0],p[k,0])))
        u=min(w,int(max(x,p[j,0],p[k,0]))+1)
        t=max(0,int(min(y,p[j,1],p[k,1])))
        v=min(h,int(max(y,p[j,1],p[k,1]))+1)
        for yy in range(t,v):
            for xx in range(l,u):
                r=((xx+.5-x)*d-(yy+.5-y)*c)/det
                s=(a*(yy+.5-y)-b*(xx+.5-x))/det
                q=1.-r-s
                if min(r,s,q)<-1.e-6:continue
                depth=q*z+r*p[j,2]+s*p[k,2]
                if depth<buf[yy,xx,0]:continue
                buf[yy,xx,0]=depth
                for dim in range(3):
                    buf[yy,xx,dim+1]=ns[i,dim]*q+ns[j,dim]*r+ns[k,dim]*s
                buf[yy,xx,4]=mat
                buf[yy,xx,5]=0.

@njit(cache=True)
def _shade(buf,image,lights,palette,scale):
    h,w=image.shape[:2]
    for j in range(h):
        for i in range(w):
            m=int(buf[j,i,4])
            if not m:
                r=max(0.,1.-((i/w-.5)*1.56)**2-((j/h-.5)*1.63)**2)**2
                image[j,i,0]=30+27*r;image[j,i,1]=20+19*r;image[j,i,2]=12+10*r
                continue
            z=buf[j,i,0]
            x=buf[j,i,1];y=buf[j,i,2];n=buf[j,i,3];progress=buf[j,i,5]
            norm=1./np.sqrt(x*x+y*y+n*n+1.e-9)
            x*=norm;y*=norm;n*=norm
            if n<0:x=-x;y=-y;n=-n
            # Near-field occlusion from the visible surface, falling off in world units.
            shade=0.
            for a in range(len(lights)):
                dx=lights[a,0];dy=lights[a,1]
                jj=j+dy;ii=i+dx
                if not (0<=jj<h and 0<=ii<w):continue
                dz=buf[jj,ii,0]-z
                if dz<-.013*scale or dz>.053*scale:continue
                p=dx*x+dy*y+dz*n
                if p>0.:
                    d2=dx*dx+dy*dy+dz*dz
                    shade+=p/np.sqrt(d2+1.)*max(0.,1.-d2/(.044*scale)**2)
            ao=max(.40,1.-1.75*shade/len(lights))
            key=max(0.,-.49*x-.68*y+.543*n)
            edge=max(0.,.825*x-.533*y-.15*n)
            fill=max(0.,-.84*x+.50*y-.14*n)
            shine=max(0.,-.278*x-.387*y+.880*n)
            rim=(1.-min(1.,n))**3
            value=.44+.60*key+.27*edge+.12*fill-.046*y
            spec=15*shine**21+22*edge**3+13*rim
            if m==7 or m==8:
                spec=54*shine**34+33*edge**3+22*rim
                value=.50+.49*key+.29*edge+.10*fill
                if m==8:
                    # A continuous metallic reflection runs along the curved shaft.
                    spec+=29*max(0.,.6*x-.24*y+.76*n)**22
            if m==1 or m==2:
                # A shallow crease makes the junction between consecutive phalanges visible.
                value*=.95+.05*min(1.,progress*8.,(1.-progress)*8.)
            for c in range(3):
                col=palette[m,c]
                light=spec
                if c==0:light+=22*edge+9*rim
                if c==1:light+=11*edge+5*rim
                if c==2:light+=6*key
                image[j,i,c]=min(255.,max(0.,(col*value+light)*ao))
