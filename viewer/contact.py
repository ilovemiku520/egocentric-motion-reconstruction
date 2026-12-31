"""Bounded cosmetic skin deformation for WebXR hand surfaces near an estimated round shaft.
Inputs are world metres. No trajectory, frame index, annotation or object transform is changed.
"""
import numpy as np
from skin import labels, edges, F, distance, norm, dot, unit

# One-ring adjacency for smoothing scalar displacements only, no remeshing.
_pairs = np.concatenate((edges,edges[:,::-1]))
_z = np.bincount(_pairs[:,0],minlength=len(labels))
_ids = tuple(np.flatnonzero(labels==d) for d in (1,2))

def _ease(q):
    t=np.clip(q,0.,1.)
    return t*t*(3-2*t)

def _edge(v,a,b,r,idx):
    # Closest point on each edge projected into the shaft cross-section.
    # Endpoint corrections cover the two spherical caps of the finite rod.
    axis=unit(b-a)
    p=v[idx[:,0]]-a
    e=v[idx[:,1]]-v[idx[:,0]]
    ep=e-(e@axis)[:,None]*axis
    t=np.clip(-dot(p,ep)/np.maximum(dot(ep,ep),1e-20),0.,1.)
    for cap in (np.zeros(3),b-a):
        c=np.clip(dot(cap-p,e)/np.maximum(dot(e,e),1e-20),0.,1.)
        h=(p+e*t[:,None])@axis
        use=h<0 if not np.any(cap) else h>norm(b-a)
        t=np.where(use,c,t)
    dx=p+t[:,None]*e
    dx-=np.clip(dx@axis,0.,norm(b-a))[:,None]*axis
    return norm(dx)-r,unit(dx),t

def _pad(v,h,a,b,r,g,n):
    u=np.zeros(len(v))
    lower=np.full(len(v),-1.)
    direction=np.zeros_like(v)
    for j,ids in enumerate(_ids):
        # Restrict attraction to the physical distal pad region.
        tip=h[4*(j+1)]; joint=h[4*(j+1)-1]
        bone=tip-joint
        local=v[ids]-joint
        depth=(local@bone)/max(dot(bone,bone),1e-12)
        keep=_ease((depth-.01)/.32)*_ease((.025-norm(v[ids]-tip))/.006)
        q=g[ids]
        q0=np.min(q+.025*(1-keep))
        gain=_ease((.0026-q0)/.0011)
        if gain==0:continue
        # Soft support centre avoids switching to a different mesh vertex as the grip rolls.
        w=np.exp(np.clip((q0-q)/.0005,-50.,10.))*keep
        w/=max(w.sum(),1e-12)
        press=unit(w@n[ids])
        centre=w@v[ids]
        src=v[ids]-centre
        envelope=np.exp(-dot(src,src)/(.0105**2))*keep
        alignment=n[ids]@press
        envelope*=_ease((alignment-.12)/.55)
        # Move the unloaded pad locally into a virtual stop, then enforce the shaft as obstacle.
        load=np.clip(1.9*q0+.00045,0.,.0022)*gain
        u[ids]=-load*envelope
        direction[ids]=unit(.85*press+.15*n[ids])
        # Smallest outward displacement along the blended compressive direction to land on the cylinder.
        z=unit(b-a)
        p=v[ids]-a
        y=p-(p@z)[:,None]*z
        axis=direction[ids]
        transverse=axis-z*(axis@z)[:,None]
        denom=dot(transverse,transverse)
        b0=dot(y,transverse)
        disc=b0*b0-denom*(dot(y,y)-(r+.000012)**2)
        bound=(-b0+np.sqrt(np.maximum(disc,0.)))/np.maximum(denom,1.e-10)
        ok=(disc>0)&(alignment>.1)&((p@z)>.002)&((p@z)<norm(b-a)-.002)
        lower[ids[ok]]=bound[ok]
    # Smooth the deformation, keeping loaded points on the obstacle boundary.
    raw=u.copy()
    u=np.maximum(u,lower)
    for _ in range(5):
        avg=np.bincount(_pairs[:,0],u[_pairs[:,1]],minlength=len(u))/_z
        u=np.maximum(.37*raw+.63*avg,lower)
    return v+direction*u[:,None]

def deform(v,h,a,b,r):
    """Return new vertices, without modifying the inputs. Designed for a nearby side grip."""
    v=np.asarray(v,float);h=np.asarray(h,float)
    a,b,r=np.asarray(a,float),np.asarray(b,float),float(r)
    if v.shape!=(len(labels),3) or h.shape!=(21,3) or r<=0 or norm(b-a)<1e-6:
        raise ValueError("Invalid hand or object")
    if not np.isfinite(v).all() or not np.isfinite(h).all():raise ValueError("Invalid hand")
    g,n=distance(v,a,b,r)
    x=_pad(v,h,a,b,r,g,n)
    g,n=distance(x,a,b,r)
    x+=np.maximum(.000007-g,0.)[:,None]*n
    # Project opposing edges. Triangle interiors are checked independently by measure().
    mask=(g<.005)
    E=edges[mask[edges[:,0]]|mask[edges[:,1]]]
    for _ in range(9):
        gap,normal,t=_edge(x,a,b,r,E)
        active=gap<.000003
        if not active.any():break
        i=E[active]
        delta=(.000008-gap[active])[:,None]*normal[active]
        w=np.stack([1.-t[active],t[active]],1)
        step=(w/np.maximum((w*w).sum(1,keepdims=True),1e-8))[:,:,None]*delta[:,None,:]
        acc=np.zeros_like(x)
        np.add.at(acc,i.ravel(),step.reshape(-1,3))
        acc/=np.bincount(i.ravel(),minlength=len(x)).clip(min=1)[:,None]
        x+=acc
    return x

def _face(v,a,b,r,idx):
    # Additional face interior cases: axis piercing plane and endpoints projecting onto it.
    p=v[idx[:,0]];e=v[idx[:,1]]-p;f=v[idx[:,2]]-p
    normal=unit(np.cross(e,f))
    height=dot(a-p,normal)
    dh=normal@(b-a)
    t=np.clip(np.divide(-height,dh,out=np.zeros_like(height),where=abs(dh)>1e-14),0.,1.)
    d=a+t[:,None]*(b-a)-p
    c1=dot(np.cross(d,f),normal);c2=dot(np.cross(e,d),normal)
    interior=(c1>=0)&(c2>=0)&(c1+c2<=norm(np.cross(e,f)))
    return np.where(interior,abs(height+t*dh)-r,np.inf)

def _bary(n=7):
    # Centroids of n^2 equal-area triangles.
    return np.array([[(3*i+k)/(3*n),(3*j+k)/(3*n),1.-(3*(i+j)+2*k)/(3*n)]
                     for k in (1,2) for i in range(n) for j in range(n+1-i-k)])
_quad=_bary()

def measure(v,a,b,r):
    """Thumb and index minimum triangle clearance [mm], sampled near-contact area [mm²]."""
    v=np.asarray(v,float)
    g,_=distance(v,a,b,r)
    result={k:[] for k in ('gap_mm','area10','area20','area50')}
    for d in [1,2]:
        m=labels==d
        E=edges[m[edges].all(1)]
        G=F[m[F].all(1)]
        near=g[m].min()+.015
        E=E[g[E].min(1)<near]
        G=G[g[G].min(1)<near]
        gap=min(_edge(v,a,b,r,E)[0].min(),_face(v,a,b,r,G).min())
        result['gap_mm'].append(1000*gap)
        tri=v[G[g[G].min(1)<.006]]
        area=.5*norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))*1e6
        pts=(_quad@tri).reshape(-1,3)
        rho=distance(pts,a,b,r)[0].reshape(len(tri),len(_quad))
        for k in (10,20,50):
            result['area'+str(k)].append(float(area@((rho>=0)&(rho<=k*.00001)).mean(1)))
    return {k:np.array(v) for k,v in result.items()}

