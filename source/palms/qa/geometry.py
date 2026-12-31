"""landmarks triangle geometry only. No rasterization, image loading or movie imports.
The classify-through-hits definitions below match the frozen landmarks diagnostic.
The body placements reproduce finger_studio.py in direct world coordinates.
"""
from pathlib import Path
import numpy as np
from numba import njit
from finger_studio import (norm,cross,ball,band,trunk,pelvis,skull,visor,
    upper,lower,thigh,shin,shoe,vest,dark,joints,white,teal,orange,light,
    _hand_basis,_articulate,_orthogonal,mesh,_ix,_frac,_palm_rows,_tx,_ty,_palm_tri)
def get(J,yaw,hands,roll=True):
    names=['trunk','pelvis','neck','head','visor']
    for l,side in enumerate('LR'):
        z='ear earpad sensor cap shoulder upper elbow forearm band wrist'.split()
        if _hand_basis(hands[l]) is not None:
            z+=['palm','thumbbase']
            for d in 'TIMRP':z+=[d+str(g) for g in range(6)]
        else:z+=['mitten']
        z+='hip thigh thighband knee shin shinband ankle shoe sole'.split()
        names += [side+'.'+m for m in z]
    items={}
    F=np.array([-np.sin(yaw),np.cos(yaw),0.])
    U=np.array([0.,0.,1.]);X=cross(F,U)
    def place(shape,o,z,x,dim,color):
        ax=norm(z)
        if ax@ax<.5:raise ValueError('Collapsed segment')
        ay=cross(ax,x)
        if ay@ay<1.e-8:ay=cross(ax,_orthogonal(ax))
        ay=norm(ay); xx=cross(ay,ax)
        pos,_,tri=mesh(shape)
        items[names[len(items)]]=((pos*dim)@np.stack((xx,ay,ax))+o,tri)
    def palm(p,radial,up,gauge):
        k=p[[17,13,9,5]]
        edge=(1.-_frac)*k[_ix]+_frac*k[_ix+1]
        t,width,depth=_palm_rows[:,:3].T[:,:,None,None]
        thick=cross(up,radial)
        points=p[0]+t*(edge-p[0])+gauge*(width*_tx[:,None]*radial+depth*_ty[:,None]*thick)
        items[names[len(items)]]=(points.reshape(-1,3),_palm_tri)
    def blob(o,r,c,axis=U,x=X):place(ball,o,axis,x,r,c)
    def link(profile,a,b,c,x=X):
        z=b-a
        place(profile,a,z,x,(1.,1.,max(.025,float(np.sqrt(z@z)))),c)
    def cuff(a,b,f,r,l,c):
        z=b-a
        place(band,a+z*f,z,X,(r,r,l),c)
    P,sp,C,N,H,T=J[:6]
    f=norm(T-H); Hx=norm(cross(f,U)); Hu=cross(Hx,f)
    link(trunk,P,C,vest)
    place(pelvis,P,.66*U+.34*norm(C-P),X,(1,1,.21),dark)
    # Torso and pelvis are independently oriented.
    # Collar, sensor visor, and chin
    blob(.52*N+.48*H,(.059,.059,.091),joints,H-N)
    place(skull,H,Hu,Hx,(1,1,.127),white)
    place(visor,H+.012*Hu+.005*f,Hu,Hx,(1,1,.038),joints)
    for sign,color,k,l in [(-1,teal,6,14),(1,orange,10,18)]:
        S,E,W,M=J[k:k+4];hip,K,A,foot=J[l:l+4]
        blob(H+.097*sign*Hx+.008*Hu,(.026,.026,.012),dark,Hx,Hu)
        blob(H+.109*sign*Hx+.008*Hu,(.017,.017,.004),color,Hx,Hu)
        blob(H+.103*f+.006*Hu+.028*sign*Hx,(.017,.017,.011),light,f,Hx)
        blob(H+.113*f+.006*Hu+.028*sign*Hx,(.011,.011,.007),dark,f,Hx)
        blob(S,(.069,.071,.067),joints)
        link(upper,S,E,color)
        blob(E,(.045,.044,.046),joints)
        link(lower,E,W,color)
        cuff(E,W,.871,.0325,.012,joints)
        blob(W,.026,joints)
        points=None if hands is None else hands[0 if sign<0 else 1]
        basis=_hand_basis(points)
        if basis is not None:
            _articulate(points,basis,color,place,palm)
        else:
            d=M-W if np.isfinite(M).all() else W-E
            d=norm(d if d@d>1.e-9 else W-E)
            blob(W+.041*d,(.035,.021,.053),light,d,X)
        blob(hip,.067,joints);link(thigh,hip,K,color)
        cuff(hip,K,.165,.086,.020,dark)
        blob(K,.055,joints);link(shin,K,A,color)
        cuff(K,A,.86,.036,.013,dark)
        blob(A,.038,joints)
        # Foot axis follows toe, raised and rolled in swing.
        footaxis=norm((foot-A)*[1,1,0]+U*max(0.,(A[2]-.085)*.26))
        if roll:
            along=(foot-A)*[1,1,0]
            tilt_angle=np.clip(np.arctan2(A[2]-foot[2],np.linalg.norm(along))-np.arctan2(.046,.159),-.14,.5)
            footaxis=norm(along)*np.cos(tilt_angle)-U*np.sin(tilt_angle)
        link(shoe,A-.016*U,A-.016*U+.161*footaxis,dark,cross(footaxis,U))
        sole_up=norm(cross(cross(footaxis,U),footaxis))
        blob(A+.073*footaxis-.055*sole_up,(.056,.125,.024),joints,sole_up,cross(footaxis,U))
    assert len(items)==len(names)
    return items

def classify(n):
    if '.' not in n:return ('-',n,0)
    side,t=n.split('.')
    if len(t)==2 and t[-1].isdigit():return side,'finger',t[0]
    if t=='thumbbase':return side,'base','T'
    if t in ['shoe','sole','ankle']:t='foot'
    if t in ['thighband']:t='thigh'
    if t=='shinband':t='shin'
    if t=='band':t='forearm'
    return side,t,0
arms={'finger','base','palm','wrist','forearm','elbow','upper','mitten'}
legs={'thigh','knee','shin','foot'}
detail={'finger','base','palm','mitten'}
def cat(x,y):
    l,t,i=classify(x);r,u,j=classify(y)
    if l=='-':
        if t in ['trunk','pelvis'] and u in arms-{'upper'}:return 'arm_core'
        if t=='trunk' and u in {'knee','shin','foot'}:return 'knee_core'
        if t in ['head','visor'] and u in arms|legs:return 'head_limb'
    if t in arms and u in legs or u in arms and t in legs:
        return 'hand_leg' if t in detail or u in detail else 'arm_leg'
    if l==r and t==u=='finger' and i!=j:
        return 'digit' if int(x[-1])>=2 or int(y[-1])>=2 else 'root'
    if l==r and t=='palm' and u=='finger' and int(y[-1])>=3:return 'finger_palm'
    if l==r and t=='forearm' and u in {'finger','palm'}:return 'hand_forearm'
    if l!=r and t in arms and u in arms:return 'hands' if t in detail and u in detail else 'cross_arms'
    if l!=r and t in legs and u in legs:return 'cross_legs'
    if l==r and t=='thigh' and u=='foot':return 'thigh_foot'
    return ''
@njit
def crosses(p,q,a,b,c):
    # Interior-only segment through a triangle with non-parallel plane.
    x,y,z=q[0]-p[0],q[1]-p[1],q[2]-p[2]
    u,v,w=b[0]-a[0],b[1]-a[1],b[2]-a[2]
    f,g,h=c[0]-a[0],c[1]-a[1],c[2]-a[2]
    m,n,o=y*h-z*g,z*f-x*h,x*g-y*f
    det=u*m+v*n+w*o
    if abs(det)<1e-16:return -1.
    e1,e2,e3=p[0]-a[0],p[1]-a[1],p[2]-a[2]
    k=(e1*m+e2*n+e3*o)/det
    if k<=1e-6 or k>=.999999:return -1.
    i,j,l=e2*w-e3*v,e3*u-e1*w,e1*v-e2*u
    t=(x*i+y*j+z*l)/det
    if t<=1e-6 or k+t>=.999999:return -1.
    frac=(f*i+g*j+h*l)/det
    if .000001<frac<.999999:return frac
    return -1.
@njit
def scan(a,at,al,ah,b,bt,bl,bh):
    for i in range(len(at)):
        for j in range(len(bt)):
            if ah[i,0]<bl[j,0] or al[i,0]>bh[j,0] or ah[i,1]<bl[j,1] or al[i,1]>bh[j,1] or ah[i,2]<bl[j,2] or al[i,2]>bh[j,2]:continue
            for k in range(3):
                z=crosses(a[at[i,k]],a[at[i,(k+1)%3]],b[bt[j,0]],b[bt[j,1]],b[bt[j,2]])
                if z>0:return i,j,k,z
                z=crosses(b[bt[j,k]],b[bt[j,(k+1)%3]],a[at[i,0]],a[at[i,1]],a[at[i,2]])
                if z>0:return i,j,k+3,z
    return -1,-1,-1,-1.
@njit
def bounds(v,t):
    lo=np.empty((len(t),3));hi=np.empty_like(lo)
    for i in range(len(t)):
        for k in range(3):
            a,b,c=v[t[i,0],k],v[t[i,1],k],v[t[i,2],k]
            lo[i,k]=min(a,b,c);hi[i,k]=max(a,b,c)
    return lo,hi
def hits(parts):
    names=list(parts);lo=np.array([v.min(0) for v,t in parts.values()]);hi=np.array([v.max(0) for v,t in parts.values()])
    both=(lo[:,None,:]<=hi[None,:,:]).all(-1)
    pairs=np.array(np.where(np.triu(both&both.T,1))).T
    cache={}
    for l,r in pairs:
        x=names[l];y=names[r];label=cat(x,y)
        if not label:continue
        for n in (x,y):
            if n not in cache: cache[n]=(*parts[n],*bounds(*parts[n]))
        i,j,k,f=scan(*cache[x],*cache[y])
        if i<0:continue
        a,t=parts[x if k<3 else y]
        q=t[i if k<3 else j]
        point=a[q[k%3]]*(1-f)+a[q[(k+1)%3]]*f
        yield (label,x,y,i,j,k,*point)

