"""Intercept the exact studio triangle inputs; no edits to the packaged renderer."""
from pathlib import Path
import numpy as np,sys,cv2 as cv
from numba import njit
D=Path(__file__).resolve().parent;P=D.parent
sys.path.insert(0,str(P))
import finger_studio as fs
cv.setNumThreads(1)
a=np.load(P.parent/'body/pose-body.npz')
b=np.load(P/'pose-landmarks.npz')
J0=a['J'];J=b['J'];H=b['hands'];s=b['status'];yaw=b['yaw']
idx=[]  # No separate demo subset is needed for the landmarks foot scan.
studio=fs.Studio(112,140)
def get(i,mode=5):
    j=J[i] if mode==5 else J0[i]
    h=H[i].copy()
    if mode==4:h=None
    if mode==45:h+= (J0[i,[8,12]]-J[i,[8,12]])[:,None]
    names=['trunk','pelvis','neck','head','visor']
    for l,side in enumerate('LR'):
        z='ear earpad sensor cap shoulder upper elbow forearm band wrist'.split()
        if h is not None and fs._hand_basis(h[l]) is not None:
            z+=['palm','thumbbase']
            for d in 'TIMRP':z+=[d+str(g) for g in range(6)]
        else:z+=['mitten']
        z+='hip thigh thighband knee shin shinband ankle shoe sole'.split()
        names += [side+'.'+m for m in z]
    items={}
    def collect(scene,zbuf,v,norm,tri,col):
        name=names[len(items)]
        items[name]=((v-origin)@basis/scale,tri)
    def intercept(scene,mat,uv,scl):
        nonlocal basis,origin,scale
        basis=mat;origin=uv(np.zeros(3));scale=scl
        return oldpaint(scene,mat,uv,scl)
    oldfaces=fs.faces;oldpaint=fs._paint
    basis=origin=scale=None
    fs.faces=collect;fs._paint=intercept
    try:studio.render(j,yaw[i],hands=h)
    finally:fs.faces=oldfaces;fs._paint=oldpaint
    assert len(names)==len(items),(i,len(items),len(names))
    for l,side in enumerate('LR'):
        assert np.linalg.norm(items[side+'.wrist'][0].mean(0)-j[8+l*4])<1.e-8
        if side+'.T0' in items: assert np.linalg.norm(items[side+'.I0'][0].mean(0)-h[l,5])<1.e-8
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
def run(modes,ids,out):
    import csv,time,collections
    with (D/out).open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow('mode demo frame class part1 part2 tri1 tri2 edge x y z'.split())
        for mode in modes:
            start=time.time();stats=collections.Counter()
            for pos,i in enumerate(ids):
                found=set()
                for row in hits(get(i,mode)):
                    found.add(row[0]);w.writerow([mode,idx.index(i) if i in idx else -1,i,*row])
                stats.update(found)
            stream.flush();print(mode,stats,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    run([5],range(len(J)),'full.csv')
