"""Sample varying-radius capsules on landmarks geometry. No evaluation labels or frame-specific rules."""
import numpy as np
from numba import njit
from pathlib import Path
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
def layout():
    # Joint records, extended with wrist-relative hand points and a moving torso axis.
    info=[];groups={}
    def group(name,k,l,xr):
        groups[name]=[]
        for x,r in xr:
            groups[name].append(len(info))
            info.append((k,l,x,r*.001))
    for s in range(2):
        a=6+4*s;h=14+4*s;f=22+22*s
        group(('a',s),a,a+1,[(0,70),(.16,68),(.31,60),(.46,58),(.61,54),(.75,49),(.88,47),(1,47)])
        group(('f',s),a+1,a+2,[(.115,48),(.23,52),(.36,51),(.49,45),(.62,41),(.74,38),(.86,36),(1,29)])
        group(('hand',s),f,f,[])
        for j in [21,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]:
            groups['hand',s].append(len(info))
            rad= .039 if j==21 else (.016 if j%4 else .011)
            info.append((f+j,f+j,0.,rad))
        group(('t',s),h,h+1,[(0,73),(.09,85),(.165,89),(.255,87),(.345,84),(.44,80),(.535,76),(.63,71),(.715,66),(.81,60),(.90,57),(1,57)])
        group(('l',s),h+1,h+2,[(.1,53),(.2,60),(.29,63),(.38,66),(.47,62),(.56,55),(.65,51),(.74,46),(.83,41),(.91,37),(1,39)])
        group(('shoe',s),h+2,h+3,[(.12,57),(.44,58),(.7,57),(1,56)])
    group('core',0,2,[(-.065,119),(.07,119),(.23,113),(.38,108),(.54,114),(.69,124),(.84,127),(.98,119)])
    group('skull',4,4,[(0,133)])
    for side in range(2):
        group(('flank',side),66+2*side,67+2*side,[(-.05,100),(.12,97),(.30,84),(.51,87),(.70,94),(.86,96),(1,90)])
    pairs=[]
    def link(g,k,extra=.004,w=1.,top=0):
        for i in groups[g][top:]:
            for j in groups[k]:pairs.append((i,j,extra,w))
    for s in range(2):
        for g in ('a','f','hand'):
            for m in (0,1):
                for leg in ('t','l','shoe'):link((g,s),(leg,m),.004 if g!='hand' else .002,1. if g!='hand' else .62)
            for trunk in ['core',('flank',s),('flank',1-s),'skull']:
                link((g,s),trunk,.003,.65,6 if g=='a' else 0)
        for x in ['a','f','hand']:
            if s==0:
                for y in ['a','f','hand']:
                    link((x,0),(y,1),.002 if x==y=='hand' else .002,.40 if x==y=='hand' else .65)
    for x in ['t','l','shoe']:
        for y in ['t','l','shoe']:
            if x==y=='shoe':continue
            link((x,0),(y,1),.002,.75)
    # Forearm vs own digits. Omit the wrist's intentional palm seam.
    for side in range(2):
        for i in groups['f',side][:-1]:
            for j in groups['hand',side][2:]:
                pairs.append((i,j,-.004,.38))
    return np.asarray(info),np.asarray(pairs),groups
@njit(cache=True)
def collision(nodes,info,pairs):
    grad=np.zeros_like(nodes);value=0.
    p=np.zeros((len(info),3));q=np.zeros_like(p)
    for frame in range(len(nodes)):
        for i in range(len(info)):
            a,b,t=int(info[i,0]),int(info[i,1]),info[i,2]
            for d in range(3):
                p[i,d]=(1-t)*nodes[frame,a,d]+t*nodes[frame,b,d];q[i,d]=0.
        for k in range(len(pairs)):
            i,j=int(pairs[k,0]),int(pairs[k,1])
            r=info[i,3]+info[j,3]+pairs[k,2]
            dx=p[i,0]-p[j,0]
            if abs(dx)>=r:continue
            dy=p[i,1]-p[j,1]
            if abs(dy)>=r:continue
            dz=p[i,2]-p[j,2]
            dd=dx*dx+dy*dy+dz*dz
            if dd>=r*r:continue
            dist=np.sqrt(dd+1.e-14)
            pen=dist-r
            w=pairs[k,3]
            value+=pen*pen*w
            fac=2*pen*w/dist
            q[i,0]+=fac*dx;q[j,0]-=fac*dx
            q[i,1]+=fac*dy;q[j,1]-=fac*dy
            q[i,2]+=fac*dz;q[j,2]-=fac*dz
        for i in range(len(info)):
            a,b,t=int(info[i,0]),int(info[i,1]),info[i,2]
            for d in range(3):
                grad[frame,a,d]+=q[i,d]*(1-t);grad[frame,b,d]+=q[i,d]*t
    return value,grad
def arr_unit(x):return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))
def rotate_joint(j,angles,k):
    a,x,c=j[:,k-1],j[:,k],j[:,k+1]
    u=arr_unit(c-a);o=a+np.sum((x-a)*u,axis=-1,keepdims=True)*u
    r=x-o
    return o[:,None]+r[:,None]*np.cos(angles)[None,:,None]+np.cross(u,r)[:,None]*np.sin(angles)[None,:,None]
@njit(cache=True)
def dp(score,e,k,ae,ak):
    n,m=score.shape;value=score[0].copy()
    prev=np.zeros((n,m),np.int32)
    for t in range(1,n):
        best0=value.min()
        nv=np.empty(m)
        for j in range(m):
            best=1e20
            for h in range(m):
                if value[h]-best0>160:continue
                z=value[h]+.12*((ae[h]-ae[j])/.3)**2+.1*((ak[h]-ak[j])/.18)**2
                for d in range(3):
                    z+=((e[t-1,h,d]-e[t,j,d])/.047)**2+((k[t-1,h,d]-k[t,j,d])/.044)**2
                if z<best:best=z;prev[t,j]=h
            nv[j]=score[t,j]+best-best0
        value=nv
    sel=np.empty(n,np.int32);sel[-1]=np.argmin(value)
    for t in range(n-1,0,-1):sel[t-1]=prev[t,sel[t]]
    return sel
def seed(nodes,info,pairs,groups):
    # Evaluate coupled elbow / knee swivels, pick a temporally coherent branch before continuous refinement.
    n=len(nodes)
    ae,ak=np.meshgrid(np.deg2rad(np.arange(-60,61,15)),np.deg2rad(np.arange(-36,37,9)))
    ae=ae.flatten();ak=ak.flatten()
    out=np.zeros((n,2,2))
    for side in [0,1]:
        i=7+4*side
        e=rotate_joint(nodes,ae,i);k=rotate_joint(nodes,ak,i+8)
        de=e-nodes[:,None,i];dk=k-nodes[:,None,i+8]
        score=np.sum((de/.108)**2+(dk/.063)**2,axis=-1)+.45*(ae/.60)**2+.35*(ak/.32)**2
        d=arr_unit(nodes[:,10]-nodes[:,6])*(2*side-1)
        lateral=((k-nodes[:,None,i+7])*d[:,None]).sum(-1)
        crouch=np.clip((.86-nodes[:,0,2])/.39,0,1)
        score+=np.maximum(0.,(.060*crouch[:,None]-.04-lateral)/.037)**2
        active=set(groups['a',side]+groups['f',side]+groups['l',side]+groups['t',side])
        subset=np.array([r for r in pairs if int(r[0]) in active or int(r[1]) in active])
        for m in range(len(ae)):
            q=nodes.copy();q[:,i]=e[:,m];q[:,i+8]=k[:,m]
            score[:,m]+=framecost(q,info,subset)/.021**2
        best=dp(score,de,dk,ae,ak)
        out[:,side]=np.column_stack((ae[best],ak[best]))
    return smooth(out,.72,axis=0,mode='nearest')
@njit(cache=True)
def framecost(nodes,info,pairs):
    v=np.zeros(len(nodes))
    p=np.zeros((len(info),3))
    for frame in range(len(nodes)):
        for i in range(len(info)):
            a,b,t=int(info[i,0]),int(info[i,1]),info[i,2]
            for d in range(3):p[i,d]=(1-t)*nodes[frame,a,d]+t*nodes[frame,b,d]
        for k in range(len(pairs)):
            i,j=int(pairs[k,0]),int(pairs[k,1])
            r=info[i,3]+info[j,3]+pairs[k,2]
            dx=p[i,0]-p[j,0]
            if abs(dx)>r:continue
            dy=p[i,1]-p[j,1]
            if abs(dy)>r:continue
            dz=p[i,2]-p[j,2]
            d=dx*dx+dy*dy+dz*dz
            if d<r*r:v[frame]+=pairs[k,3]*(r-np.sqrt(d))**2
    return v
