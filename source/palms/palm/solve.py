"""Estimate continuous palm orientations from existing tracks, no skeleton retargeting."""
from pathlib import Path
import os,sys,json
for k in ['OMP','OPENBLAS','MKL','NUMBA','NUMEXPR','BLIS']:os.environ[k+'_NUM_THREADS']='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
def load(path):
    with np.load(ROOT/path,allow_pickle=False) as data:return dict(data)
landmarks=load('landmarks/pose-landmarks.npz');clearance=load('clearance/pose-clearance.npz')
c=load('clearance/model/circular.npz')['hands']
st=clearance['status'];j=clearance['J']
assert np.array_equal(st,landmarks['status'])
ok=st>0
i,s=np.where(ok)
sign=np.array([-1.,1.])[s]
def rel(h):return (h-h[:,:,0,None])[ok]
h5,h6,hc=[rel(h) for h in [landmarks['hands'],clearance['hands'],c]]
def n(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(n(x)[...,None],1.e-10)
def dot(x,y):return (x*y).sum(-1)
def project(x,y):return x-dot(x,y)[...,None]*y
def frame(h):
    u=unit(h[:,[5,9,13,17]].mean(1))
    r=unit(project(h[:,5]-h[:,17],u))
    return np.stack([r,u,np.cross(r,u)],axis=-1)
def col(m,k):return m[:,:,k]
def normal(m):return col(m,2)*sign[:,None]
def T(a):return a.swapaxes(1,2)
def log(x):return Rotation.from_matrix(x).as_rotvec()
def exp(x):return Rotation.from_rotvec(x).as_matrix()
def angle(x,y):return np.degrees(np.arctan2(n(np.cross(x,y)),dot(x,y)))
def rotangle(a,b):return np.degrees(n(log(a@T(b))))
Z,A,C=map(frame,[h5,h6,hc])
f=unit((j[:,[8,12]]-j[:,[7,11]])[ok])
idx=np.full(ok.shape,-1);idx[ok]=np.arange(len(i))
valid=ok[1:]&ok[:-1]
prev,cur=idx[:-1][valid],idx[1:][valid]
assert len(cur)==1189
def cap(m,limit):
    u=col(m,1)
    toward=unit(np.cross(u,f))
    return exp(toward*np.radians(np.maximum(0,angle(u,f)-limit))[:,None])@m
def confidence():
    v=project(h5[:,2],col(Z,1))
    width=n(project(h5[:,5]-h5[:,17],col(Z,1)))*1000
    # Trust the clearance thumb-side estimate if the recorded thumb agrees and the image resolves its sign.
    axis=col(A,0)*np.cos(.88)+normal(A)*np.sin(.88)
    agreement=dot(unit(v),axis)
    q=np.clip((agreement+.34)/.86,0,1)*np.clip(width/35.,.18,1.)*np.clip(n(v)/.021,.2,1.)
    q*=np.choose(st[ok],[0.,.45,.80,1.])
    return q
def solve(strength=.39,limit=71.75,cap_step=53.):
    q=confidence()
    # Local robust rotation average on each uninterrupted track. No propagation across missing hands.
    x=cap(A,limit)
    for it in range(50):
        rv=log(A@T(x));rc=log(C@T(x))
        w=(.42+1.2*q)*np.minimum(1,.80/np.maximum(n(rv),.01))
        wc=(.015+.27*(1-q))*np.minimum(1,.86/np.maximum(n(rc),.01))
        update=w[:,None]*rv+wc[:,None]*rc
        total=w+wc
        edge=log(x[cur]@T(x[prev]))
        e=strength+np.clip((n(edge)-.29)*1.2,0,.9)
        update[prev]+=e[:,None]*edge
        update[cur]-=e[:,None]*edge
        total[prev]+=e;total[cur]+=e
        x=cap(exp(.68*update/total[:,None])@x,limit)
    for _ in range(60):
        delta=log(x[cur]@T(x[prev]))
        need=np.maximum(0,n(delta)-np.radians(cap_step))
        if need.max()<1e-7:break
        w=.38+q
        ratio=w[cur]/(w[prev]+w[cur])
        correction=unit(delta)*need[:,None]
        upd=np.zeros((len(i),3))
        upd[prev]+=correction*ratio[:,None]
        upd[cur]-=correction*(1-ratio)[:,None]
        x=cap(exp(.75*upd)@x,limit)
    return x
def stats(a):
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),max=float(np.max(a)))
def report(x):
    bend=angle(col(x,1),f)
    jump=angle(normal(x)[prev],normal(x)[cur])
    spin=rotangle(x[cur],x[prev])
    worst=cur[np.argmax(jump)]
    result=dict(wrist=stats(bend),normal_jump=stats(jump),rotation=stats(spin),delta_from_clearance=stats(rotangle(x,A)),
        worst_normal=[int(i[worst]),'LR'[s[worst]]],above_72=int(sum(bend>72.)),above_90=int(sum(jump>90.)))
    for t,k in [(579,1),(647,0)]:
        a,b=idx[t-1,k],idx[t,k]
        result[str(t)+'LR'[k]]=dict(normal=float(angle(normal(x)[a],normal(x)[b])),rotation=float(rotangle(x[[a]],x[[b]])[0]))
    return result
def export(x,name):
    axes=np.full((*ok.shape,3,3),np.nan)
    a=x.copy();a[:,:,2]=normal(x)
    axes[ok]=a
    assert np.array_equal(np.isfinite(axes).all((-1,-2)),ok)
    assert np.max(abs(a@T(a)-np.eye(3)))<1.e-8
    assert np.allclose(np.linalg.det(a),sign,atol=1e-8)
    path=P/(name+'.npz')
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,axes=axes,status=st)
    results={tag:report(v) for tag,v in [('clearance',A),('circular',C),(name,x)]}
    (P/(name+'.json')).write_text(json.dumps(results,indent=2)+'\n')
    for tag,r in results.items():print(tag,r,flush=True)
if __name__=='__main__':export(solve(),'palm')

