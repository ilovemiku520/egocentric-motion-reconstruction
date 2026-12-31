"""Full-sequence hand IK with local hinges, explicit thumb opposition and contact barriers.
Run from source. Distances in millimetres except in clearance body barrier (metres)."""
from pathlib import Path
import sys,os,time
import numpy as np
import torch as t
from scipy.optimize import minimize
import hand_barrier as barriers
P=Path(__file__).resolve().parent
V=P.parent/'clearance'
sys.path.insert(0,str(V))
import contact as body
t.set_num_threads(1)
t.set_default_dtype(t.float64)
def T(x):return t.as_tensor(np.ascontiguousarray(x),dtype=t.float64)
def sq(x):return x.square().sum()
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(norm(x)[...,None],1e-10)
data=dict(np.load(V/'pose-clearance.npz'))
a=np.load(P/'palm/palm.npz')
valid=data['status']>0;I,S=np.where(valid);n=len(I)
assert np.array_equal(a['status'],data['status'])
ax=a['axes'][valid]
j=data['J'];w=j[I,8+4*S]
h=data['hands'][valid];ref=(h-w[:,None])*1000.
orig=np.load(P.parent/'landmarks/pose-landmarks.npz')['hands'][valid]
raw=(orig-orig[:,:1])*1000
# Preserve measured fingertip targets and fit a single set of five rigid chains.
lengths=np.median(norm(np.diff(raw[:,1:].reshape(-1,5,4,3),axis=2)),0)
base=np.array([[30.,32.,15.5],[33.2,97.,2.1],[10.9,94.,-2.1],[-11.75,88.5,-2.1],[-32.35,77.,2.1]])
assert np.allclose(base[1:].mean(0)[[0,2]],0.)
rest=np.zeros((21,3));rest[1::4]=base
g=barriers.casing(rest)
planes=barriers.supports(rest,np.eye(3),g)
A=T(ax);target=T(.68*ref[:,1:]+.32*raw[:,1:])
dir_cam=unit(w-data['cam'][I])
ray=T(dir_cam[:,None]);lens=T(lengths[:,:,None]);roots=T(base[:,None])
confidence=T(np.choose(data['status'][valid],[0,.42,.7,1.])[:,None,None])
# Select exactly consecutive observations from each side. No interpolation across missing data.
idmap=np.full(valid.shape,-1);idmap[valid]=np.arange(n)
cont=valid[1:] & valid[:-1]
prev,cur=idmap[:-1][cont],idmap[1:][cont]
trip=cont[1:] & cont[:-1]
pre,mid,post=[idmap[k:k+len(trip)][trip] for k in range(3)]
info,pairs,gr=body.layout()
keep=set(gr['hand',0]+gr['hand',1])
pairs=np.array([r for r in pairs if r[0] in keep or r[1] in keep])
axis=unit(j[:,10]-j[:,6])
nodes=np.zeros((len(j),70,3));nodes[:,:22]=j
nodes[:,66:68]=j[:,[0,2]]-.071*axis[:,None]
nodes[:,68:70]=j[:,[0,2]]+.071*axis[:,None]
slots=nodes[:,22:66].reshape(len(j),2,22,3)
slots[:]=j[:,[8,12]][:,:,None,:]
slots[:,:,21]=j[:,[9,13]]
weights=T(np.array([[.08,.64,1.30,3.45],[.08,.57,.97,3.55],[.08,.49,.75,1.56],[.08,.49,.75,1.44],[.08,.49,.75,1.12]]).reshape(1,20,1))
neutral=T(np.radians([[20,25,15,12,110],[4,26,43,27,0],[0,27,46,28,0],[-3,29,48,29,0],[-7,30,43,26,0]]))
lo=np.radians([[-30,7,-8,-5,44]]+[[-23,-14,0,0,-14]]*4)
hi=np.radians([[60,78,62,76,164]]+[[23,88,106,77,14]]*4)
# Per-angle scaling reduces conditioning differences between distal and base rotations.
scale=np.array([.52,.52,.86,1.42,1.18])
bounds=np.broadcast_to(np.stack((lo/scale,hi/scale),-1),(n,5,5,2)).reshape(-1,2)
# Detect probable pinches in the input. Couple the thumb to the other fingertips.
sys.path.insert(0,str(P.parent))
import stereo
det=np.load(P.parent/'landmarks/detections.npz')
uv=det['points'][I,:,S][:,:,1:]
dirs=[];camoff=[]
for k in range(2):
    dirs.append(np.nan_to_num(stereo.ray(uv[:,k],k)) @ data['R'][I].transpose(0,2,1))
    origin=data['cam'][I]+(stereo.base @ data['R'][I].transpose(0,2,1) if k else 0.)
    camoff.append(w-origin)
D=T(np.stack(dirs,axis=1))
O=1000*T(np.stack(camoff,axis=1)[:,:,None])
proj=O+T(ref[:,None,1:])
initial_err=t.linalg.vector_norm(proj-D*(D*proj).sum(-1,keepdim=True),dim=-1)
cw=T(np.nan_to_num(det['conf'][I,:,S,2]))[:,:,None]*T(data['status'][valid]>=2)[:,None,None]
cw=cw*(initial_err<46.)/(1.+(initial_err/19.)**2)
obs_weights=cw*T(np.tile([.025,.20,.45,3.8],5))[None,None]
pinch=T(raw[:,4:5]-raw[:,8::4])
pinch_weight=(1.-(t.linalg.vector_norm(pinch,dim=-1)-18.)/40).clamp(0.,1.)
bounds=np.concatenate((bounds.reshape(n,25,2),np.broadcast_to(np.radians([[-23,22],[-17,23]]),(n,2,2))),axis=1).reshape(-1,2)
def forward(q,cmc):
    s,f,b,d,tw=q.unbind(-1)
    v=t.stack((s.sin(),s.cos(),s*0),-1);z=T([0.,0.,1.])
    l=t.stack((-s.cos(),s.sin(),s*0),-1)
    first=f.cos()[...,None]*v+f.sin()[...,None]*z
    bend=tw.cos()[...,None]*(f.cos()[...,None]*z-f.sin()[...,None]*v)+tw.sin()[...,None]*l
    turns=t.stack([b*0,b,b+d],2)[...,None]
    dirs=first[:,:,None]*turns.cos()+bend[:,:,None]*turns.sin()
    # Two bounded CMC rotations about the wrist preserve metacarpal length.
    u,y=cmc.unbind(-1)
    x0,y0,z0=base[0]
    x=x0*u.cos()-y0*u.sin();v=x0*u.sin()+y0*u.cos()
    root=t.stack([x*y.cos()-z0*y.sin(),v,x*y.sin()+z0*y.cos()],-1)
    fixed=t.cat([root[:,None,None],roots[None,1:].expand(n,-1,-1,-1)],1)
    pos=fixed+(dirs*lens).cumsum(2)
    return t.cat([q.new_zeros((n,1,3)),t.cat([fixed,pos],2).reshape(n,20,3)],1)
def cost(x,barrier):
    v=T(x.reshape(n,27)).requires_grad_();q=v[:,:25].reshape(n,5,5)*T(scale)
    cmc=v[:,25:]
    local=forward(q,cmc)
    offset=local@A.transpose(1,2)
    delta=offset[:,1:]-target
    perp=delta-(delta*ray).sum(-1,keepdim=True)*ray
    # Retain image evidence even when the depth of a grasp is ambiguous.
    loss=((perp.square()+.24*delta.square())*confidence*weights).sum()
    loss=loss+sq((q-neutral)*T([17.,6.,6.,8.,12.]))
    loss=loss+sq(26.*(q[:,1:,3]-.65*q[:,1:,2]))
    loss=loss+sq(16.*(q[cur]-q[prev]))+sq(10.*(q[post]-2*q[mid]+q[pre]))
    diff=(q[cur]-q[prev]).abs()
    loss=loss+sq(42.*(diff-T([.26,.55,.69,.57,.38])).relu())
    loss=loss+sq(16*cmc)+sq(22*(cmc[prev]-cmc[cur]))
    proj=O+offset[:,None,1:]
    err=proj-D*(proj*D).sum(-1,keepdim=True)
    loss=loss+2.8*(obs_weights*err.square().sum(-1)).sum()
    vdiff=offset[:,4:5]-offset[:,8::4]-pinch
    loss=loss+1.82*(pinch_weight*vdiff.square().sum(-1)).sum()
    l,dl=barriers.check(local.detach().numpy(),g,planes)
    slots[I,S,:21]=w[:,None]+.001*offset.detach().numpy()
    slots[I,S,21]=w+.001*offset.detach().numpy()[:,[5,9,13,17]].mean(1)*.62
    c,dc=body.collision(nodes,info,pairs)
    dh=dc[:,22:66].reshape(len(j),2,22,3)[I,S,:21]
    t.autograd.backward([loss,local,offset],[None,T(dl)*barrier,T(dh)*min(20.,barrier)*1000])
    return loss.item()+barrier*l+min(20.,barrier)*c*1.e6,v.grad.numpy().ravel()
def save(x,path):
    z=x.reshape(n,27)
    q=z[:,:25].reshape(n,5,5)*scale
    local=forward(T(q),T(z[:,25:])).numpy()
    new=local@ax.swapaxes(1,2)*.001+w[:,None]
    out={k:v.copy() for k,v in data.items()}
    out['hands'][valid]=new
    out['J'][I,9+4*S]=new[:,[5,9,13,17]].mean(1)
    out['angles']=np.full((len(j),2,5,5),np.nan)
    out['angles'][valid]=q
    out['lengths_mm']=lengths
    out['roots_mm']=base
    out['axes']=a['axes']
    out['thumb_cmc']=np.full((len(j),2,2),np.nan)
    out['thumb_cmc'][valid]=z[:,25:]
    assert (new[:,0]==w).all()
    np.savez_compressed(path,**out)
    print(path.name,'delta mm p50/95',np.percentile(norm(new-h)*1000,[50,95]),flush=True)
if __name__=='__main__':
    start=time.time()
    initial=np.tile(neutral.numpy(),(n,1,1))
    x=np.column_stack(((initial/scale).reshape(n,-1),np.zeros((n,2)))).ravel()
    for b,k in [(5.,47),(75.,68),(1300.,72),(25000.,95)]:
        res=minimize(cost,x,jac=True,method='L-BFGS-B',bounds=bounds,args=(b,),options={'maxiter':k,'maxcor':10,'ftol':2.e-11})
        x=res.x
        print('barrier',b,res.message,'evals',res.nfev,round(res.fun),round(time.time()-start,2))
        save(x,P/('rays%d.npz'%b))
