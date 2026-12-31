"""Right-handed local pose and stereo calibration. All FK and search offsets in mm."""
import numpy as np, sys, csv, json, os, hashlib, time
from pathlib import Path
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
root=D.parent
sys.path[:0]=[str(root),str(root/'interaction'),str(root/'completion'),str(root/'palms')]
import stereo as st
import dynamic,gravity
from prior.complete import fk,lo,hi
from scipy.ndimage import gaussian_filter1d as blur
def data(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
P=data(root/'completion/pose-completion.npz')
O=data(root/'interaction/shaft/object.npz')
F=O['frames'];N=len(F)
H=P['hands'][F,1]
CAM=P['cam'][F]
R=P['R'][F]
a,b,r=[O[j] for j in ['a','b','radius']]
norm=st.mag;dot=st.dot;unit=st.unit
z=unit(b-a)
x=unit(np.cross(z,(a+b)*.5-CAM))
y=np.cross(x,z)
U=np.stack([x,y,z],-1)
S=(H-a[:,None])@U*1000
def world(pt):return a[:,None]+pt@U.swapaxes(-1,-2)*.001
def record(h,friction=.8):
    sim=dynamic.test(O,h,friction=friction)
    return dict(opposed=int(sim['opposed'].sum()),peak_mm=float(np.max(sim['center_error_mm'])))

e=unit(S[:,[4,8]]-S[:,[3,7]])
xy=S[:,[4,8],:2];L=P['lengths_mm'][:2,2]
tau=dot(xy,e[:,:,:2])/dot(e[:,:,:2],e[:,:,:2])
A=S[:,[4,8]]-tau[:,:,None]*e

def retain(dt,di,dz,rot=0,squeeze=0,slide=0,delta=0):
    origin=S[:,[3,4,7,8]].copy()
    offset=np.minimum(tau-.85,np.asarray([dt,di]))
    offset=blur(offset,1.8,axis=0,mode='nearest')
    # Limit rapid change in relative roll near the end of the clip.
    offset=np.minimum(offset,tau+.1)
    origin-=np.repeat(e*offset[:,:,None],2,axis=1)
    origin[:,:,2]+=(dz+slide*np.linspace(-1.,1.,N))[:,None]
    c=A.copy();c[:,:,2]=0
    origin-=squeeze*np.repeat(unit(c),2,axis=1)
    origin=origin@Rotation.from_euler('z',-rot-delta*np.linspace(-1,1,N),degrees=True).as_matrix()
    return origin

def model(opt):
    dt,di,dz,roll,force,slide,delta,tilt0,tilt1=opt
    H0=retain(dt,di,dz,roll,force,slide,delta).reshape(N,2,2,3)
    vec=unit(H0[:,:,1]-H0[:,:,0])
    back=dot(H0[:,:,1,:2],vec[:,:,:2])/dot(vec[:,:,:2],vec[:,:,:2])
    pad=H0[:,:,1]-back[:,:,None]*vec
    tan=vec.copy();tan[:,:,2]=0
    pitch=np.arcsin(-vec[:,:,2])+np.deg2rad([tilt0,tilt1])
    rot=unit(tan)*np.cos(pitch)[:,:,None];rot[:,:,2]=-np.sin(pitch)
    tang=np.stack([back-L,back],2)
    geo=(pad[:,:,None]+rot[:,:,None]*tang[:,:,:,None]).reshape(N,4,3)
    out=H.copy();out[:,[3,4,7,8]]=world(geo);return out

sys.path.insert(0,str(root/'objects'))
from object_fit import T,t,euler,forward,ss,length,gauge,planes,barrier,minimize
from kinematics import arm
from scipy.spatial.transform import Rotation as Rot
scale=np.r_[6.,6.,6.,.045,.045,.045,np.tile([.075,.078,.12,.152,.12],5),.095,.105]
low=np.r_[[-13.]*3,[-.34]*3,lo.ravel(),np.radians([-23,-17])]
high=np.r_[[13.]*3,[.34]*3,hi.ravel(),np.radians([22,23])]
def initial(f):
    return np.c_[np.zeros((len(f),6)),P['angles'][f,1].reshape(len(f),25),P['thumb_cmc'][f,1]]
def pose(f,p):
    ang=p[:,6:31].reshape(-1,5,5);thumb=p[:,31:]
    axes=euler(T(p[:,3:6])).numpy()@P['axes'][f,1]
    goal=P['hands'][f,1,0]+p[:,:3]/1000
    block=P['J'][f,10:14].copy();chest=P['J'][f,2]
    s,el,w=block[:,0],block[:,1],block[:,2]
    axis=unit(goal-chest);ld=norm(goal-chest);ac=unit(s-chest);ls=norm(s-chest)
    th=np.arccos(dot(axis,ac).clip(-1,1));maxth=np.arccos(((ld**2+ls**2-.58249**2)/(2*ls*ld)).clip(-1,1))
    turn=(th-maxth).clip(0,.85)
    ds=chest+np.einsum('kij,kj->ki',Rot.from_rotvec(unit(np.cross(ac,axis))*turn[:,None]).as_matrix(),s-chest)-s
    for i in range(len(f)):
        E,Z=arm(s[i],el[i],w[i],goal[i]-ds[i])
        block[i,:3]=np.stack([s[i],E,Z])+ds[i]
    h=block[:,2:3]+fk(ang,thumb,P)@axes.transpose(0,2,1)*.001
    block[:,3]=h[:,[5,9,13,17]].mean(1)
    return dict(J=block,hands=h,axes=axes,angles=ang,thumb_cmc=thumb)
def solve(target,init=None,poseweight=0.,imageweight=0.,stages=((12.,80),(140.,100),(2600.,120))):
    x0=initial(F)
    bounds=np.stack([(low-x0)/scale,(high-x0)/scale],-1).reshape(-1,2)
    h0=T(x0);s=T(scale)
    goal=T(1000*(target[:,[3,4,7,8]]-H[:,:1]))
    ref=T(1000*(H-H[:,:1]));A0=T(P['axes'][F,1])
    a0=T((a-H[:,0])*1000)[:,None];u=T(z)[:,None]
    L=T(norm(b-a)*1000)[:,None,None];rs=T(gravity.RADII.flatten()*1e3+r[0]*1000)
    k=np.arange(1,21).reshape(5,4)[:,:3].ravel()
    other=np.delete(np.arange(15),[2,5])
    rates=T(np.linspace(0.,1.,9))[None,None,:,None]
    wt=T([.73,.30,.20,.01,.01,.41,.26,.01,.01,.25,.27,.4,.46,.28,.27,.25,.24,.27,.25,.22,.22])
    # Older fits were informed by the two views before the grip constraints.
    free=data(root/'tracking/pose-tracking-30hz.npz')['angles'][F,1,:2,2:4]
    reference=T(blur(np.where(np.isfinite(free),free,P['angles'][F,1,:2,2:4]),2.,axis=0))
    shoulder=T((P['J'][F,10]-H[:,0])*1000)
    if imageweight:
        points=data(root/'landmarks/detections.npz')['points']
        keep=F%3==0
        rays=[]
        for camera in [0,1]:
            pt=points[F[keep]//3,camera,1]
            ray=st.ray(pt,camera)@np.eye(3)
            ray=ray@R[keep].transpose(0,2,1)
            origin=CAM+((R@st.base) if camera else 0)
            rays.append((T(ray),T((origin[keep]-H[keep,0])*1000)[:,None]))
        w=T([4.,1.,.65,.6,.3,.75,.75,.5,.2,.48,.4,.4,.2,.35,.3,.23,.16,.45,.26,.24,.21])
    def loss(x,stiff):
        var=T(x.reshape(N,-1)).requires_grad_();p=var*s+h0
        ang=p[:,6:31].reshape(N,5,5);local=forward(ang,p[:,31:])
        h=p[:,None,:3]+local@(euler(p[:,3:6])@A0).transpose(1,2)
        diff=h-ref
        cost=.46*ss(var)+1.7*ss(var.diff(dim=0))+.17*ss(diff.diff(dim=0))+.24*ss(diff.diff(n=2,dim=0))
        cost+=.34*(wt*length(diff).square()).sum()+1.55*ss((length(p[:,:3]-shoulder)-582.).relu())
        cost+=stiff*ss(h[:,[3,4,7,8]]-goal)
        if poseweight:
            cost+=poseweight*ss((ang[:,:2,2:4]-reference)*T([[1.,1.],[.80,.8]]))
            cost+=poseweight*.56*ss(ang[:,1,3]-.65*ang[:,1,2])
        if imageweight:
            for ray,origin in rays:
                view=h[keep]-origin
                dist=view-ray*(ray*view).sum(-1,keepdim=True)
                cost+=imageweight*((t.sqrt(1.+dist.square().sum(-1)/64.)-1)*128*w).sum()
            cost+=1.5*ss(diff[:,0])+1.5*ss(diff[:,:9].diff(n=2,dim=0))
        path=(h[:,k,None]+(h[:,k+1,None]-h[:,k,None])*rates).reshape(N,-1,3)-a0
        gap=length(path-u*(path*u).sum(-1,keepdim=True).relu().minimum(L)).reshape(N,-1,len(rates[0,0])).amin(-1)-rs
        cost+=145*ss((.45-gap[:,other]).relu())
        penalty,g=barrier.check(local.detach().numpy(),gauge,planes)
        t.autograd.backward([cost,local],[None,T(g)*65])
        return cost.item()+penalty*65,var.grad.numpy().ravel()
    x=np.zeros_like(x0) if init is None else (init-x0)/scale
    for stiff,n in stages:
        result=minimize(loss,x.ravel(),args=(stiff,),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':n,'ftol':2e-10,'maxcor':14})
        x=result.x.reshape(N,-1)
    return x0+x*scale

# Selected on the development images with a separate trial under gravity.
# Two pad slides, axial shift, roll, radial offset, axial and roll drift, and distal tilts.
# Distances are in mm and rotations in degrees.
parameters=[3.7,1.45,-2.7,2.3,-.27,1.8,1.,6.,-10.]
if __name__=='__main__':
    target=model(parameters)
    p=solve(target,poseweight=1050.,imageweight=1.1)
    item=pose(F,p)
    print('continuous grip test',record(item['hands']))
    np.savez_compressed(D/'estimate.npz',p=p,hands=item['hands'])
