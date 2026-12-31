"""Second pass. A confidence-weighted kinematic graph over time with DINOv2 evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from stereo import *
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d as smooth
from pathlib import Path
import json
v=np.load('body/base.npz')
g=np.load('motion/motion_graph.npz')
a=np.load('body/wrist_tokens.npz')
obs=np.load('observations.npz')
n=len(v['J'])
T=np.arange(n)
# Keep the floor convention for body placement. Apply the robust graph to planar position and orientation.
corr=g['R']@v['R'].transpose(0,2,1)
cam=g['p'].copy();cam[:,2]=v['cam'][:,2]
J0=(v['J']-v['cam'][:,None])@corr.transpose(0,2,1)+cam[:,None]
R=g['R']
heading=v['yaw']+g['yaw_correction']
D1=diags([-1.,1.],[0,1],shape=(n-1,n)).tocsr()
D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
def sc(u,s):return u*s[...,None]
def xyz(R,x):return np.einsum('tij,tj->ti',R,x)
def near(x,s):return smooth(x,s,axis=0)
def bound(x):return np.clip(x,0.,1.)
def maskmedian(x):
    return median_filter(x,size=(3,1))
def wrist_pass(side):
    ik=6+4*side
    sh,el,wr,hand=J0[:,ik:ik+4].transpose(1,0,2)
    base=wr-sh
    wrist=xyz(R.transpose(0,2,1),wr-cam)
    wdep=mag(wrist)
    uv0=project(wrist)
    dl=a['uv'][:,side]
    cf=a['conf'][:,side]
    fit=v['score'][:,ik+2]
    raw=obs['uv'][:,0,side,1]
    # Mixture of stereo endpoint and high-response visual token. Suppress isolated response jumps.
    reliable=bound((cf-.165)/.30)
    reliable*=bound((dl[:,0]-145)/26)*bound((625-dl[:,0])/26)
    reliable*=bound((dl[:,1]-188)/16)
    reliable*=np.exp(-(np.maximum(mag(dl-maskmedian(dl))-18,0)/49)**2)
    delta=dl-uv0
    corroboration=np.exp(-(np.maximum(0.,mag(delta)-22)/(27+92*(1-fit)))**2)
    reliable*=corroboration
    # Normalize DINO ray to existing stereo range. A weak cue can adjust direction but cannot create metric range.
    guess=xyz(R,sc(ray(dl),wdep))+cam-sh
    maxchange=np.minimum(1.,(.05+.22*(1-fit))/np.maximum(mag(guess-base),1e-8))
    guide=base+sc(guess-base,maxchange)
    # Pose graph data terms, a temporal chain and a constant-velocity stencil.
    anchor=.23+fit*3.4
    visual=reliable*(2.7-2.05*fit)
    # Do not propagate an update across a cut or large wrist acceleration.
    link=.68*np.exp(-(mag(D1@base)/.165)**2)
    curvature=.37*np.exp(-(mag(D2@base)/.13)**2)
    L=D1.T@diags(link)@D1+D2.T@diags(curvature)@D2
    target=spsolve((diags(anchor+visual)+L).tocsc(),sc(base,anchor)+sc(guide,visual)+L@base)
    # Project each shoulder-elbow-wrist chain to its fixed-length feasible bend circle.
    def ikpose(end):
        d=unit(end)
        length=mag(end).clip(.147,.580)
        W=sh+sc(d,length)
        axis=el-sh
        axis=unit(axis-sc(d,dot(axis,d)))
        t=(.316**2-.267**2+length**2)/(2*length)
        E=sh+sc(d,t)+sc(axis,np.sqrt(np.maximum(0,.316**2-t*t)))
        H=W+unit(.8*unit(W-E)+.23*np.column_stack((-np.sin(heading),np.cos(heading),np.zeros(n)))-.06*np.array([0.,0.,1.]))*.119
        return E,W,H
    E,W,H=ikpose(target)
    proposed=np.stack((E,W,H),1)
    delta_px=mag(project(xyz(R.transpose(0,2,1),W-cam))-uv0)
    print('side',side,'DINO conf',np.percentile(cf,[10,50,90]),'effective candidates',int((reliable>.25).sum()),'update px',np.round(np.percentile(delta_px,[50,80,95,99]),2))
    return proposed,reliable
J=J0.copy()
ww=[]
for side in range(2):
    j=7+4*side
    J[:,j:j+3],score=wrist_pass(side)
    ww.append(score)
# Store the temporal fit for downstream contact and prior stages.
aux=dict(R=R,cam=cam,yaw=heading,raw_cam=g['p'],dino_support=np.stack(ww,1))
assert J.shape==(1503,22,3) and np.isfinite(J).all()
np.savez_compressed('body/temporal.npz',**{**dict(v),**aux,'J':J})
