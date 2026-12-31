"""Cross-fit a wrist locator on visual tokens from DINOv2.
Uses strong stereo pseudo-labels only. Blocks of frames are left out together.
No manually marked coordinates, even at validation time, are available to this fit.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
import time,os
here=Path(__file__).resolve().parent
start=time.time()
a=np.load(here.parent/'observations.npz')
Y=a['uv'][:,0,:,1];Q=a['scores'][:,:,:,1].min(1)
v=np.load(here/'base.npz')
q=v['score'][:,[8,12]]
p=np.load(here.parent/'features/patches.npy',mmap_mode='r')
n=len(Y); idx=np.arange(n)
assert p.shape==(n,12,20,384) and np.isfinite(p[-1]).all() and np.linalg.norm(p[-1])>1
# Exclude designated scoring timestamps plus 4 adjacent pose samples on each side.
evalmask=np.min(abs(idx[:,None]-(16+30*np.arange(50))),axis=1)<=4
blocks=np.minimum(idx//301,4)
ok=(Q>.42)&(q>.45)&(a['w'][:,:,1]>.31)&(a['epipolar_error'][:,:,1]<8)
centers=np.stack(np.meshgrid(156+24*np.arange(20),204+24*np.arange(12)),axis=-1).reshape(-1,2)
X=np.concatenate([centers/np.array([768,480]),np.ones((240,1))],1)
def ftrs(inds):
    a=np.asarray(p[inds],np.float32).reshape(len(inds),240,384)
    return np.concatenate((a,np.broadcast_to(X.astype(np.float32)*.12,(len(inds),240,3))),axis=2)
# Weighted ridge regressions for soft keypoint votes + two sub-patch offsets.
G=np.zeros((5,387,387));B=np.zeros((5,387,6));counts=np.zeros((5,2))
for block in range(5):
    ids=idx[(blocks==block)&~evalmask&ok.any(1)]
    for j in range(0,len(ids),30):
        il=ids[j:j+30]
        a1=ftrs(il)
        dist=(Y[il,None]-centers[None,:,None,:])/24
        r2=np.sum(dist*dist,axis=-1)
        h=np.exp(-.5*r2/.90)*ok[il,None,:]
        # Avoid treating an unseen contralateral wrist as a labelled negative.
        known=(ok[il,0,None] | (centers[None,:,0]>400)) & (ok[il,1,None] | (centers[None,:,0]<370))
        weight=np.sqrt(.12+known*.33+9*h.max(-1)).astype(np.float32)
        target=np.concatenate((h[:,:,:,None],dist*h[:,:,:,None]),axis=-1).astype(np.float32)
        Z=(a1*weight[:,:,None]).reshape(-1,387)
        L=(target*weight[:,:,None,None]).reshape(-1,6)
        G[block]+=Z.T@Z
        B[block]+=Z.T@L
        counts[block]+=ok[il].sum(0)
heat=np.zeros((n,2,12,20),np.float32)
pred=np.zeros((n,2,2),np.float32)
conf=np.zeros((n,2))
coef=[]
for block in range(5):
    ids=idx[blocks==block]
    w=np.linalg.solve(G.sum(0)-G[block]+1.9*np.eye(387),B.sum(0)-B[block]).astype(np.float32)
    coef.append(w)
    for j in range(0,len(ids),30):
        il=ids[j:j+30]
        z=(ftrs(il)@w).reshape(len(il),240,2,3)
        heat[il]=z[:,:,:,0].transpose(0,2,1).reshape(-1,2,12,20)
        for side in range(2):
            x=z[:,:,side,0]
            # A loose side preference accommodates hands crossing the midline.
            sideprior=np.clip(((centers[:,0]-387)*(side*2-1)+160)/125,.3,1.)
            adj=x*sideprior
            top=adj.argmax(1)
            uv=centers[top]
            radius=np.linalg.norm((uv[:,None]-centers[None])/24,axis=-1)
            wgt=(np.maximum(0.,adj-.055)**1.45)*(radius<1.82)
            offset=(z[:,:,side,1:]/np.maximum(.10,x[:,:,None])).clip(-.90,.90)
            proposals=centers[None]+offset*14
            pred[il,side]=(wgt[:,:,None]*proposals).sum(1)/np.maximum(1e-6,wgt.sum(1)[:,None])
            conf[il,side]=np.max(adj,axis=1)
    print('fold',block,'train stereo wrist labels',counts.sum(0)-counts[block],flush=True)
np.savez_compressed(here/'wrist_tokens.npz',heat=heat.astype('f2'),uv=pred,conf=conf,coef=coef,fold=blocks,excluded=evalmask,train_mask=ok&~evalmask[:,None])
print('elapsed',time.time()-start,'activations',np.percentile(conf,[5,25,50,75,95]),'distance to strong cues',np.percentile(np.linalg.norm(pred-Y,axis=-1)[ok],[25,50,80,95]))
