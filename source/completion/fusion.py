"""Fuse measured poses, local temporal estimates and external multi-finger flexion.
Hold original primary interactions and high-support digits fixed. Units mm in the solver.
"""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def norm(x):return np.linalg.norm(x,axis=-1)
P=dict(np.load(D.parent/'interaction/pose-interaction.npz',allow_pickle=False))
Q=dict(np.load(D.parent/'interaction/shaft/object.npz',allow_pickle=False))
from prior.complete import fk,lo,hi
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
import sys,json,time
sys.path.insert(0,str(D.parent/'palms'))
import hand_barrier as guard
rest=np.zeros((21,3));rest[1::4]=P['roots_mm']
gauge=guard.casing(rest);planes=guard.supports(rest,np.eye(3),gauge)
def check(h):
    return guard.check(np.ascontiguousarray(h),gauge,planes)
def cache(path):
    with np.load(D/path,allow_pickle=False) as o:return dict(o)
def pack(d):
    return np.concatenate([d['angles'].reshape(-1,2,25),d['thumb_cmc']],2)
def unpack(x):
    return x[:,:25].reshape(-1,5,5),x[:,25:]
def local(x):
    return fk(*unpack(x),P)
def protect(valid,prior):
    locked=np.zeros_like(prior['trust'],bool)
    # Hold the interaction hand in non-rod scenes, where contact constraints span several fingers.
    for sc,s in [('drawer',1),('door',1),('handle',0)]:
        span=np.load(D.parent/'interaction'/(sc+'.npz'))['frames']
        locked[span,s]=True
    locked[P['object_id']==2,1,:2]=True
    locked[Q['frames'],1,:2]=True
    # Avoid a discontinuity between estimated and detected motion at entry/exit.
    near=minimum_filter1d((~locked & valid[...,None]).astype(float),size=3,axis=0)
    soft=gaussian_filter1d(near,2.15,axis=0)
    fade=soft**2*near*(1.-prior['trust'].clip(0.,.6)**1.5)
    fade[locked | (prior['trust']>=.6)]=0
    return fade,locked

def collisions(q):
    h=local(q)
    err,g=check(h)
    return err,(np.abs(g).max((1,2))>1e-6).sum()

def main():
    first=time.time()
    prior=cache('prior/candidates.npz');whole=cache('gap/filled.npz')
    vis=cache('visibility/support.npz')
    assert np.array_equal(whole['inferred'],~vis['finite'])
    valid=vis['finite'];fade,locked=protect(valid,prior)
    inp=pack(whole)
    assert np.isfinite(inp).all()
    change=np.nan_to_num(pack(prior)-inp)
    delta=change*np.concatenate([np.repeat(fade,5,axis=2),np.repeat(fade[:,:,:1],2,axis=2)],2)
    f,s=np.where(valid)
    ini=inp[f,s];step=delta[f,s]
    print('proxy at baseline',collisions(ini),'raw',collisions(ini+step),'absent',collisions(inp[~valid]))
    q=inp.copy()
    # For a step that would make contact worse, reduce it with an envelope in time.
    h0=local(ini)
    cost0=energies(h0)
    scales=np.ones(len(ini))
    for i in range(9):
        h=local(ini+scales[:,None]*step)
        greater=energies(h)>cost0+.00015
        if not greater.any():break
        scales[greater]*=.5
    scales[scales<.008]=0.
    wt=np.ones_like(valid,float);wt[f,s]=scales
    wt=np.minimum(wt,gaussian_filter1d(minimum_filter1d(wt,3,axis=0),1.3,axis=0))
    wt[~valid]=0
    # Tighten again after softening, including any non-monotone intervals.
    h=local(ini+wt[f,s,None]*step)
    wt[f[energies(h)>cost0+.0002],s[energies(h)>cost0+.0002]]=0
    q+=wt[...,None]*delta
    print('fused',collisions(q[f,s]),'min multiplier',wt[f,s].min(),(wt[f,s]<.5).sum())
    original=inp[~valid]
    q[~valid]=relax(original,~valid)
    print('inferred after',collisions(q[~valid]))
    a,c=unpack(q.reshape(-1,27))
    loc=local(q.reshape(-1,27)).reshape(-1,2,21,3)
    ax=whole['axes'];hands=whole['hands'][:,:,:1]+loc@ax.swapaxes(-1,-2)/1e3
    equal=np.all(q[:,:,:25].reshape(-1,2,5,5)==inp[:,:,:25].reshape(-1,2,5,5),-1)
    equal[:,:,0]&=(q[:,:,25:]==inp[:,:,25:]).all(-1)
    block=equal & valid[...,None]
    target=hands[:,:,1:].reshape(-1,2,5,4,3)
    target[block]=P['hands'][:,:,1:].reshape(-1,2,5,4,3)[block]
    hands[:,:,0]=whole['hands'][:,:,0]
    assert np.all(equal[vis['strong'] | (locked & valid[...,None])])
    assert (hands[Q['frames'],1,:9]==P['hands'][Q['frames'],1,:9]).all()
    assert np.all(np.isfinite(hands))
    assert np.allclose(hands[:,:,0],P['J'][:,[8,12]],atol=1.e-10,rtol=0.)
    assert np.max(abs(1000*norm(np.diff(target,axis=3))-P['lengths_mm']))<1.e-6
    d=dict(P)
    d.update(hands=hands,angles=a.reshape(-1,2,5,5),thumb_cmc=c.reshape(-1,2,2),axes=ax,
             visibility_support=prior['trust'],prior_weight=prior['weight']*wt[...,None]*fade,
             inferred_whole=~valid,gap_support=whole['confidence'],gap_distance=whole['distance'],protected=locked)
    delta=norm(1000*(hands[:,:,4::4]-P['hands'][:,:,4::4]))
    print('mean shift',np.nanmean(delta,(0,1)),'>1 mm',(delta>1).sum(),'hold',block.sum())
    np.savez_compressed(D/'pose-completion.npz',**d)
    print('run seconds',time.time()-first)
from numba import njit
@njit(cache=True)
def energies(h):
    cost=np.zeros(len(h))
    for i in range(len(h)):cost[i]=guard.check(h[i:i+1],gauge,planes)[0]
    return cost
def relax(x,mask):
    # Project implausible interpolated poses toward lower self-overlap without
    # moving tracked fingers, adjusting the weaker estimates in their joint angles.
    idx=np.flatnonzero(energies(local(x))>.001)
    if not len(idx):return x
    z=x.copy();print('inferred with overlaps',len(idx))
    a=x[idx].copy()
    lower=np.r_[lo.ravel(),-.41,-.35];upper=np.r_[hi.ravel(),.4,.43]
    lower=np.minimum(lower,a);upper=np.maximum(upper,a)
    eps=1.e-5
    scale=np.tile([.075,.12,.16,.14,.08],5)
    scale=np.r_[scale,.09,.09]
    active=np.arange(len(idx))
    for _ in range(36):
        if not len(active):break
        cur=a[active];h=local(cur)
        loss,grad=check(h)
        old=energies(h)
        # Simultaneous perturbation across independent digit chains.
        jac=np.zeros_like(cur)
        for j in range(7):
            p=cur.copy()
            if j<5:p[:,j:25:5]+=eps
            else:p[:,j+20]+=eps
            dh=(local(p)-h)/eps
            g=(dh*grad)[:,1:].reshape(-1,5,12).sum(-1)
            if j<5:jac[:,j:25:5]=g
            else:jac[:,j+20]=g[:,0]
        step=-jac*(scale[None]**2)
        factor=1.7*old/np.maximum(-(step*jac).sum(1),1e-8)
        nxt=np.clip(cur+step*factor[:,None],lower[active],upper[active])
        better=energies(local(nxt))<old
        a[active[better]]=nxt[better]
        active=active[(old>.0001)&better]
    z[idx]=a
    # Refine hard cases over small contiguous windows, keeping the original fixed
    # neighbors at either end and sharing the bend correction across the gap.
    from scipy.optimize import minimize
    from scipy.ndimage import maximum_filter1d
    urgent=energies(local(z))>.003
    seeds=np.zeros_like(mask,dtype=bool)
    seeds[mask]=urgent
    eligible=mask & maximum_filter1d(seeds,13,axis=0)
    choice=eligible[mask]; i=np.flatnonzero(choice)
    if len(i):
        orig=x[i];sl=z[i];pin=z.copy()
        lower=np.minimum(orig,np.r_[lo.ravel(),-.41,-.35]);upper=np.maximum(orig,np.r_[hi.ravel(),.4,.43])
        bounds=np.stack([(lower-orig)/scale,(upper-orig)/scale],-1).reshape(-1,2)
        from scipy import sparse
        # Index time differences by side rather than by flattened hand position.
        graph=sparse.diags([-np.ones(len(mask)-1),np.ones(len(mask)-1)],[0,1],shape=(len(mask)-1,len(mask)))
        graph=sparse.kron(graph,sparse.eye(mask.shape[1])).tocsr()[:,mask.ravel()]
        lap=(graph.T@graph).tocsr()
        shift=(pin-x)/scale
        def loss(y):
            yc=y.reshape(-1,27)
            cur=orig+yc*scale
            h=local(cur)
            total,grad=check(h)
            G=np.zeros_like(cur)
            for j in range(7):
                pp=cur.copy()
                if j<5:pp[:,j:25:5]+=eps
                else:pp[:,j+20]+=eps
                dh=(local(pp)-h)/eps
                g=(dh*grad)[:,1:].reshape(-1,5,12).sum(-1)
                if j<5:G[:,j:25:5]=g
                else:G[:,j+20]=g[:,0]
            shift[i]=yc
            smooth=lap@shift
            cost=(shift*shift).sum()+2.2*(shift*smooth).sum()
            return total+reg*cost,(G*scale+reg*(2*yc+4.4*smooth[i])).ravel()
        y=((sl-orig)/scale).ravel()
        for reg,niter in [(.06,75),(.001,105)]:
            result=minimize(loss,y,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':niter,'ftol':1.e-11,'maxcor':7})
            y=result.x
        z[i]=orig+y.reshape(-1,27)*scale
    print('after secondary',np.max(energies(local(z))),len(i))
    return z
if __name__=='__main__':main()
