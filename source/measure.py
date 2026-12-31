"""Refine arm depths from neighbourhood stereo matches. Calibrated ray fallback when depth is unreliable."""
from stereo import *
import time
def arm_depth():
    obs=np.load('arms/arms.npz')
    uv=obs['uv'].astype(float)
    scores=obs['score'].astype(float)
    score=scores.min(1)
    n=len(uv)
    raw,d,ep=triangulate(uv[:,0],uv[:,1])
    ranges=np.array([[.38,.79],[.31,.96]])
    old=(score>0)&(d>ranges[:,0])&(d<ranges[:,1])&(ep<6.5)
    flow=np.zeros_like(score)
    nl=np.zeros_like(score)
    offsets=np.mgrid[-10:11:5,-10:11:5].reshape(2,-1).T
    for j in range(n):
        ii,kk=np.where(score[j]>.07)
        if not len(ii):continue
        ctr=uv[j,0,ii,kk]
        p=ctr[:,None,:]+offsets
        r=ray(p)
        g=project(r*np.where(old[j,ii,kk],d[j,ii,kk],[.61 if k==0 else .7 for k in kk])[:,None,None],1)
        L,R=image(j)
        # Sparse flow refinement, retaining only reciprocal correspondences near the epipolar curve.
        x,ok,e,v=matchpair(L,R,p,g,17,1)
        idx=np.maximum(0,np.minimum(479,p[...,1].astype(int)))
        idy=np.maximum(0,np.minimum(767,p[...,0].astype(int)))
        good=(ok.reshape(idx.shape)) & (mag(v.reshape(g.shape)-g)<10)
        dep=mag(x).reshape(idx.shape)
        for a,(side,joint) in enumerate(zip(ii,kk)):
            z=dep[a,good[a] & (dep[a]>ranges[joint,0]) & (dep[a]<ranges[joint,1])]
            if len(z)<4:continue
            md=np.median(z)
            dev=np.median(np.abs(z-md))
            if dev>.105:continue
            flow[j,side,joint]=md
            nl[j,side,joint]=np.minimum(1,len(z)/12)*np.exp(-dev/.085)
    w1=old*np.exp(-ep/5.5)*.65
    w2=nl*1.5
    depth=(w1*d+w2*flow)/np.maximum(w1+w2,1e-8)
    w=np.minimum(1.,w1+w2)*np.minimum(1,score*2)
    outdep=depth.copy()
    for side in range(2):
        for k in range(2):
            z,wt=depth[:,side,k],w[:,side,k]
            valid=wt>.08
            t=np.arange(n)
            if not valid.any():continue
            pred=median_filter(np.interp(t,t[valid],z[valid]),size=5)
            wt*=np.exp(-((z-pred)/.17)**2)
            outdep[:,side,k]=(smooth(z*wt,1.0)+.07*pred)/(smooth(wt,1.0)+.07)
    np.savez('observations.npz',uv=uv,scores=scores,depth=outdep,w=w,flow_depth=flow,flow_weight=nl,raw_depth=d,epipolar_error=ep)
    print('support: left,right rows elbow,wrist cols', (w>.08).sum(0),'flow',(nl>.15).sum(0))
if __name__=='__main__':
    t=time.time(); arm_depth(); print('time',time.time()-t)
