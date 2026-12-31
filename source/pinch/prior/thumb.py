"""Estimate thumb articulation from visible fingers and surrounding thumb anchors."""
from pathlib import Path
import numpy as np, json, hashlib, sys
from scipy.ndimage import gaussian_filter1d as smooth
D=Path(__file__).resolve().parent
P=D.parents[1]
PRIOR_DIR=P/'completion/prior'
sys.path.insert(0,str(PRIOR_DIR))
from complete import N,fk,lo,hi,spans,training_data

def context(q,idx,time,side,segment,rate,left):
    # No inside-gap thumb values enter either side of the context estimate.
    sign=-1 if left else 1
    res=[]
    for sec in (.32,1.30,3.):
        window=max(1,round(sec*rate))
        keep=np.arange(1,window+1)
        rows=idx[:,None]+sign*keep
        rows=rows.clip(0,len(q)-1)
        dt=sign*(time[rows]-time[idx,None])
        valid=(dt>0)&(dt<=window)&(segment[rows]==segment[idx,None])&(side[rows]==side[idx,None])
        valid&=(idx[:,None]+sign*keep==rows)
        dist=np.exp(-np.maximum(0,dt)/window)
        w=valid*dist
        v=np.einsum('nt,ntj->nj',w,q[rows]-q[idx,None])/np.maximum(w.sum(1,keepdims=True),1)
        res.append(v)
    return np.stack(res,axis=1)

def inputs(q,time,side,segment,rate,l,r,now,other,conf):
    # q is 3 or 7 DOFs at admitted thumb anchors. The first 3 are elevation/MCP/IP.
    # other contains the four remaining digits. Its center row is observable.
    w=np.clip((now-time[l])/np.maximum(time[r]-time[l],1),0,1)[:,None]
    temp=(1-w)*q[l]+w*q[r]
    ctx=(1-w[:,:,None])*context(q,l,time,side,segment,rate,True)+w[:,:,None]*context(q,r,time,side,segment,rate,False)
    x,y,z=other
    vx,vy,vz=conf
    support=(vx*vy*vz).clip(0,1)**(1/3)
    res=(y-(1-w[:,:,None])*x-w[:,:,None]*z)
    d=z-x
    factor=support[:,:,None]
    center=(res*factor).sum(1)/np.maximum(factor.sum(1),1)
    index=res[:,0]*factor[:,0]
    phase=np.clip((res*d*factor).sum((1,2))/((d*d*factor).sum((1,2))+.25),-.5,.5)
    warp=(q[r]-q[l])*phase[:,None]
    return temp,ctx,center,index,warp

def design(data,k):
    temp,ctx,center,index,warp=data
    # Input coordinates are radians. A regularized map to each output coordinate
    # allows the proximal and distal joints to use different amounts of context.
    opts={'context':[ctx[:,:,:3].reshape(len(temp),9)],
          'residual':[ctx[:,:,:3].reshape(len(temp),9),center],
          'phase':[ctx[:,:,:3].reshape(len(temp),9),center,index,warp[:,:3]],
          'shared':[center,index],
          'full':[ctx[:,:,:3].reshape(len(temp),9),center,index,warp[:,:3],temp[:,:3],np.ones((len(temp),1))]}
    return np.concatenate(opts[k],axis=1)

def examples(q,ep,t,h):
    order=np.lexsort((t,h))
    q,ep,t,h=[x[order] for x in (q,ep,t,h)]
    keys={(int(a),int(b)):j for j,(a,b) in enumerate(zip(t,h))}
    tri=[]
    for j,(a,b) in enumerate(zip(t,h)):
        l=keys.get((int(a)-8,int(b)));r=keys.get((int(a)+8,int(b)))
        if l is not None and r is not None and ep[l]==ep[r]:tri.append([l,j,r])
    l,i,r=np.array(tri).T
    data=inputs(q[:,0],t,h,ep,15,l,r,t[i],q[[l,i,r],1:],np.ones((3,len(i),4)))
    clip=np.searchsorted([26,42,61,77,94],ep[i],side='right')
    return data,q[i,0],clip,t[i],h[i]

def fit(x,y,reg):
    w=np.ones(len(x))
    for step in range(4):
        weighted=x.T*w
        beta=np.linalg.solve(weighted@x+reg*len(x)*np.eye(x.shape[1]),weighted@y)
        w=1./np.maximum(.055,N(y-x@beta))
        w/=w.mean()
    return beta

def train():
    a,ep,t,h=training_data()
    keep=ep<77
    data,target,clip,_,_=examples(a[keep],ep[keep],t[keep],h[keep])
    assert set(np.unique(clip))=={0,1,2,3}
    base=data[0]
    rows=[]
    for k in ['context','residual','phase','shared','full']:
        x=design(data,k)
        for reg in [.0001,.001,.005,.02,.08]:
            err=[]
            for g in range(4):
                tr=clip!=g
                beta=fit(x[tr],(target-base)[tr],reg)
                pred=base[~tr]+x[~tr]@beta
                err.append(float(np.degrees(N(target[~tr]-pred)).mean()))
            rows.append(dict(k=k,r=reg,folds=err,score=float(np.mean(err))))
    rows=sorted(rows,key=lambda r:r['score'])
    base_err=[float(np.degrees(N((target-base)[clip==c])).mean()) for c in range(4)]
    print('base',base_err,np.mean(base_err))
    for k in ['context','residual','phase','shared','full']:print('best',next(row for row in rows if row['k']==k))
    chosen=rows[0]
    x=design(data,chosen['k'])
    beta=fit(x,target-base,chosen['r'])
    print('chosen',chosen['k'],chosen['r'],'beta',np.round(beta,3))
    (D/'training.json').write_text(json.dumps(dict(cv=rows,base=base_err,train=int(keep.sum()),triples=len(clip)),indent=2))
    np.savez(D/'model.npz',beta=beta,k=chosen['k'],reg=chosen['r'])

if __name__=='__main__':train()

