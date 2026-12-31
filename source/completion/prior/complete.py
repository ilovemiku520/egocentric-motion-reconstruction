"""Condition a finger on neighboring digit motion and its own temporal anchors."""
from pathlib import Path
import json, numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
D=Path(__file__).resolve().parent
N=lambda x:np.linalg.norm(x,axis=-1)
U=lambda x:x/np.maximum(N(x)[...,None],1e-7)
lo=np.radians([[-30,7,-8,-5,44]]+[[-23,-14,0,0,-14]]*4)
hi=np.radians([[60,78,62,76,164]]+[[23,88,106,77,14]]*4)

def fk(a,c,v):
    # Existing interaction hand model. Angles and projected joint coordinates stay synchronized.
    s,f,b,d,t=a.transpose(2,0,1)
    base=np.stack([np.sin(s),np.cos(s),s*0],axis=-1)
    side=np.stack([-np.cos(s),np.sin(s),s*0],axis=-1)
    z=np.array([0.,0.,1.])
    first=np.cos(f)[...,None]*base+np.sin(f)[...,None]*z
    bend=np.cos(t)[...,None]*(np.cos(f)[...,None]*z-np.sin(f)[...,None]*base)+np.sin(t)[...,None]*side
    turn=np.stack([b*0,b,b+d],axis=2)[...,None]
    link=first[:,:,None]*np.cos(turn)+bend[:,:,None]*np.sin(turn)
    r=np.broadcast_to(v['roots_mm'],(len(s),5,3)).copy()
    u,e=c.T;x,y,z=r[0,0]
    w=x*np.cos(u)-y*np.sin(u)
    r[:,0]=np.stack([w*np.cos(e)-z*np.sin(e),x*np.sin(u)+y*np.cos(u),w*np.sin(e)+z*np.cos(e)],1)
    out=np.zeros((len(s),21,3))
    out[:,1:]=np.concatenate([r[:,:,None],r[:,:,None]+np.cumsum(link*v['lengths_mm'][None,:,:,None],2)],2).reshape(-1,20,3)
    return out

def training_data():
    v=dict(np.load(D/'arete.npz'))
    i,h=np.where(v['ok'].all(-1))
    m=v['xyz'][i,h]-v['xyz'][i,h,:1]
    y=U(m[:,[5,9,13,17]].mean(1))
    z=U(np.cross(m[:,5]-m[:,17],y))*(h[:,None]*2-1)
    x=np.cross(y,z)*(h[:,None]*2-1)
    local=m@np.stack([x,y,z],axis=2)
    seg=np.diff(local[:,1:].reshape(-1,5,4,3),axis=2)
    length=N(seg);u=U(seg)
    # Normalize handedness via palm axes, then use elevation plus inter-segment deflection.
    pitch=np.arcsin(u[:,:,0,2].clip(-1,1))
    curl=np.arccos(np.sum(u[:,:,1:]*u[:,:,:-1],-1).clip(-1,1))
    q=np.concatenate([pitch[...,None],curl],axis=-1)
    good=(length.min((1,2))>.007)&(length.max((1,2))<.076)&(np.max(curl,(1,2))<2.25)&(N(m[:,9])>.05)&(N(m[:,9])<.135)
    q=q.clip(lo[:,1:4],hi[:,1:4])
    return q[good],v['episode'][i[good]],i[good],h[good]

def train(q):
    # Palm-local flexion correlations. Use shrinkage to limit transfer of stereo jitter.
    m=np.mean(q,axis=0)
    C=np.cov(q.reshape(len(q),15),rowvar=False)
    np.savez(D/'model.npz',center=m,cov=C,count=len(q))
    return m,C

def conditional(q,r,f,model):
    # Destination f is excluded, even when supplied by caller. Noise grows as support drops.
    m,C=model
    idx=np.arange(15).reshape(5,3)
    target=idx[f]; src=np.delete(idx,f,axis=0).ravel()
    r=np.repeat(r,3,axis=1)[:,src]
    obs=np.nan_to_num((q-m).reshape(-1,15)[:,src])
    A=C[np.ix_(src,src)]
    B=C[np.ix_(src,target)]
    diag=np.diag(A)*(.16+((1-r)/np.maximum(.001,r))**2)
    M=A[None]+np.eye(12)[None]*diag[:,None,:]
    beta=np.linalg.solve(M,np.broadcast_to(B,(len(obs),12,3)))
    predicted=np.einsum('ni,nij->nj',obs,beta)
    gain=np.einsum('ij,nij->n',B,beta)/np.trace(C[np.ix_(target,target)])
    return m[f]+predicted,np.clip(gain,0,1)

def compare_external(q,episode,i,h,model):
    # Independent source clips. Never reuse predictions for context from a masked finger.
    centers=[]; keys={(int(a),int(b)):j for j,(a,b) in enumerate(zip(i,h))}
    for j,(a,b) in enumerate(zip(i,h)):
        l=keys.get((int(a)-8,int(b)));r=keys.get((int(a)+8,int(b)))
        if l is None or r is None or episode[l]!=episode[r]:continue
        centers.append([l,j,r])
    tri=np.array(centers)
    tests=[]
    for f in range(5):
        pred,_=conditional(q,np.ones(q.shape[:2]),f,model)
        ref=q[:,f];temp=ref[tri[:,[0,2]]].mean(1)
        corr=pred[tri[:,1]]-pred[tri[:,[0,2]]].mean(1)
        err=np.stack([N(tmp-ref[tri[:,1]]) for tmp in [temp,temp+corr]],axis=1)
        tests.append(np.column_stack([i[tri[:,1]],h[tri[:,1]],np.full(len(tri),f),np.degrees(err)]))
    return np.concatenate(tests)

def spans(finite):
    edge=np.diff(np.r_[0,finite.astype(int),0])
    return zip(np.where(edge==1)[0],np.where(edge==-1)[0])

def infer(a,cm,r,anchor,model,side):
    # Inputs can be masked with NaN; unresolved cases have zero support and are left untouched at fusion.
    n=len(a);inp=np.concatenate([a,np.zeros((n,5,2))],axis=2);inp[:,0,5:]=cm
    lin=np.full_like(inp,np.nan);out=lin.copy();sup=np.zeros((n,5));gain=sup.copy();gap=np.full((n,5),-1)
    for f in range(5):
        idx=np.where(anchor & (r[:,f]>=.5) & np.isfinite(a[:,f,0]))[0]
        pred,g=conditional(a[:,:,1:4],r,f,model)
        gain[:,f]=g
        # Smooth predictions inside a continuously tracked hand segment.
        pred=smooth(pred,.95,axis=0,mode='nearest')
        if len(idx)==0:
            fallback=np.array([0.,0.,0.,0.,0.,0.,0.]);fallback[4]=1.95 if f==0 else 0.
            lin[:,f]=fallback;lin[:,f,1:4]=model[0][f]
            out[:,f]=lin[:,f];out[:,f,1:4]=pred
            sup[:,f]=np.sqrt(g)*.56
            continue
        t=np.arange(n);p=np.searchsorted(idx,t)
        l=idx[(p-1).clip(min=0)];u=idx[p.clip(max=len(idx)-1)]
        w=np.clip((t-l)/np.maximum(1,u-l),0,1)[:,None]
        dist=np.minimum(abs(t-l),abs(t-u));gap[:,f]=dist
        lin[:,f]=temp=inp[l,f]*(1-w)+inp[u,f]*w
        pred_ref=pred[l]*(1-w)+pred[u]*w
        # Local temporal reference cancels constant inter-dataset offsets.
        decay=np.exp(-np.maximum(dist-12,0)/43.)
        corrected=pred+(temp[:,1:4]-pred_ref)*decay[:,None]
        out[:,f]=temp
        out[:,f,1:4]=corrected
        sup[:,f]=np.clip(.9*np.exp(-dist/25.)+np.sqrt(g)*.65,0,1)
    out[:,:,:5]=out[:,:,:5].clip(lo,hi)
    return lin,out,sup,gain,gap

def evaluate(v,s,model,block=60,observe=None):
    # Hide an entire contiguous finger interval including non-anchor interpolants.
    # Report discrepancies against strong *fitted* anchors only. No physical ground truth is available.
    errors=[]
    for side in range(2):
        for start,end in spans(s['finite'][:,side]):
            if end-start<block+12:continue
            a=v['angles'][start:end,side];cm=v['thumb_cmc'][start:end,side]
            r=s['trust'][start:end,side]
            anchor=v['is_anchor'][start:end]
            for f in range(5):
                for l in range(6,len(a)-block-5,block):
                    z=l+block
                    strong=np.where(anchor & (r[:,f]>=.6))[0];test=strong[(strong>=l)&(strong<z)]
                    if not len(test) or not np.any(strong<l) or not np.any(strong>=z):continue
                    rr=r.copy();rr[l:z,f]=0
                    aa=a.copy();aa[l:z,f]=np.nan
                    cc=cm.copy()
                    if f==0:cc[l:z]=np.nan
                    h1,h2,_,_,_=infer(aa,cc,rr,anchor,model,side)
                    true=fk(a[test],cm[test],v)[:,4+4*f]
                    def tip(q):return fk(q[test,:,:5],q[test,0,5:],v)[:,4+4*f]
                    if observe is not None:observe(test+start,side,f,true,tip(h1),tip(h2))
                    errors.append(np.column_stack([test+start,np.full(len(test),side),np.full(len(test),f),N(tip(h1)-true),N(tip(h2)-true)]))
    return np.concatenate(errors)

