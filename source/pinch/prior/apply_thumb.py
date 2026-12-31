"""Frozen pinch masked estimator and the separate weak-digit merge."""
from thumb import *
model=dict(np.load(D/'model.npz'))
K=str(model['k'])
assert K=='phase'
B=model['beta']
def encode(a,cm):
    return np.column_stack([a[:,0,1:4],a[:,0,0],a[:,0,4],cm])
def decode(q):
    return q[:,[3,0,1,2,4]].clip(lo[0],hi[0]),q[:,5:].clip(np.radians([-23,-17]),np.radians([22,23]))
def infer(a,cm,r,anchor,now=None):
    # Same anchor threshold and visibility weights as the completion held-out tests.
    idx=np.flatnonzero(anchor & (r[:,0]>=.5) & np.isfinite(a[:,0,0]))
    if not len(idx):return None
    if now is None:now=np.arange(len(a))
    p=np.searchsorted(idx,now)
    l=(p-1).clip(min=0);u=p.clip(max=len(idx)-1)
    near=np.minimum(abs(now-idx[l]),abs(now-idx[u]))
    seq=[idx[l],now,idx[u]]
    conf=np.minimum(1.,r[seq,1:]/.60)
    data=inputs(encode(a,cm)[idx],idx,np.zeros(len(idx)),np.zeros(len(idx)),30,l,u,now,a[seq,1:,1:4],conf)
    temp,context,center,index,warp=data
    pred=temp.copy()
    # Local residuals are attenuated near a measured endpoint and on one-sided extrapolations.
    correction=design(data,K)@B
    mix=np.minimum(near/9.,1.)*np.where(l==u,.35,1.)
    pred[:,:3]+=mix[:,None]*correction
    # Spread, twist and base are not in Arete's three-angle target. Same temporal coefficients
    # averaged across the learned diagonal terms, transferred with conservative shrinkage.
    gain=np.array([np.trace(B[j:j+3])/3 for j in [0,3,6]])
    extra=np.einsum('nkj,k->nj',context[:,:,3:],gain)+warp[:,3:]*(np.trace(B[-3:])/3)
    pred[:,3:]+=.56*mix[:,None]*extra
    return temp,pred,near

def load():
    v=dict(np.load(P/'interaction/pose-interaction.npz'))
    s=dict(np.load(P/'completion/visibility/support.npz'))
    return v,s
def candidates():
    v,s=load()
    old=dict(np.load(PRIOR_DIR/'candidates.npz'))
    outa=old['angles'][:,:,0].copy();outc=old['thumb_cmc'].copy()
    stats=[]
    for hand in [0,1]:
        for first,last in spans(s['finite'][:,hand]):
            ix=(slice(first,last),hand)
            a=v['angles'][ix]; cm=v['thumb_cmc'][ix]
            r=s['trust'][ix]
            x=infer(a,cm,r,v['is_anchor'][first:last])
            # If no eligible temporal anchor exists, retain the completion fallback unchanged.
            if x is None:continue
            linear,pred,near=x
            support=np.exp(-near/35.)
            y=encode(a,cm)
            delta=pred-y
            delta=delta.clip(-np.array([.47,.57,.47,.15,.19,.10,.10]),np.array([.47,.57,.47,.15,.19,.10,.10]))
            delta=smooth(delta,1.75,axis=0,mode='nearest')
            w=np.clip((.60-r[:,0])/.37,0,1)
            w=w*w*(3.-2.*w)
            w*=.51*support
            w=np.minimum(w,smooth(w,1.65,axis=0,mode='nearest'))
            def apply(w):
                q,d=decode(y+delta*w[:,None]);b=a.copy();b[:,0]=q
                return q,d,N((fk(b,d,v)-fk(a,cm,v))[:,1:5]).max(1)
            q,d,disp=apply(w)
            w*=np.minimum(1.,6.8/np.maximum(1e-6,disp))
            q,d,disp=apply(w)
            outa[ix]=np.where((w>0)[:,None],q,a[:,0])
            outc[ix]=np.where((w>0)[:,None],d,cm)
            stats.append(disp)
    r=s['strong'][:,:,0]
    assert np.array_equal(outa[r],v['angles'][:,:,0][r])
    assert np.array_equal(outc[r],v['thumb_cmc'][r])
    assert np.array_equal(np.isfinite(outa).all(-1),s['finite'])
    assert np.array_equal(np.isfinite(outc).all(-1),s['finite'])
    np.savez_compressed(D/'candidates.npz',angles=outa,thumb_cmc=outc)
    changed=np.any(np.abs(outa-old['angles'][:,:,0])>1e-6,axis=-1)
    print('changed hands after applying thumb prior',int(changed.sum()),'distance from observed fit in mm',np.percentile(np.concatenate(stats),[50,75,90,100]))
if __name__=='__main__':candidates()

