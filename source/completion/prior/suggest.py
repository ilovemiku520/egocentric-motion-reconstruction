"""Confidence-fused completion suggestions for the two already tracked hands. No object labels are required."""
from complete import *
v=dict(np.load(D.parent.parent/'interaction/pose-interaction.npz'))
s=dict(np.load(D.parent/'visibility/support.npz'))
m=dict(np.load(D/'model.npz'));model=m['center'],m['cov']
trust=s['trust']
support=np.zeros_like(trust)
gain=np.zeros_like(trust)
weight=np.zeros_like(trust)
gap=np.full(trust.shape,-1,dtype=np.int32)
raw=v['angles'].copy()
rawcm=v['thumb_cmc'].copy()
a=v['angles'].copy();cm=v['thumb_cmc'].copy();hands=v['hands'].copy()
def package(a,cm):
    d=np.concatenate([a,np.zeros((len(a),5,2))],axis=2)
    d[:,0,5:]=cm
    return d
for side in range(2):
    for start,end in spans(s['finite'][:,side]):
        k=(slice(start,end),side)
        r=trust[k].astype(float)
        ref=package(a[k],cm[k])
        _,suggest,p,g,dist=infer(a[k],cm[k],r,v['is_anchor'][start:end],model,side)
        raw[k]=suggest[:,:,:5];rawcm[k]=suggest[:,0,5:]
        support[k]=p;gain[k]=g;gap[k]=dist
        # Conserve the original absolute spread and twist when temporal anchors are far.
        stable=np.exp(-np.where(dist<0,999,dist)/35.)
        d=suggest-ref
        d[:,:,[0,4,5,6]]*=stable[:,:,None]
        d=np.clip(d,-np.array([.15,.47,.57,.47,.19,.10,.10]),np.array([.15,.47,.57,.47,.19,.10,.10]))
        d=smooth(d,1.75,axis=0,mode='nearest')
        w=np.clip((.60-r)/.37,0,1)
        w=w*w*(3-2*w)
        # External thumb transfer was less reliable. Reject weak model cues without temporal support.
        w*=np.minimum(.82,p)*np.array([.31,.75,1.,1.,.93])
        w=np.minimum(w,smooth(w,1.65,axis=0,mode='nearest'))
        def mix(w):
            new=ref+d*w[:,:,None]
            return new[:,:,:5].clip(lo,hi),new[:,0,5:]
        q,c=mix(w)
        h=fk(q,c,v);orig=fk(a[k],cm[k],v)
        change=N((h-orig)[:,1:].reshape(-1,5,4,3)).max(2)
        w*=np.minimum(1.,np.array([5,10,15,15,13])/np.maximum(1e-7,change))
        weight[k]=w
        q,c=mix(w)
        q=np.where(w[:,:,None]>0,q,a[k]);c=np.where(w[:,0,None]>0,c,cm[k])
        a[k]=q;cm[k]=c
        h=fk(q,c,v)/1000@v['axes'][k].transpose(0,2,1)+hands[k][:,:1]
        # Keep original coordinates for every unmodified digit.
        mask=np.repeat(w>0,4,axis=1)
        hands[k][:,1:]=np.where(mask[...,None],h[:,1:],hands[k][:,1:])
assert np.array_equal(hands[:,:,0],v['hands'][:,:,0],equal_nan=True)
assert np.array_equal(a[s['strong']],v['angles'][s['strong']])
assert np.array_equal(np.isfinite(hands),np.isfinite(v['hands']))
assert not np.any(weight[s['strong']])
i,h=np.where(s['finite'])
lengths=1000*N(np.diff(hands[i,h,1:].reshape(-1,5,4,3),axis=2))
print('length error mm',abs(lengths-v['lengths_mm']).max())
assert np.max(abs(lengths-v['lengths_mm']))<1e-6
disp=N((hands[:,:,4::4]-v['hands'][:,:,4::4])*1000)
for f in range(5):
    d=disp[:,:,f][s['weak'][:,:,f]&s['finite']]
    print(f,len(d),sum(d>1),np.round(np.percentile(d,[50,90,99,100]),3))
np.savez_compressed(D/'candidates.npz',hands=hands,angles=a,thumb_cmc=cm,weight=weight,gain=gain,support=support,trust=trust,gap=gap,raw_angles=raw,raw_thumb_cmc=rawcm)

