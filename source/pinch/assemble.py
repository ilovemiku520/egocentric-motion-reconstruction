"""Use the frozen weak-thumb model outside protected grasps. Fit the pinch independently."""
from fit import *
from fusion import energies,local,pack
from scipy.ndimage import minimum_filter1d
def update(d,ix,item):
    for name,val in item.items():
        if name=='J':d[name][ix,10:14]=val
        else:d[name][ix,1]=val
def prior(d):
    cand=data(D/'prior/candidates.npz')
    base=data(root/'completion/prior/candidates.npz')
    # Apply only the incremental difference between the two confidence-weighted estimators.
    active=~P['inferred_whole'] & ~P['protected'][:,:,0] & (P['visibility_support'][:,:,0]<.6)
    active[F[0]-12:F[-1]+13,1]=False
    f,s=np.where(active)
    init=pack(P)[f,s];delta=np.zeros_like(init)
    delta[:,:5]=cand['angles'][f,s]-base['angles'][f,s,0]
    delta[:,-2:]=cand['thumb_cmc'][f,s]-base['thumb_cmc'][f,s]
    baseline=energies(local(init))
    cap=np.minimum(np.maximum(init+delta,low[6:]),high[6:])
    delta[:,:5]=(cap-init)[:,:5];delta[:,-2:]=(cap-init)[:,-2:]
    gain=np.ones(len(f))
    for _ in range(7):
        bad=energies(local(init+gain[:,None]*delta))>baseline+.0001
        gain[bad]*=.5
    gain[gain<.01]=0.
    blend=np.zeros_like(active,float);blend[f,s]=gain
    blend=np.minimum(blend,blur(minimum_filter1d(blend,3,axis=0),1.15,axis=0))
    gain=blend[f,s];item=init+delta*gain[:,None]
    bad=energies(local(item))>baseline+.00015
    gain[bad]=0.;blend[f,s]=gain
    item=init+delta*gain[:,None]
    h=local(item)@P['axes'][f,s].swapaxes(-1,-2)*.001+P['hands'][f,s,:1]
    moved=(np.abs(item-init).max(1)>1e-8)
    d['angles'][f[moved],s[moved],0]=item[moved,:5]
    d['thumb_cmc'][f[moved],s[moved]]=item[moved,-2:]
    d['hands'][f[moved],s[moved],1:5]=h[moved,1:5]
    d['thumb_prior_mix']=blend
    print('prior changed hands',moved.sum())
def merge(path):
    d={k:v.copy() for k,v in P.items()}
    prior(d)
    params=data(path)
    item=pose(F,params['p'])
    assert np.max(abs(item['hands']-params['hands']))<1e-10
    update(d,F,item)
    touched=d['pinch']=np.zeros(len(d['J']),bool)
    touched[F]=True
    transition=d['transition']=np.zeros_like(touched)
    for sign,k,p in [(-1,F[0],params['p'][0]),(1,F[-1],params['p'][-1])]:
        length=9
        ix=k+sign*np.arange(1,length+1)
        alpha=.5+.5*np.cos(np.pi*np.arange(1,length+1)/(length+1))
        change=p-initial(np.array([k]))[0]
        start=initial(ix)
        adjust=np.clip(start+change*alpha[:,None],np.minimum(low,start),np.maximum(high,start))
        mod=pose(ix,adjust)
        update(d,ix,mod);transition[ix]=True
    # Enforce constant segment lengths at the two seams. Reject any unsafe transition.
    diff=norm(np.diff(d['hands'][:,:,1:].reshape(-1,2,5,4,3),axis=3))*1e3
    assert abs(diff-P['lengths_mm']).max()<1e-6
    assert np.max(np.abs(d['J'][:,[8,12]]-d['hands'][:,:,0]))<1.e-10
    motion=np.r_[F[0]-10:F[-1]+11]
    for a0,b0 in [(6,7),(7,8),(10,11),(11,12)]:
        assert np.max(abs(norm(d['J'][:,a0]-d['J'][:,b0])-norm(P['J'][:,a0]-P['J'][:,b0])))<1.e-8
    for old in [P,d]:
        e=energies(local(pack(old)[motion,1]))
        print('penalty',np.median(e),e.max(),'peak frame',motion[e.argmax()],'peak step',1000*norm(np.diff(old['hands'][motion,1],axis=0)).max())
    return d

if __name__=='__main__':
    # Use the fitted parameters exported with this project, or those from a fresh fit.
    est='selected.npz' if '--selected' in sys.argv else 'estimate.npz'
    obj=merge(D/est)
    np.savez_compressed(D/'pose.npz',**obj)
