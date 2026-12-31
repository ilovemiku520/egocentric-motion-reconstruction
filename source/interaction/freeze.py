"""Finalize the artifact before scoring the new marks. Preserve upstream metadata and every unaffected array."""
from pinch import *
def make():
    d={k:x.copy() for k,x in V.items()}
    mask=d['refit']=np.zeros(len(J),dtype=bool)
    d['pad_candidate']=np.zeros((len(J),2,5),bool)
    for scn in ['door','drawer','handle']:
        z=np.load(D/(scn+'.npz'));s=int(scn!='handle');kk=z['frames'];active=z['alpha']>0
        install(d,kk[active],z['p'][active],s)
        mask[kk[active]]=True;d['pad_candidate'][kk,s]=z['selected']
    selected='move_7,-2,0,-3.npz'
    p=np.load(D/selected)['p']
    extra=np.arange(F[0]-7,F[0])
    pre=start(extra)+(.5-.5*np.cos(np.pi*np.arange(1,8)/8))[:,None]*(p[0]-start(F)[0])
    # Animate a bounded transition between actual joint configurations, with a collision barrier.
    w=(.5-.5*np.cos(np.pi*np.arange(1,8)/8))[:,None]
    pre[:,6:]=(1-w)*start(np.array([extra[0]-1]))[:,6:]+w*p[:1,6:]
    startpre=T(pre[:,6:]);unitpre=T(sc[6:])
    def clean(x):
        y=T(x.reshape(7,27)).requires_grad_()
        a=startpre+y*unitpre;local=forward(a[:,:25].reshape(-1,5,5),a[:,25:])
        loss=ss(y)+ss(y.diff(dim=0))*2
        b,grad=barrier.check(local.detach().numpy(),gauge,planes)
        t.autograd.backward([loss,local],[None,T(grad)*60])
        return loss.item()+60*b,y.grad.numpy().ravel()
    bnd=np.stack([(low[6:]-pre[:,6:])/sc[6:],(high[6:]-pre[:,6:])/sc[6:]],-1).reshape(-1,2)
    pre[:,6:]+=minimize(clean,np.zeros(7*27),method='L-BFGS-B',jac=True,bounds=bnd,options={'maxiter':130}).x.reshape(7,27)*sc[6:]
    ix=np.r_[extra,F]
    install(d,ix,np.vstack([np.clip(pre,low,high),p]))
    mask[ix]=True;d['pad_candidate'][F,1,:2]=True
    print('frames',mask.sum())
    bad=guard(d,np.flatnonzero(mask))
    print('crossings',len(bad),bad[:3])
    assert not bad
    assert np.allclose(d['hands'][F,1],np.load(D/selected)['h'])
    target=D/'pose-interaction.npz'
    np.savez_compressed(target,**d)
    manifest={x:digest(D/x) for x in ['shaft/object.npz','pads.npz','pad.py','pinch.py','surfaces.py','contact_scene.py','freeze.py','pose-interaction.npz','door.npz','drawer.npz','handle.npz']}
    for key in [selected,'grip.py','gravity.py','dynamic.py','roll.py','contactik.py','grip0.55_0.44_4.npz']:manifest[key]=digest(D/key)
    manifest['initial_pose']=digest(P/'pose-objects.npz')
    print(manifest['pose-interaction.npz'])
    (D/'frozen.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':make()
