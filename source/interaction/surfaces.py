"""For the remaining interactions, replace a near-surface clearance with a soft pad load only on supported reaches."""
from pinch import *
from scipy.ndimage import gaussian_filter1d
def refine(scene):
    o=load(scene);K=o['frames'];s=o['side'];h=V['hands'][K,s];n=len(K)
    init=start(K,s);bounds=np.stack([(low-init)/sc,(high-init)/sc],-1).reshape(-1,2)
    before=probe(o,h,steps=0)[0]
    # Match only pads in the nominal proximity band. Never pull a distant digit onto a surface.
    w=V['contact_weight'][K]
    believe=(w[:,None]>.55)&(before[:,:,2]<3.)
    meaningful={'drawer':[1,2],'door':[1,2],'handle':[0,1,2]}[scene]
    believe[:,[k for k in range(5) if k not in meaningful]]=False
    weight=T(believe)*T(w[:,None])
    alpha=gf(believe.any(1).astype(float),1.15).clip(0,1)*4
    alpha=np.minimum(1.,alpha)
    ray=T(unit(h-C[K,None]));ref=T(1000*(h-h[:,:1]));R0=T(V['axes'][K,s])
    cm=T(init);scale=T(sc)*.28;bounds/=.28
    rs=T(rad.reshape(1,15));ids=np.arange(1,21).reshape(5,4)[:,:3].flatten()
    if 'axes' in o:
        basis=T(o['axes']);center=T((o['center']-h[:,0])*1000)[:,None];half=T(1000*o['halfsize'])[:,None]
    else:
        first=T(1000*(o['a']-h[:,0]))[:,None];u=T(unit(o['b']-o['a']))[:,None];L=T(mag(o['b']-o['a'])*1000)[:,None,None];rs=rs+T(o['radius']*1000)[:,None]
    test=T(np.linspace(0.,1.,11))[None,None,:,None]
    def distance(pose):
        points=(pose[:,ids,None]+test*(pose[:,ids+1,None]-pose[:,ids,None])).reshape(n,-1,3)
        if 'axes' in o:
            yz=(points-center)@basis
            b=yz.abs()-half
            sdf=length(b.relu())+b.amax(-1).clamp(max=0)
        else:
            r=points-first;sdf=length(r-u*(r*u).sum(-1,keepdim=True).relu().minimum(L))
        return (sdf.reshape(n,15,-1).amin(-1)-rs).reshape(n,5,3)
    def loss(x,hard):
        y=T(x.reshape(n,-1)).requires_grad_()
        p=cm+y*scale;angles=p[:,6:31].reshape(n,5,5)
        local=forward(angles,p[:,31:]);pose=p[:,:3,None].transpose(1,2)+local@(euler(p[:,3:6])@R0).transpose(1,2)
        delta=pose-ref;gap=distance(pose)
        obj=.16*ss(delta)+ss(off(delta,ray))+.50*ss(y[:,3:])+.8*ss(delta.diff(dim=0))+.6*ss(delta.diff(n=2,dim=0))
        obj+=hard*((gap[:,:,2]+.39).square()*weight).sum()+hard*ss((-.58-gap).relu())
        l,dl=barrier.check(local.detach().numpy(),gauge,planes)
        t.autograd.backward([obj,local],[None,T(dl)*24])
        return obj.item()+24*l,y.grad.numpy().ravel()
    x=np.zeros_like(init).ravel()
    for hard,its in [(30,55),(280,95)]:
        result=minimize(loss,x,method='L-BFGS-B',args=(hard,),jac=True,bounds=bounds,options={'maxiter':its,'ftol':1.e-8})
        x=result.x
    p=init+alpha[:,None]*x.reshape(n,-1)*scale.numpy()
    out=restore(K,p,s)
    after=probe(o,out['hands'],steps=1)[0]
    print(scene,'pads',believe.sum(),'loaded',int((believe&(after[:,:,2]<0)).sum()),'worst',after.min(),'max move',1000*mag(out['hands']-h).max(),flush=True)
    np.savez(D/(scene+'.npz'),frames=K,p=p,alpha=alpha,selected=believe,after=after)
if __name__=='__main__':
    for scene in ['drawer','door','handle']:refine(scene)
