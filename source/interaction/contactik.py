from roll import *
from pinch import *
def solve_slide(name,offset,target,slack=1):
    weight=T([.75,.22,.14,.05,.05,.4,.24,.07,.05,.23,.25,.45,.46,.3,.2,.2,.2,.21,.21,.21,.21])
    init=pilot['p'].copy()
    baseline=start(F)
    bounds=np.stack([(low-init)/sc,(high-init)/sc],-1).reshape(-1,2)
    cm=T(init);scale=T(sc);A0=T(V['axes'][F,1]);ref=T(1000*(pilot['h']-HH[:,:1]))
    ids=[3,4,7,8];goal=T(1000*(target[:,ids]-HH[:,:1]))
    pose0=V['J'][F,10];shoulder=T(1000*(pose0-HH[:,0]))
    a0=T(o['a']-HH[:,0])[:,None]*1000;u=T(unit(o['b']-o['a']))[:,None];L=T(mag(o['b']-o['a'])*1000)[:,None,None];rs=T(rad.flatten()+o['radius'][0]*1000)
    idx=np.arange(1,21).reshape(5,4)[:,:3].flatten()
    xi=T(np.linspace(0.,1.,7))[None,None,:,None]
    keep=[0,1,3,4,6,7,8,9,10,11,12,13,14]
    def loss(x,stiff):
        y=T(x.reshape(N,-1)).requires_grad_()
        p=y*scale+cm;dt=p[:,:3];rot=euler(p[:,3:6]);ang=p[:,6:31].reshape(N,5,5)
        local=forward(ang,p[:,31:]);pose=dt[:,None]+local@(rot@A0).transpose(1,2)
        change=pose-ref
        obj=ss(y[:,3:])*.56+ss(y.diff(dim=0))*1.2+.22*ss(change.diff(dim=0))+.31*ss(change.diff(n=2,dim=0))
        obj+=.4*(weight*length(change).square()).sum()+1.4*ss((length(dt-shoulder)-582).relu())
        e=pose[:,ids]-goal
        obj+=stiff*ss(e)
        b=(pose[:,idx,None]+(pose[:,idx+1,None]-pose[:,idx,None])*xi).reshape(N,-1,3)-a0
        g=length(b-u*(b*u).sum(-1,keepdim=True).relu().minimum(L)).reshape(N,-1,7).amin(-1)-rs
        obj+=110*ss((.25-g[:,keep]).relu())
        l,dl=barrier.check(local.detach().numpy(),gauge,planes)
        t.autograd.backward([obj,local],[None,T(dl)*51])
        return obj.item()+l*51,y.grad.numpy().ravel()
    x=np.zeros_like(init)
    for stiff,n in [(13,65),(150,75),(2300,115)]:
        res=minimize(loss,x.ravel(),args=(stiff,),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':n,'ftol':1e-8})
        x=res.x.reshape(N,-1)
    p=init+x*sc;h=restore(F,p)['hands']
    print(name,np.array(metrics(h)),np.percentile(mag(h[:,ids]-target[:,ids])*1000,[50,98]),flush=True)
    np.savez(D/(name+'.npz'),p=p,h=h,offset=offset)
if __name__=='__main__':
    for a in sys.argv[1:]:
        offset=[float(n) for n in a.split(',')]
        solve_slide('move_'+a,offset,proposal(*offset))
