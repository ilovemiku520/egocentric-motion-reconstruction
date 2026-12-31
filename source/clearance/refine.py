"""Refine a recorded landmarks track with exact limb FK, competing swivel hypotheses, and a continuous sequence fit."""
from contact import *
import argparse, sys, torch, time
import scipy.optimize as so
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,str(ROOT.parent))
from stereo import base as baseline,project,ray
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
def ten(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float64)
def sq(x):return x.square().sum()
def norm(x):return torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp(min=1.e-10)
def unit(x):return x/norm(x)
def dot(x,y):return (x*y).sum(-1,keepdim=True)
def swivel(start,end,oldstart,oldmid,oldend,a,b,delta):
    u=unit(end-start);l=norm(end-start)
    src=unit(oldend-oldstart)
    raw=oldmid-oldstart;plane=raw-src*dot(raw,src)
    beta=unit(plane-u*dot(plane,u))
    pole=beta*torch.cos(delta)+torch.linalg.cross(u,beta)*torch.sin(delta)
    d=(a*a-b*b+l*l)/(2*l)
    radius=(a*a-d*d).clamp(min=1e-9).sqrt()
    return start+d*u+radius*pole
def projerr(x,ray):
    return x-ray*dot(x,ray)
def hub(x,sig):return (torch.sqrt(1.+(x/sig).square())-1.).sum()*2.
def timecost(x,s1,s2):
    return sq(torch.diff(x,dim=0)/s1)+sq(torch.diff(x,n=2,dim=0)/s2)
class Fit:
    def __init__(self,hfile):
        self.a=dict(np.load(ROOT.parent/'landmarks/pose-landmarks.npz'))
        a=self.a;j=a['J'];n=len(j)
        h=np.load(hfile)['hands'] if hfile else a['hands']
        assert np.array_equal(np.isfinite(h).all((-2,-1)),a['status']>0)
        valid=a['status']>0
        self.hh=h
        self.n=n;self.j0=ten(j)
        self.S,self.E,self.W,self.M,self.H,self.K,self.A=[self.j0[:,[k,k+4]] for k in (6,7,8,9,14,15,16)]
        self.axis=ten(np.stack([np.cos(a['yaw']),np.sin(a['yaw']),np.zeros(n)],axis=-1))
        self.fw=ten(np.stack([-np.sin(a['yaw']),np.cos(a['yaw']),np.zeros(n)],axis=-1))
        self.up=ten(np.array([0.,0.,1.]))
        d=j[:,2]-j[:,0];self.bend0=ten(np.arctan2(np.linalg.norm(d[:,:2],axis=1),d[:,2]))[:,None]
        self.crouch=((.86-self.j0[:,0:1,2])/.39).clip(0,1)
        self.limit=((.891-norm(self.H-self.A).amax(1))/.10).clip(0,1)
        q=np.nan_to_num(h-h[:,:,:1])
        c0=.6*q[:,:,[5,9,13,17]].mean(2)
        # Represent missing palms by the same neutral rounded end-effector as the unmodified renderer.
        neutral=arr_unit(j[:,[9,13]]-j[:,[8,12]])
        q[~valid]=neutral[~valid][:,None]*np.linspace(.012,.084,21)[None,:,None]
        c0[~valid]=neutral[~valid]*.045
        self.rel=ten(np.concatenate([q,c0[:,:,None]],axis=2))
        self.mrel=ten(np.where(valid[:,:,None],q[:,:,[5,9,13,17]].mean(2),j[:,[9,13]]-j[:,[8,12]]))
        self.info,self.pairs,self.groups=layout()
        self.cam=ten(np.stack([a['cam'],a['cam']+a['R']@baseline],1))[:,:,None]
        self.rays=[unit(t[:,None]-self.cam) for t in [self.W,self.E,self.K]]
        body=np.load(ROOT.parent/'body/pose-body.npz')
        c=np.load(ROOT.parent/'body/final_cues.npz')['score']
        self.ec=ten(np.clip(body['score'][:,[7,11]],0,1))[:,:,None]
        self.wc=ten(np.maximum(body['score'][:,[8,12]]*.70,np.choose(a['status'],[.0,.44,.70,1.])))[:,:,None]
        self.kc=ten(c[:,:,:,0].max(1).clip(0,1))[:,:,None]
        def cueobs(b,conf):
            rr=np.stack([ray(b[:,l,:,0],l) for l in [0,1]],axis=1)
            return ten(np.einsum('ntv,nesv->nest',a['R'],rr)),ten(conf[:,:,:,0,None])
        self.kguide=cueobs(np.load(ROOT.parent/'body/final_cues.npz')['uv'],c)
        obs=np.load(ROOT.parent/'observations.npz')
        self.eguide=cueobs(obs['uv'],obs['scores'])
        self.uphand=ten(arr_unit(q[:,:,[5,9,13,17]].mean(2)))
        self.visible=ten(valid.astype(float))[:,:,None]
        self.rng=[norm(t[:,None]-self.cam).clip(.32,1.85) for t in [self.W,self.E,self.K]]
        x=torch.zeros((n,11));self.zero=x.numpy().copy()
        self.start=self.model(x)[0].numpy()
        same=[i for i in range(22) if i not in (9,13)]
        assert np.max(np.abs(self.start[:,same]-j[:,same]))<1e-6
        self.closeness=ten(np.clip(gaussian_filter1d((framecost(self.start,self.info,self.pairs)>.000001).astype(float),2.4)*2,.04,1))[:,None,None]
        self.calls=0
    def model(self,x):
        # One shared pelvis rotation about the upper trunk. Fixed camera, head, chest, shoulders, ankles and toes.
        z=self.j0; pitch=.088*x[:,10:11]*self.crouch*self.limit
        b=self.bend0+pitch
        offset=.534*(self.fw*(torch.sin(self.bend0)-torch.sin(b))+self.up*(torch.cos(self.bend0)-torch.cos(b)))
        hips=self.H+offset[:,None]
        y=x[:,:10].view(-1,2,5)
        proposed=self.W+.032*y[:,:,2:5]
        r=proposed-self.S
        w=self.S+unit(r)*norm(r).clip(.174,.581)
        e=swivel(self.S,w,self.S,self.E,self.W,.316,.267,.215*y[:,:,:1])
        k=swivel(hips,self.A,self.H,self.K,self.A,.45,.445,.13*y[:,:,1:2])
        j=z.clone();j[:,0]+=offset;j[:,1]+=.50*offset
        j[:,[7,11]]=e;j[:,[8,12]]=w;j[:,[9,13]]=w+self.mrel
        j[:,[14,18]]=hips;j[:,[15,19]]=k
        points=(w[:,:,None]+self.rel).flatten(1,2)
        ref=j[:,[0,2]]
        nodes=torch.cat([j,points,ref-.071*self.axis[:,None],ref+.071*self.axis[:,None]],dim=1)
        return nodes,e,w,k,offset,proposed,hips
    def cost(self,xx):
        x=ten(xx.reshape(-1,11)).requires_grad_()
        nodes,e,w,k,u,tgt,hips=self.model(x)
        de=e-self.E;dw=w-self.W;dk=k-self.K
        y=x[:,:10].view(-1,2,5)
        shift=(self.closeness*1.45+.60)
        loss=sq(u/.061)+timecost(u,.022,.016)
        loss=loss+sq(de/.128)+sq(dk/.092)+sq(dw/(.093-.057*self.wc))
        loss=loss+sq((w-tgt)/.019)+sq((norm(hips-self.A)-.893).relu()/.00055)
        loss=loss+sq(.22*y[:,:,0])+sq(.26*y[:,:,1])+sq(.25*x[:,10])
        loss=loss+sq((y[:,:,0].abs()-5.1).relu()/.24)+sq((y[:,:,1].abs()-5.1).relu()/.25)
        # Robust calibrated two-view directional tethers, normalized by working distance.
        for l,(change,cf,sc) in enumerate([(dw,self.wc,.011),(de,self.ec,.107),(dk,self.kc,.033)]):
            perp=projerr(change[:,None],self.rays[l])/self.rng[l]
            loss=loss+hub(perp*(cf[:,None]*.94+.06),sc)
        for pos,(rr,score),size,threshold,scale in [(k,self.kguide,.107,.12,.18),(e,self.eguide,.130,.23,.54)]:
            rayerr=projerr(pos[:,None]-self.cam,rr)
            conf=((score-threshold)/scale).clip(0,1)
            loss=loss+hub(rayerr*conf,size)
        # A feasible wrist direction makes palm/forearm contact less likely.
        loss=loss+sq((.33-dot(unit(w-e),self.uphand)).relu()*self.visible/.17)
        loss=loss+sq((norm(dw)-.092).relu()/.026)
        # Coherent displacements and a modest prior on actual joint acceleration.
        loss=loss+timecost(dw,.047,.040)+timecost(dk,.043,.033)+timecost(de,.054,.042)
        loss=loss+hub(torch.diff(k,n=2,dim=0)/.062,1.)*.45+hub(torch.diff(e,n=2,dim=0)/.067,1.)*.45
        loss=loss+sq(torch.diff(y[:,:,:2],dim=0)/3.2)
        # Keep the knee from crossing the sagittal mid-plane, and disfavor bend reversals.
        side=ten(np.array([[[-1.],[1.]]]))
        lateral=dot(k-hips,self.axis[:,None])*side
        loss=loss+sq((-.045+.057*self.crouch[:,None]-lateral).relu()/.021)
        loss=loss+sq((-.085-dot(k-(hips+self.A)*.5,self.fw[:,None])).relu()/.025)
        # Backpropagate the contact penalty through the same FK as the visual and temporal residuals.
        val,d=collision(nodes.detach().numpy(),self.info,self.pairs)
        fac=1./self.sigma**2
        torch.autograd.backward([loss,nodes],[None,ten(d)*fac])
        self.calls+=1
        if self.calls%30==0:print(self.calls,'cost',round(loss.item(),2),'overlap',round(val,7),'seconds',round(time.perf_counter()-self.clock,1),flush=True)
        return (loss.item()+fac*val,x.grad.numpy().ravel())
    def export(self,x,out):
        nodes,e,w,k,u,tgt,hips=self.model(ten(x.reshape(-1,11)))
        a=self.a.copy();j=nodes.numpy()[:,:22].copy()
        a['hands']=self.hh+(w-self.W).numpy()[:,:,None];a['J']=j
        assert np.array_equal(j[:,[16,17,20,21]],self.a['J'][:,[16,17,20,21]])
        assert np.max(np.abs(np.linalg.norm(hips.numpy()-k.numpy(),axis=-1)-.45))<.0005
        assert np.allclose(a['hands'][:,:,0][a['status']>0],w.numpy()[a['status']>0])
        print('max/p95 movement mm wrist elbow knee pelvis')
        for d in [w-self.W,e-self.E,k-self.K,u]:
            print(np.percentile(norm(d).numpy()*1000,[50,95,100]).round(2))
        np.savez_compressed(ROOT/out,**a)
        np.save(ROOT/(Path(out).stem+'-vars.npy'),x.reshape(-1,11))
    def run(self,source,out,steps):
        self.clock=time.perf_counter()
        if source:
            x=np.load(source)
        else:
            x=self.zero.copy()
            seed0=seed(self.start,self.info,self.pairs,self.groups)
            x[:,:10].reshape(-1,2,5)[:,:,:2]=seed0/np.array([.215,.13])
            np.save(ROOT/'seed.npy',x)
            print('initialized',time.perf_counter()-self.clock,flush=True)
        for sigma,num in steps:
            self.sigma=sigma
            r=so.minimize(self.cost,x.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':num,'maxcor':10,'ftol':1e-9,'gtol':1e-6,'maxls':30})
            print('phase',self.sigma,r.message,r.nit,round(r.fun,2),flush=True)
            x=r.x.reshape(-1,11)
        self.export(x,out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start');p.add_argument('--hands');p.add_argument('--out',default='body.npz')
    p.add_argument('--steps',default='0.023:58,0.009:68,0.004:64')
    args=p.parse_args()
    Fit(args.hands).run(args.start,args.out,[(float(v.split(':')[0]),int(v.split(':')[1])) for v in args.steps.split(',')])
