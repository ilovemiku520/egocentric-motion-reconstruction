"""Optimise plausible articulations and depth jointly. Inputs are tracking and stereo object tracks only."""
from physical import *
import torch as t
import time,json,hashlib
from scipy.optimize import minimize
sys.path.insert(0,str(ROOT/'palms'))
import hand_barrier as barrier
t.set_num_threads(1);t.set_default_dtype(t.float64)
def T(x):return t.as_tensor(np.ascontiguousarray(x),dtype=t.float64)
def length(x):return t.linalg.vector_norm(x,dim=-1)
def ss(x):return x.square().sum()
def off(x,d):return x-(x*d).sum(-1,keepdim=True)*d
def euler(x):
    a,b,c=x.unbind(-1)
    p,q,r=a.cos(),b.cos(),c.cos();u,y,w=a.sin(),b.sin(),c.sin()
    return t.stack([r*q,r*y*u-w*p,r*y*p+w*u,w*q,w*y*u+r*p,w*y*p-r*u,-y,q*u,q*p],-1).reshape(-1,3,3)
base=v['roots_mm'];roots=T(base[:,None]);lens=T(v['lengths_mm'][:,:,None])
rest=np.zeros((21,3));rest[1::4]=base
gauge=barrier.casing(rest);planes=barrier.supports(rest,np.eye(3),gauge)
def forward(q,cmc):
    n=len(q)
    s,f,b,d,tw=q.unbind(-1)
    v=t.stack((s.sin(),s.cos(),s*0),-1);z=T([0.,0.,1.])
    l=t.stack((-s.cos(),s.sin(),s*0),-1)
    first=f.cos()[...,None]*v+f.sin()[...,None]*z
    bend=tw.cos()[...,None]*(f.cos()[...,None]*z-f.sin()[...,None]*v)+tw.sin()[...,None]*l
    turns=t.stack([b*0,b,b+d],2)[...,None]
    dirs=first[:,:,None]*turns.cos()+bend[:,:,None]*turns.sin()
    u,y=cmc.unbind(-1);x0,y0,z0=base[0]
    x=x0*u.cos()-y0*u.sin();v=x0*u.sin()+y0*u.cos()
    root=t.stack([x*y.cos()-z0*y.sin(),v,x*y.sin()+z0*y.cos()],-1)
    fixed=t.cat([root[:,None,None],roots[None,1:].expand(n,-1,-1,-1)],1)
    pos=fixed+(dirs*lens).cumsum(2)
    return t.cat([q.new_zeros((n,1,3)),t.cat([fixed,pos],2).reshape(n,20,3)],1)
lo=np.radians([[-30,7,-8,-5,44]]+[[-23,-14,0,0,-14]]*4)
hi=np.radians([[60,78,62,76,164]]+[[23,88,106,77,14]]*4)
scale=np.r_[10.,10.,10.,.075,.075,.075,np.tile([.16,.16,.23,.33,.24],5),.19,.19]
def gate(o):
    F=o['frames'];s=o['side'];scene=o['scene'];h=H[F,s,4::4]
    a,b=o['a'],o['b'];delta=[]
    for eye in (0,1):
        x=st.project((np.concatenate([a[:,None],b[:,None],h],1)-C[F,None])@R[F],eye)
        u=x[:,1:2]-x[:,:1];d=x[:,2:]-x[:,:1]
        delta.append(mag(d-u*(dot(u,d)/dot(u,u)).clip(0,1)[:,:,None]))
    de=np.mean(delta,0)
    # Use both projected proximity and a capture range to reject incidental alignment.
    z=h-a[:,None];u=(b-a)[:,None];geo=1000*mag(z-u*(dot(z,u)/dot(u,u)).clip(0,1)[:,:,None])
    def ramp(x,a,b):return ((b-x)/(b-a)).clip(0.,1.)
    if scene=='drawer':prob=ramp(de[:,1:4].min(1),9,18)*ramp(geo[:,1:4].min(1),132,165)
    if scene=='door':prob=ramp(de[:,1:4].min(1),15,24)*ramp(geo[:,1:4].min(1),48,77)
    if scene=='handle':prob=ramp(de[:,1:3].min(1),10,17)*ramp(geo[:,1:3].min(1),50,89)
    if scene=='stirrer':prob=ramp(de[:,:2].min(1),6,14)*ramp(geo[:,:2].min(1),55,82)
    if scene=='drawer':
        z=np.load(P/scene/'contours.npz')
        x=st.project((np.stack([a,b],1)-C[F,None])@R[F])
        u=x[:,1:2]-x[:,:1];t=z['q'][:,0]-x[:,:1]
        delta=np.where(z['w'][:,0]>.38,t[:,:,1]-t[:,:,0]*u[:,:,1]/u[:,:,0],200.)
        prob*=ramp(delta.min(1)*2.5,6,16)
    return gf(prob,1.25).clip(0.,1.)
def setup(o):
    F=o['frames'];s=o['side'];scene=o['scene'];n=len(F);h=H[F,s]
    a,b=o['a'],o['b'];axis=unit(b-a)
    A=T(1000*(a-h[:,0]))[:,None,None];U=T(axis)[:,None,None];L=T(mag(a-b)*1000)[:,None,None,None]
    def radial(x):
        y=x-A
        return y-U*t.minimum((y*U).sum(-1,keepdim=True).relu(),L)
    if 'center' in o:
        axes=T(o['axes']);center=T((o['center']-h[:,0])*1000)[:,None];half=T(1000*o['halfsize'])[:,None]
    rs=T(rad.reshape(1,15));rr=T(o['radius']*1000)[:,None,None]
    frac=T(np.linspace(0.,1.,7))[None,None,:,None]
    def distance(points):
        y=points[:,1:].reshape(n,5,4,3);x=y[:,:,:3]+0
        p=x.reshape(n,15,1,3)+frac*(y[:,:,1:]-x).reshape(n,15,1,3)
        if 'center' in o:
            w=(p.reshape(n,-1,3)-center)@axes
            z=w.abs()-half
            dist=(length(z.relu())+z.amax(-1).clamp(max=0)).reshape(n,15,-1)
        else:dist=length(radial(p))-rr
        return (dist.amin(2)-rs).reshape(n,5,3)
    q0=v['angles'][F,s];cm0=v['thumb_cmc'][F,s];A0=T(v['axes'][F,s])
    ref=T(1000*(h-h[:,:1]))
    sight=[T(unit(h-C[F,None]-origin)) for origin in [0.,(R[F]@st.base)[:,None]]]
    chest=T(1000*(J[F,2]-h[:,0]));shoulder=T(1000*(J[F,6+4*s]-h[:,0]))
    active=gate(o);weights=T(active*o['confidence'].clip(.52,1.))[:,None]
    fingers={'stirrer':[1.,1.,0.,0.,0.],'drawer':[0.,.94,1.,.06,0.],'door':[0.,.18,1.,0.,0.],'handle':[0.,1.,.42,0.,0.]}[scene]
    fw=T(fingers)[None]
    contours=[]
    if scene!='stirrer':
        contour=np.load(P/scene/'contours.npz')
        for e in [0,1]:
            score=contour['w'][:,e].copy()
            if scene=='handle':score[:,1:]=0
            observed=contour['q'][:,e].copy();observed[:,:,1]-=.80
            ray=st.ray(observed,e)@R[F].transpose(0,2,1)
            origin=C[F]+((R[F]@st.base) if e else 0)
            exposure=weights*T(score)
            contours.append((T(ray),T(1000*(h[:,0]-origin))[:,None],exposure))
    clearance=T([1.35,.25,.3,.29,.3,.3,.4,.5,.6,.3,.36,.4,.52,.29,.33,.4,.5,.24,.3,.32,.4])
    if scene=='stirrer':
        direction=unit((h[:,4]-C[F])-axis*dot(h[:,4]-C[F],axis)[:,None])
        pinch=T(direction)[:,None]
    init=np.c_[np.zeros((n,6)),q0.reshape(n,-1),cm0]
    lower=np.r_[[-135.]*3,[-.56]*3,lo.ravel(),np.radians([-23,-17])]
    upper=np.r_[[135.]*3,[.56]*3,hi.ravel(),np.radians([22,23])]
    bounds=np.stack([(lower-init)/scale,(upper-init)/scale],-1).reshape(-1,2)
    cm=T(init);sc=T(scale)
    def loss(x,strength):
        y=T(x.reshape(n,-1)).requires_grad_()
        p=y*sc+cm;dt=p[:,:3];rot=euler(p[:,3:6]);ang=p[:,6:31].reshape(n,5,5)
        local=forward(ang,p[:,31:]);pose=dt[:,None]+local@(rot@A0).transpose(1,2)
        d=pose-ref
        # Keep both angular projections stable while allowing depth correction.
        obj=.025*ss(d)+sum(.5*(clearance*length(off(d,z)).square()).sum() for z in sight)
        obj+=ss(y[:,3:6]*3.9)+ss(y[:,6:]*3.25)+.022*ss(dt)
        obj+=ss(19*(ang[:,1:,3]-.65*ang[:,1:,2]))
        obj+=.125*ss(d.diff(dim=0))+.20*ss(d.diff(n=2,dim=0))+8*ss(y[:,3:].diff(dim=0))
        obj+=.45*ss((pose[:,4::4]-chest[:,None]).diff(n=2,dim=0))
        obj+=4*ss((length(dt-shoulder)-582).relu())+170*ss((length(dt-chest)-771).relu())
        gap=distance(pose);pads=gap[:,:,2]
        obj+=(strength*ss((.42-gap).relu())+48*(weights**2*fw*(pads-.16).square()).sum())
        tips=pose[:,4::4]
        for directions,offset,vis in contours:
            error=off(tips[:,1:4]+offset,directions)
            obj+=6.5*(vis*(t.sqrt(1+error.square().sum(-1)/361)-1)*722).sum()
        if scene=='stirrer':
            # Signed radial support, with the visible thumb in front and opposing finger behind.
            vdir=radial(tips[:,:,None])[:,:,0];side=(vdir[:,:2]*pinch).sum(-1)
            obj+=19*ss(weights*(9-side*T([-1.,1.])).relu())
            obj+=2*ss(weights*((tips[:,0]-tips[:,1]).mul(U[:,0,0]).sum(-1,keepdim=True).abs()-24.).relu())
        if scene=='drawer':
            obj+=14*ss(weights*(length(radial(tips[:,1:3,None])[:,:,0])-17.).relu())
            z=(tips[:,1:3]-center)@axes
            obj+=8*ss(weights*(half[:,:,2]-z[:,:,2]-1.).relu())
        if scene=='door':
            z=(tips[:,1:3]-center)@axes
            obj+=12*ss(weights*(z[:,:,1]+half[:,:,1]+7.3))
            obj+=7*ss(weights*(z[:,:,0].abs()-half[:,:,0]+2).relu())
        l,dl=barrier.check(local.detach().numpy(),gauge,planes)
        t.autograd.backward([obj,local],[None,T(dl)*strength])
        return obj.item()+l*strength,y.grad.numpy().ravel()
    return init,active,bounds,loss
def construct(o,p,alpha):
    s=o['side'];F=o['frames'];j=6+4*s;N=len(F)
    a=v['angles'][F,s];cm=v['thumb_cmc'][F,s];old=v['axes'][F,s]
    w=alpha[:,None];q=a+w[:,:,None]*(p[:,6:31].reshape(-1,5,5)-a);thumb=cm+w*(p[:,31:]-cm)
    axes=euler(T(w*p[:,3:6])).numpy()@old
    goal=H[F,s,0]+.001*w*p[:,:3]
    block=J[F,j:j+4].copy();chest=J[F,2]
    S,E,W=block[:,0],block[:,1],block[:,2]
    axis=unit(goal-chest);ld=mag(goal-chest);ac=unit(S-chest);ls=mag(S-chest)
    th=np.arccos(dot(axis,ac).clip(-1,1))
    maxth=np.arccos(((ld**2+ls**2-.58245**2)/(2*ls*ld)).clip(-1,1))
    turn=(th-maxth).clip(0,.85)
    DS=chest+np.einsum('kij,kj->ki',Rot.from_rotvec(unit(np.cross(ac,axis))*turn[:,None]).as_matrix(),S-chest)-S
    for i in range(N):
        if not alpha[i]:continue
        e,z=arm(S[i],E[i],W[i],goal[i]-DS[i])
        block[i,:3]=np.stack([S[i],e,z])+DS[i]
    hand=block[:,2:3]+fk(q,thumb)@axes.transpose(0,2,1)
    block[:,3]=hand[:,[5,9,13,17]].mean(1)
    return dict(J=block,hands=hand,angles=q,thumb_cmc=thumb,axes=axes)
def update(d,o,item,mask):
    s=o['side'];F=o['frames'][mask];j=6+4*s
    for name,val in item.items():
        if name=='J':d[name][F,j:j+4]=val[mask]
        else:d[name][F,s]=val[mask]
def optimize(o):
    F=o['frames'];s=o['side'];n=len(F);h=H[F,s];scene=o['scene']
    start=time.time()
    init,active,bounds,loss=setup(o)
    # Freeze phases that are well outside the capture range.
    use=gf(active,2.0).clip(0.,1.)
    alpha=np.clip(use*40.,0.,1.)
    # At a truncated track use a transition outside its supported range instead of weakening contact within it.
    tip=h[:,4 if scene=='stirrer' else 8]
    seg=o['b']-o['a'];aim=o['a']+seg*(dot(tip-o['a'],seg)/dot(seg,seg)).clip(0,1)[:,None]
    for kind in range(3):
        x=np.zeros_like(init)
        if kind:
            shift=aim-tip+(1 if kind==1 else -1)*.018*unit(C[F]-tip)
            x[:,:3]=100*shift*active[:,None]
            x[:,6+5+1]=(kind*2-3)*1.5*active
        for w,it in [(32,57),(220,87)]:
            res=minimize(loss,x.ravel(),args=(w,),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':it,'ftol':5.e-8,'maxcor':12})
            x=res.x.reshape(n,-1)
        p=init+x*scale
        out=construct(o,p,alpha)
        gap,kick,count=probe(o,out['hands'])
        print(scene,kind,round(time.time()-start,1),round(res.fun/n,2),int((gap.min((1,2))< -3).sum()),np.round(np.median(gap[active>.5,:,-1],axis=0),1),round(float(kick.max()),3),'arm',round(1000*float(mag(out['J'][:,0]-J[F,6+4*s]).max()),1),'shift',round(1000*float(mag(out['hands']-h).max()),1))
        np.savez(P/scene/f'seed{kind}.npz',p=p,alpha=alpha,active=active,energy=res.fun/n,gap=gap,kick=kick)
if __name__=='__main__':
    for scene in sys.argv[1:] or scenes:optimize(load(scene))
