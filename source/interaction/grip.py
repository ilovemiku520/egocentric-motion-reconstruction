"""Full sequence two-pad grasp with a rigid stereo shaft and compliant contact."""
from contact_scene import *
from object_fit import T, t, forward, euler, ss, length, off, lo, hi, barrier, gauge, planes, minimize, update
import time
from scipy.ndimage import median_filter
sc=np.r_[6.,6.,6.,.037,.037,.037,np.tile([.075,.083,.14,.225,.148],5),.107,.107]
low=np.r_[[ -.0-130]*3,[-.74]*3,lo.ravel(),np.radians([-23,-17])]
high=np.r_[[130.]*3,[.74]*3,hi.ravel(),np.radians([22,23])]
def start(f,side=1):
    return np.c_[np.zeros((len(f),6)),V['angles'][f,side].reshape(len(f),25),V['thumb_cmc'][f,side]]
def restore(f,p,s=1):
    j=6+4*s
    hand=V['hands'][f,s];q=p[:,6:31].reshape(-1,5,5);thumb=p[:,31:33];axes=euler(T(p[:,3:6])).numpy()@V['axes'][f,s]
    goal=hand[:,0]+.001*p[:,:3]
    block=V['J'][f,j:j+4].copy();chest=V['J'][f,2];S,E,W=block[:,0],block[:,1],block[:,2]
    axis=unit(goal-chest);ld=mag(goal-chest);ac=unit(S-chest);ls=mag(S-chest)
    th=np.arccos(dot(axis,ac).clip(-1,1))
    maxth=np.arccos(((ld**2+ls**2-.58249**2)/(2*ls*ld)).clip(-1,1))
    turn=(th-maxth).clip(0,.85)
    DS=chest+np.einsum('kij,kj->ki',Rot.from_rotvec(unit(np.cross(ac,axis))*turn[:,None]).as_matrix(),S-chest)-S
    for i in range(len(f)):
        e,z=arm(S[i],E[i],W[i],goal[i]-DS[i])
        block[i,:3]=np.stack([S[i],e,z])+DS[i]
    hand=block[:,2:3]+fk(q,thumb)@axes.transpose(0,2,1)
    block[:,3]=hand[:,[5,9,13,17]].mean(1)
    return dict(J=block,hands=hand,angles=q,thumb_cmc=thumb,axes=axes)
def install(d,f,p,s=1):
    o=dict(frames=f,side=s);item=restore(f,p,s)
    update(d,o,item,np.ones(len(f),bool))
def readshaft():
    o=dict(np.load(D/'shaft/object.npz'));assert np.array_equal(o['frames'],F)
    assert np.ptp(mag(o['b']-o['a']))<1e-5
    return o
def setup(o,compression=.72):
    info=np.load(D/'pads.npz')
    init=start(F);bounds=np.stack([(low-init)/sc,(high-init)/sc],-1).reshape(-1,2)
    cm=T(init);scale=T(sc);A0=T(V['axes'][F,1]);ref=T(1000*(HH-HH[:,:1]))
    chest=T(1000*(V['J'][F,2]-HH[:,0]));shoulder=T(1000*(V['J'][F,10]-HH[:,0]))
    sight=T(unit(HH-C[F,None]))
    q=info['q'];wt=info['wt'];axes=T(stickframe(o))
    st_len=T(1000*mag(o['b']-o['a']))[:,None]
    base=T(1000*(o['a']-HH[:,0]))[:,None];radii=T(rad.reshape(1,15))+T(o['radius']*1000)[:,None]
    rays=[]
    for e in [0,1]:
        origin=C[F]+((R[F]@st.base) if e else 0)
        vec=st.ray(q[:,e],e)@np.eye(3)
        direction=np.einsum('kij,kj->ki',R[F],vec)
        rays.append((T(1000*(HH[:,0]-origin)),T(direction),T(.4+.6*wt[:,e])))
    idx=np.arange(1,21).reshape(5,4)[:,:3].flatten()
    impact=np.array([2,5])
    keep=np.setdiff1d(np.arange(15),impact)
    # Select the nearest point along each phalanx. Interior cylinder projection, then clamp to the finite capsule.
    def position(p):
        a=p[:,idx];delta=p[:,idx+1]-a
        unclamped=-(a[:,:,:2]*delta[:,:,:2]).sum(-1)/delta[:,:,:2].square().sum(-1).clamp(min=8.)
        tt=unclamped.clamp(0.,1.)
        initial_z=a[:,:,2]+delta[:,:,2]*tt
        tc=(((initial_z.clamp(min=0).minimum(st_len)*delta[:,:,2])-(a*delta).sum(-1))/delta.square().sum(-1)).clamp(0,1)
        tau=t.where((initial_z<0)|(initial_z>st_len),tc,tt)
        pad=a+tau[:,:,None]*delta
        z=pad[:,:,2];radial=t.cat([pad[:,:,:2],(z-z.clamp(min=0).minimum(st_len))[:,:,None]],-1)
        return pad,length(radial)-radii,unclamped
    w=T([1.,.31,.24,.2,.1,.39,.31,.18,.12,.3,.25,.22,.28,.29,.32,.32,.35,.29,.28,.25,.39])
    def loss(x,hard):
        y=T(x.reshape(N,-1)).requires_grad_()
        p=y*scale+cm;dt=p[:,:3];rot=euler(p[:,3:6]);ang=p[:,6:31].reshape(N,5,5)
        local=forward(ang,p[:,31:]);pose=dt[:,None]+local@(rot@A0).transpose(1,2)
        d=pose-ref;W=(pose-base)@axes
        pad,gap,tau=position(W)
        uv=pad[:,impact,:2];along=pad[:,impact,2]
        orient=uv/length(uv)[:,:,None].clamp(min=1.e-6)
        # Keep the visible thumb on the viewer side. Opposition acts on contact normals, not fingertip centres.
        obj=.012*ss(d)+.28*(w*length(off(d,sight)).square()).sum()+ss(y[:,3:]*1.31)
        obj+=.06*ss(dt)+1.7*ss((length(dt-shoulder)-582).relu())+180*ss((length(dt-chest)-771).relu())
        obj+=ss(12*(ang[:,1:,3]-.65*ang[:,1:,2]))
        obj+=.10*ss(d.diff(dim=0))+.16*ss(d.diff(n=2,dim=0))+1.5*ss(y[:,3:].diff(dim=0))
        obj+=.08*ss(W[:,1:].diff(n=2,dim=0))+1.7*ss(along.diff(dim=0))+5*ss(along.diff(n=2,dim=0))
        obj+=min(6000.,hard*110)*ss((TARGET-tau[:,impact]))+5*ss((along-106).relu())+3*ss((31-along).relu())
        obj+=45*ss(orient[:,0,0])+2300*ss((orient[:,0,1]+.78).relu())+1050*ss(orient[:,0].diff(dim=0))
        obj+=hard*ss(gap[:,impact]+compression)+.7*hard*ss((.55-gap[:,keep]).relu())
        obj+=min(120.,.25*hard)*ss(along[:,0]-along[:,1])+min(34000.,74*hard)*ss(orient[:,0]+orient[:,1])
        # Weakly regularize the distal links in the moving frame of the stick.
        # Permit a gradual slide and rotation without fitting independent, unrelated touches.
        grip=W[:,[3,4,7,8]]
        obj+=COUPLE*ss(grip-grip.mean(0))+COUPLE*3.*ss(grip.diff(dim=0))
        for origin,direction,weight in rays:
            err=off(pose[:,4]+origin,direction)
            obj+=9*(weight*(t.sqrt(1+err.square().sum(-1)/100.)-1)*200.).sum()
        l,dl=barrier.check(local.detach().numpy(),gauge,planes)
        strength=min(hard,240.)
        t.autograd.backward([obj,local],[None,T(dl)*strength])
        return obj.item()+strength*l,y.grad.numpy().ravel()
    return init,bounds,loss
def observation(h):
    q=np.load(D/'pads.npz')['q']
    proj=np.stack([img(h[:,4:5],e)[:,0]/2.5 for e in [0,1]],1)
    return mag(proj-q)
def solve(o,path,compression=.72):
    t0=time.monotonic();init,bounds,loss=setup(o,compression)
    x=np.zeros_like(init);h=HH
    for hard,it in [(27,160),(275,165),(2400,220)]:
        ans=minimize(loss,x.ravel(),args=(hard,),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':it,'ftol':1.e-9,'maxcor':12})
        x=ans.x.reshape(N,-1)
        p=init+x*sc;h=restore(F,p)['hands']
        gaps=probe(o,h,steps=0)[0][:,:2,2]
        print(round(time.monotonic()-t0,1),hard,round(ans.fun/N,1),np.percentile(gaps,[0,10,50,90,100]).round(2),'travel',round(np.max(mag(h-HH))*1000,1),'thumb',np.percentile(observation(h),[50,90]).round(2),flush=True)
    np.savez(D/path,p=p,h=h,compression=compression)
TARGET=T([.69,.63])
if __name__=='__main__':
    import dynamic
    o=readshaft()
    for a,b,COUPLE in [(.66,.52,3.),(.72,.52,9.),(.64,.45,15.),(.77,.46,4.),(.55,.44,4.)]:
        TARGET=T([a,b]);f=f'grip{a:.2f}_{b:.2f}_{COUPLE:.0f}.npz'
        solve(o,f)
        h=np.load(D/f)['h'];r=dynamic.test(o,h)
        print('opposed',f,r['opposed'].sum(),'ang',np.round(r['angle_error_deg'][::450],1),'pos',np.round(r['center_error_mm'][::450],1),flush=True)
