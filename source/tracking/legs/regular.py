"""Continuous stance and bend fit. Protect rapid upper-body transitions and weakly observed intervals."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from clear import *
def ramp(u):return .5-.5*np.cos(np.pi*np.clip(u,0,1))
def schedule(s,t,g,c):
    k=14+s*4;leg=J[t,k:k+4]
    # Large discontinuities in previous arm clearance imply ambiguous side of the knee. Do not force another jump.
    d=mag(np.diff(J[t,k-7],axis=0))
    z=np.flatnonzero(d>.125)
    dist=abs(t-t[0]-z[:,None]-.5).min(axis=0) if len(z) else np.full(len(t),1.e5)
    confidence=ramp((dist-1.5)/11.)
    fade=ramp(np.minimum(t-t[0],t[-1]-t)/11.)
    local=abs(t[:,None]-g[None,:,0])
    wt=np.exp(-.5*(local/9.)**2)*g[None,:,9]
    center=(wt@g[:,6:8]+8*c)/(wt.sum(1,keepdims=True)+8)
    unsupported=local.min(1)
    strength=confidence*fade*ramp((42-unsupported)/16.)
    new=leg[:,3].copy()
    delta=center-new[:,:2]
    # Bound influence where a fixed ankle would force very large changes of an inferred knee.
    full=new.copy();full[:,:2]=center
    movement=mag(ik(leg,full)[:,1]-leg[:,1])
    ratio=np.minimum(1.,.120/np.maximum(movement,1.e-5))
    strength*=gaussian_filter1d(ratio,1.7)
    new[:,:2]+=delta*strength[:,None]
    return new,strength
def optimize(t,s,targets,strength):
    k=14+4*s
    orig=J[t,k:k+4]
    seed,angles=adapted(t,s,targets)
    prior=ik(orig,targets)
    hip,knee,ankle,toe=prior.transpose(1,0,2)
    axis=unit(ankle-hip)
    center=hip+axis*dot(knee-hip,axis)[:,None]
    p=knee-center;b=np.cross(axis,p)
    template,info,pairs,lat=model(t,s)
    template[:,k:k+4]=prior
    w=np.ones(len(t))
    co=np.maximum(1.-strength,0)
    # Keep the palms pole where there is no ankle change.
    lock=strength<.002;angles[lock]=0
    template[lock,k:k+4]=orig[lock]
    def value(theta):
        c=np.cos(theta)[:,None];d=np.sin(theta)[:,None]
        K=center+p*c+b*d;deriv=b*c-p*d
        template[:,k+1]=K
        dis=K-orig[:,1]; grad=dis*(2/.112**2); loss=np.sum(dis**2)/.112**2
        for vec,sig in [(dis,.033),(K,.030)]:
            vel=np.diff(vec,axis=0);acc=np.diff(vel,axis=0)
            scale1=.80/sig**2;scale2=1.2/sig**2
            loss+=scale1*np.sum(vel**2)+scale2*np.sum(acc**2)
            grad[:-1]-=2*scale1*vel;grad[1:]+=2*scale1*vel
            grad[:-2]+=2*scale2*acc;grad[1:-1]-=4*scale2*acc;grad[2:]+=2*scale2*acc
        penalty,shape=shell.collision(template,info,pairs)
        loss+=penalty/.002**2
        grad+=shape[:,k+1]/.002**2
        scale=1/.55**2+co**4/.052**2
        loss+=np.sum(theta**2*scale)
        return loss,dot(grad,deriv)+2*theta*scale
    bounds=[(0.,0.) if x else (-.88,.88) for x in lock]
    sol=minimize(value,angles,method='L-BFGS-B',bounds=bounds,jac=True,options=dict(maxiter=230,maxcor=8,ftol=1e-9))
    print('regularized',sol.message,sol.nit,round(sol.fun,3))
    out=ik(orig,targets,sol.x)
    out[lock]=orig[lock]
    return out,sol.x
def main():
    out=J.copy();details=[]
    for s,t,g,c in anchors(np.load(P/'candidates.npy')):
        target,strength=schedule(s,t,g,c)
        k=14+4*s
        out[t,k:k+4],u=optimize(t,s,target,strength)
        for m,i in enumerate(t):
            details.append([i,s,strength[m],np.rad2deg(u[m]),*out[i,k+3,:2],*mag(out[i,k+1:k+4]-J[i,k+1:k+4])*1000])
    with (P/'regular.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('frame side influence swivel_deg toe_x toe_y knee_move_mm ankle_move_mm toe_move_mm'.split());w.writerows(details)
    np.savez_compressed(P/'regular.npz',J=out)
if __name__=='__main__':main()

