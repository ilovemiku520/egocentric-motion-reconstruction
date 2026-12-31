"""Final stance pass. Use the diagnostic candidate to identify poorly conditioned joint solves."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from regular import *
from scipy.ndimage import minimum_filter1d
def target_fit(s,t,g,c,proposal,limit=.134):
    k=14+4*s
    old=J[t,k:k+4];toe=old[:,3]
    # A toe cap resolves identity, but its dark centroid is not a subpixel anatomical landmark.
    # Preserve the previous fit when it already agrees within a few centimetres.
    dist=abs(t[:,None]-g[None,:,0])
    temporal=np.exp(-.5*(dist/9.)**2)*g[None,:,9]
    center=(temporal@g[:,6:8]+8*c)/(temporal.sum(1,keepdims=True)+8)
    miss=mag(center-toe[:,:2])
    elbow_speed=mag(np.diff(J[t,k-7],axis=0))
    z=np.flatnonzero(elbow_speed>.125)
    guard=np.ones(len(t))
    if len(z):guard=ramp((np.abs(t-t[0]-z[:,None]-.5).min(0)-1.5)/9.)
    # In a narrow folded configuration prefer the old position over a large, uncertain knee swivel.
    deviation=mag(proposal[t,k+1]-old[:,1])
    trust=np.minimum(1.,(limit/np.maximum(.001,deviation))**1.75)
    trust=gaussian_filter1d(minimum_filter1d(trust,3),2.1)
    lock=(guard<.01)|(miss<.025)
    lock[:2]=True;lock[-2:]=True
    fade=ramp(np.minimum(t-t[0],t[-1]-t)/12.)
    goal=guard*fade*trust*ramp((miss-.022)/.038)*ramp((42-dist.min(1))/16.)
    target=toe[:,:2]+goal[:,None]*(center-toe[:,:2])
    # Restrict the update to unprotected timestamps and smooth actual positions as well as corrections.
    I=np.eye(len(t));d=np.diff(I,axis=0);d2=np.diff(d,axis=0)
    smoother=d.T@d*1.7+d2.T@d2*48.
    Q=I+smoother
    target[lock]=toe[lock,:2]
    RHS=target-toe[:,:2]-.7*smoother@toe[:,:2]
    shift=np.zeros_like(RHS)
    shift[~lock]=np.linalg.solve(Q[~lock,:][:,~lock],RHS[~lock])
    # Keep an occluded knee from switching branches while smoothing the actual toe acceleration.
    # Permit only part of the ordinary correction in near-singular folds.
    limit=np.maximum(.014,.160-.111*ramp((deviation-.135)/.085))
    def objective(dx):
        delta=dx.reshape((-1,2))
        deviation=delta+toe[:,:2]-target
        grad=deviation.copy()
        cost=(deviation**2).sum()
        lengths=mag(delta)
        excess=np.maximum(0.,lengths-limit)
        cost+=10*(excess**2).sum()
        grad+=10*excess[:,None]*unit(delta)
        for vec,w1,w2 in [(delta,.5,25.),(delta+toe[:,:2],2.2,68.)]:
            vel=np.diff(vec,axis=0)
            acc=np.diff(vel,axis=0)
            cost+=w1*(vel**2).sum()+w2*(acc**2).sum()
            grad[1:]+=w1*vel;grad[:-1]-=w1*vel
            g=w2*acc
            excessive=np.maximum(0.,mag(acc)-.0021)
            cost+=1100*(excessive**2).sum()
            g+=1100*excessive[:,None]*unit(acc)
            grad[2:]+=g;grad[1:-1]-=2*g;grad[:-2]+=g
        return cost,(grad*2).ravel()
    sol=minimize(objective,shift.ravel(),method='L-BFGS-B',jac=True,bounds=[(0.,0.) if fixed else (-.22,.22) for fixed in np.repeat(lock,2)],options=dict(maxiter=3000,ftol=1.e-11))
    print('Toe smoothing',sol.message,sol.nit)
    shift=sol.x.reshape((-1,2))
    u=toe.copy();u[:,:2]+=shift
    strength=np.where(lock,0.,np.clip(mag(shift)/np.maximum(miss,.005),.01,1.))
    return u,strength
def run():
    proposal=load(P/'regular.npz')['J'];out=J.copy();details=[]
    for s,t,g,c in anchors(np.load(P/'candidates.npy')):
        k=14+4*s
        # Complete the low stationary interval without changing any existing gait sample.
        hold=(np.max(abs(auto['gait']),1)<1e-6)&(np.max(auto['swing'],1)<.001)&(np.max(stance,1)<.02)&(cam[:,2]<1.34)
        t=next(group for group in runs(hold) if np.isin(t,group).all())
        target,strength=target_fit(s,t,g,c,proposal)
        out[t,k:k+4],u=optimize(t,s,target,strength)
        for m,i in enumerate(t):
            details.append([i,s,strength[m],np.rad2deg(u[m]),*out[i,k+3,:2],*mag(out[i,k+1:k+4]-J[i,k+1:k+4])*1000])
    with (P/'final.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('frame side influence swivel_deg toe_x toe_y knee_move_mm ankle_move_mm toe_move_mm'.split());w.writerows(details)
    np.savez_compressed(P/'candidate.npz',J=out)
if __name__=='__main__':run()

