"""Robust estimate of incremental rotation and translation from sparse stereo-temporal associations."""
from track import *
def visual(o,U,reg=0.0):
    if len(o)<10:
        return np.zeros(3),U,0,np.nan,np.nan
    x,y,d,e=o[:,:3],o[:,3:6],o[:,6],o[:,7]
    T=np.zeros(3)
    L=U.copy()
    for scale in [.025,.012,.007,.004,.003,.0028]:
        b=y@L.T
        v=x-d[:,None]*T
        length=norm(v)
        err=v-b*(v*b).sum(1)[:,None]
        W=1/(1+(norm(err)/scale)**2)/(1+(e/.003)**2)
        # Linearized angular errors in the first camera frame
        ident=np.eye(3)
        D=(ident-b[...,None]*b[:,None,:])*d[:,None,None]
        A=np.concatenate((D,np.cross(ident[None],b[:,None,:]).transpose(0,2,1)*length[:,None,None]),axis=2)
        M=A.reshape(-1,6)
        WT=(A*W[:,None,None]).reshape(-1,6).T
        H=WT@M+np.eye(6)*.0001
        rhs=WT@err.flatten()
        H[3:,3:]+=reg*ident
        rhs[3:]-=reg*Rot.from_matrix(L@U.T).as_rotvec()
        step=np.linalg.solve(H,rhs)
        T+=step[:3]
        L=Rot.from_rotvec(step[3:]).as_matrix()@L
    res=norm(err)
    return T,L,np.sum(res<.008),np.median(res)*250,np.median(norm(x-y@U.T))*250
def load():
    obs=np.load(HERE/'observations.npz')
    return np.split(obs['data'].astype(float),obs['bounds'][1:-1])
def run():
    Rs=np.load(HERE/'rotation.npy')
    U=Rs[:-1].transpose(0,2,1)@Rs[1:]
    obs=load()
    ts,ls,n,err,init=map(np.array,zip(*(visual(o,u) for o,u in zip(obs,U))))
    np.savez(HERE/'visual.npz',ts=ts,ls=ls,n=n,err=err,init=init)
    print('Median adjacent support', np.median(n))
if __name__=='__main__': run()
