"""Apply a measured start/end loop constraint, keep visual and inertial diagnostics."""
from fit import *
def align():
    R=attitude(gyro,cal['cam_time_offset_ns']*1e-9)
    vis=np.load(HERE/'visual.npz',allow_pickle=False)
    l,r=read(0)
    o=track(l,r,read(len(R)-1)[0],R[0].T@R[-1])
    end,rotation,n,e,_=visual(o,R[0].T@R[-1])
    assert n>=60 and e<3
    target=R[0]@end
    r_target=R[0]@rotation
    yaw=Rot.from_matrix(r_target@R[-1].T).as_rotvec()[2]
    phase=(ft-ft[0])/(ft[-1]-ft[0])
    R=Rot.from_rotvec(phase[:,None]*[0,0,yaw]).as_matrix()@R
    raw=np.einsum('ijk,ik->ij',R[:-1],vis['ts'])
    p=np.vstack((np.zeros(3),np.cumsum(raw,axis=0)))
    end_error=p[-1]-target
    p=p-phase[:,None]*end_error
    print('start/end support',n,'in',len(o),'yaw correction deg',np.degrees(yaw),'translation correction m',-end_error,'target',target)
    print('sampled path',p[::100])
    return R,p,vis
def save(R,p,vis):
    np.savez(HERE/'motion.npz',R=R,p=p,ts_sec=ft-ft[0],frame_index=np.arange(len(ft))*3,
             pair_inliers=vis['n'],pair_median_angular_resid_mrad=vis['err']*4,
             pair_rotation_only_resid_mrad=vis['init']*4,pair_translation_cam_m=vis['ts'])
    np.save(HERE/'rotation.npy',R)
    m=np.load(HERE/'motion.npz',allow_pickle=False)
    assert m['R'].shape==(1503,3,3) and m['p'].shape==(1503,3)
    assert np.isfinite(m['p']).all() and np.isfinite(m['R']).all() and np.allclose(np.linalg.det(m['R']),1)
    print('path length m',norm(np.diff(m['p'],axis=0)).sum())
if __name__=='__main__': save(*align())
