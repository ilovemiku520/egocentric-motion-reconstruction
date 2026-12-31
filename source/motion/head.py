"""Head motion estimates from local stereo frames and IMU sidecars."""
from pathlib import Path
import sys,json,os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot,Slerp
from scipy.ndimage import gaussian_filter1d
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
src=Path(sys.argv[1])
frames=HERE.parent/'frames'
cal=json.loads(next(src.glob('*-calibration.json')).read_text(encoding='utf-8'))
assert cal['eye_order']['layout']=='right-left' and cal['eye_order']['cam0_eye']=='left'
cal=cal['value0']
imu=np.loadtxt(next(src.glob('*.imu.csv')),delimiter=',',skiprows=1)
t=imu[:,0]/1e6
ft=np.loadtxt(next(src.glob('*.cam_index.txt')))[::3]/1e6
assert len(ft)==1503 and np.all(np.diff(t)>0) and np.all(np.diff(ft)>0)
cams=cal['T_imu_cam']
Q=Rot.from_quat([[e['q'+a] for a in 'xyzw'] for e in cams]).as_matrix()
T=np.array([[e['p'+a] for a in 'xyz'] for e in cams])
B=Q[0].T@(T[1]-T[0])
K=[e['intrinsics'] for e in cal['intrinsics']]
g=np.array(cal['calib_gyro_bias'])
a=np.array(cal['calib_accel_bias'])
acc=imu[:,1:4]@(np.eye(3)+np.array([[a[3],a[4],a[5]],[0,a[6],a[7]],[0,0,a[8]]]))-a[:3]
gyro=imu[:,4:]@(np.eye(3)+g[3:].reshape(3,3))-g[:3]
def norm(x):
    return np.linalg.norm(x,axis=-1)
def unit(x):
    return x/norm(x)[...,None]
def integrate(w):
    increments=Rot.from_rotvec((w[1:]+w[:-1])*.5*np.diff(t)[:,None]).as_matrix()
    rs=np.empty((len(t),3,3))
    rs[0]=np.eye(3)
    for i,r in enumerate(increments):
        rs[i+1]=rs[i]@r
    return rs
def attitude(w,offset):
    rs=integrate(w)
    ac=np.einsum('ijk,ik->ij',rs,acc)
    # Filter gravity after compensating rotation, in the provisional fixed frame
    smooth=gaussian_filter1d(ac[::10], 1.25/np.median(np.diff(t[::10])),axis=0,mode='reflect')
    up=unit(np.array([np.interp(ft+offset,t[::10],v) for v in smooth.T]).T)
    ref=up[0]
    rots=Slerp(t,Rot.from_matrix(rs))(np.clip(ft+offset,t.min(),t.max())).as_matrix()@Q[0]
    corr=np.cross(up,ref)
    corr=Rot.from_rotvec(corr*np.arccos((up@ref).clip(-1,1))[:,None]/np.maximum(norm(corr)[:,None],1e-12)).as_matrix()
    y=unit(np.cross(ref,rots[0,:,0]))
    x=np.cross(y,ref)
    return np.stack((x,y,ref))@corr@rots
def init():
    Rs=attitude(gyro,cal['cam_time_offset_ns']*1e-9)
    np.save(HERE/'rotation.npy',Rs)
if __name__=='__main__': init()
