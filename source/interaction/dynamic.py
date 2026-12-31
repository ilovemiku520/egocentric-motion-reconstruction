"""Continuous gravity stress test. The free stick is initialized exactly once per trial.

test(o,h,friction=.8) returns arrays on a 1 ms time grid.
The object targets after t=0 are held back until the replay has finished.
"""
import os,sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import gravity as g
mj=g.mj
HEAVY=1.
def model(length,radius,friction):
    xml=f"""<mujoco>
    <option timestep="{g.DT}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"
            solver="Newton" iterations="64" tolerance="1e-10" impratio="5"/>
    <default><geom type="capsule" margin="0" gap="0" condim="4"
           friction="{friction} {.002*friction} 0" solref=".006 1"
           solimp=".85 .95 .001 .5 2"/></default><worldbody>"""
    # Only these six driven bodies have gravity compensation, never the shaft.
    for l,r in zip(g.LENGTHS[:2].flat,g.RADII[:2].flat):
        xml+=f'<body gravcomp="1"><freejoint/><geom size="{r} {l/2}" mass="{HEAVY}" contype="1" conaffinity="2"/></body>'
    xml+=f'<body><freejoint/><geom size="{radius} {length/2}" mass="{g.MASS}" contype="2" conaffinity="1"/></body></worldbody></mujoco>'
    m=mj.MjModel.from_xml_string(xml)
    assert (m.nq,m.nv,m.nmocap,m.neq,m.nu)==(49,42,0,0,0)
    assert m.body_gravcomp[-1]==0 and np.all(m.geom_margin==0) and np.all(m.geom_gap==0)
    assert np.allclose(m.geom_size[:6,:2],np.column_stack((g.RADII[:2].ravel(),g.LENGTHS[:2].ravel()/2)))
    return m

def _transport(axis):
    # A line segment does not determine twist. Propagate only the shortest
    # rotation carrying the old axis to the next one, avoiding frame flips.
    count,n=axis.shape[:2]
    qs=np.empty((count,n,4))
    qs[0]=g._quat(axis[0])
    r=Rotation.from_quat(qs[0][:,[1,2,3,0]])
    for j in range(1,count):
        a,b=axis[j-1],axis[j]
        cr=np.cross(a,b)
        norm=np.linalg.norm(cr,axis=1)
        angle=np.arctan2(norm,(a*b).sum(1))
        if np.any((norm<1e-10)&(angle>3.)):raise ValueError('Antiparallel segment poses, unobservable axis')
        r=Rotation.from_rotvec(g._unit(cr)*angle[:,None])*r
        qs[j]=r.as_quat()[:,[3,0,1,2]]
        assert np.allclose(r.as_matrix()[:,:,2],b,atol=1e-7)
    return qs

def _prescribed(m,h,knots,origin):
    p=h[:,1:9].reshape(-1,2,4,3)
    vec=np.diff(p,axis=2).reshape(len(p),6,3)
    xyz=(.5*(p[:,:,1:]+p[:,:,:3])).reshape(len(p),6,3)-origin
    # Only finger pose/velocity trajectories are used. Slot 7 in this
    # scratch buffer is a fixed identity pose required by the MuJoCo API.
    keys=np.zeros((len(h),49));keys[:,-4]=1.
    keys[:,:42]=np.concatenate((xyz,_transport(g._unit(vec))),axis=2).reshape(len(h),42)
    velocities=np.empty((len(knots)-1,42),float)
    for j in range(len(velocities)):
        mj.mj_differentiatePos(m,velocities[j],knots[j+1]-knots[j],keys[j],keys[j+1])
        q=keys[j].copy()
        mj.mj_integratePos(m,q,velocities[j],knots[j+1]-knots[j])
        assert np.max(np.abs(q[:42]-keys[j+1,:42]))<1e-7
    assert np.all(velocities[:,36:]==0)
    return keys,velocities

def _forces(m,d):
    loads=np.zeros(6);normal=np.zeros((2,3));force=np.zeros((2,3));position=np.zeros((2,3))
    wrench=np.empty(6)
    for j in range(d.ncon):
        c=d.contact[j]
        if c.efc_address<0 or c.dist>0:continue
        if c.geom1==6:idx,sign=int(c.geom2),-1.
        elif c.geom2==6:idx,sign=int(c.geom1),1.
        else:continue
        mj.mj_contactForce(m,d,j,wrench)
        if wrench[0]<=0:continue
        loads[idx]+=wrench[0]
        if idx not in (2,5):continue
        digit=idx//3
        axes=c.frame.reshape(3,3)
        normal[digit]+=sign*wrench[0]*axes[0]
        force[digit]+=sign*(wrench[:3]@axes)
        position[digit]+=wrench[0]*c.pos
    active=loads[[2,5]]>g.POSITIVE
    normal[~active]=np.nan;position[~active]=np.nan
    if active.any():position[active]/=loads[[2,5]][active,None]
    return loads,g._unit(normal),force,position

def _pair_axis(x,ix,f):
    return (1-f[:,None])*x[ix]+f[:,None]*x[ix+1]

def test(o,h,friction=.8):
    """Independently replay a single continuous right-hand clip at 1 kHz.
    o must contain a,b and radius, plus optional original contiguous
    30 Hz integer frames. Input object dimensions must remain fixed.
    """
    a=np.asarray(o['a'],float);b=np.asarray(o['b'],float);h=np.asarray(h,float)
    n=len(a)
    r=np.broadcast_to(np.asarray(o['radius'],float),(n,))
    frames=np.asarray(o.get('frames',np.arange(n)))
    length=np.linalg.norm(b-a,axis=1)
    if a.shape!=(n,3) or b.shape!=a.shape or h.shape!=(n,21,3) or n<2:
        raise ValueError('Expected a,b (n,3), h (n,21,3), at least two frames.')
    if not np.all(np.diff(frames)==1) or not np.isfinite(h[:,1:9]).all():
        raise ValueError('Continuous replay requires contiguous, valid thumb and index poses.')
    if not (np.all(np.isfinite(length)) and np.all(np.isfinite(r)) and
            np.min(length)>0 and np.min(r)>0 and np.ptp(length)<1.e-7 and np.ptp(r)<1.e-7):
        raise ValueError('Expected one rigid nondegenerate shaft.')
    if not np.isfinite(friction) or friction<0:raise ValueError('Invalid friction')
    knots=(frames-frames[0])/30.
    steps=int(np.floor(knots[-1]/g.DT+1e-8))
    times=np.arange(steps+1)*g.DT
    ix=np.clip(np.searchsorted(knots,times,side='right')-1,0,n-2)
    origin=.5*(a[0]+b[0])
    m=model(length[0],r[0],float(friction));d=mj.MjData(m)
    keys,velocities=_prescribed(m,h,knots,origin)
    data={'time_s':times,'source_frame':frames[0]+times*30,
          'finger_velocity':velocities[ix,:36].reshape(len(times),6,6)}
    for name,width in [('position',(2,3)),('normal',(2,3)),('force_world_n',(2,3)),
                       ('normal_loads_n',(6,)),('qpos',(7,)),('qvel',(6,))]:
        data[name]=np.empty((steps+1,*width))
    # Single free shaft initialization. It starts at rest in the first
    # frame. No target or desired velocity is applied after initialization.
    d.qpos[-4:]=g._quat((b[:1]-a[:1]))[0]
    for k,t in enumerate(times):
        j=ix[k]
        finger=keys[j].copy()
        mj.mj_integratePos(m,finger,velocities[j],t-knots[j])
        d.qpos[:42]=finger[:42]
        d.qvel[:36]=velocities[j,:36]
        data['qpos'][k]=d.qpos[42:]
        data['qvel'][k]=d.qvel[36:]
        if k<steps:
            mj.mj_step(m,d)
        else:
            mj.mj_forward(m,d)
        # mj_step with Euler leaves force diagnostics in the pre-step state.
        loads,normal,force,position=_forces(m,d)
        data['normal_loads_n'][k]=loads
        data['normal'][k]=normal
        data['force_world_n'][k]=force
        data['position'][k]=position+origin
    if abs(d.time-times[-1])>1e-8 or not np.isfinite(data['qpos']).all() or np.any(d.warning.number):
        raise FloatingPointError('Integration warning or unexpected state reset')
    # Comparison targets enter only after all dynamics have finished.
    data['qpos'][:,:3]+=origin
    center=data['qpos'][:,:3]
    axis=Rotation.from_quat(data['qpos'][:,[4,5,6,3]]).as_matrix()[:,:,2]
    alpha=(times-knots[ix])/(knots[ix+1]-knots[ix])
    target_c=_pair_axis(.5*(a+b),ix,alpha)
    target_axis=g._unit(_pair_axis(b-a,ix,alpha))
    data['a']=center-axis*length[0]/2;data['b']=center+axis*length[0]/2
    data['target_a']=target_c-target_axis*length[0]/2
    data['target_b']=target_c+target_axis*length[0]/2
    data['center_error_mm']=np.linalg.norm(center-target_c,axis=1)*1.e3
    data['endpoint_error_mm']=np.maximum(np.linalg.norm(data['a']-data['target_a'],axis=1),
                                           np.linalg.norm(data['b']-data['target_b'],axis=1))*1.e3
    data['angle_error_deg']=np.rad2deg(np.arccos(np.clip(np.sum(axis*target_axis,axis=1),-1,1)))
    data['drop_mm']=(origin[2]-center[:,2])*1000.
    data['force_n']=data['normal_loads_n'][:,[2,5]]
    data['pair']=(data['force_n']>g.POSITIVE).all(1)
    data['opposition']=-np.sum(data['normal'][:,0]*data['normal'][:,1],axis=1)
    data['opposed']=data['pair']&(data['opposition']>=.5)
    return data

