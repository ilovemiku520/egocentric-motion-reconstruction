"""Independent frozen-pose gravity probes using the MuJoCo numerical core.

test(o,h,friction=.8,steps=150,only_pair=False) -> dict of ordinary NumPy arrays.
Each pose is reset at rest with all finger joints fixed, no shaft anchor or support.
See dynamic.py for the complementary continuous gravity test.
"""
from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.spatial.transform import Rotation
from functools import lru_cache
BASE=Path(__file__).resolve().parent
import mujoco as mj

with np.load(BASE/'lengths.npz',allow_pickle=False) as data:
    LENGTHS=data['lengths_mm'].copy()*.001
RADII=np.array([10.6,8.9,9.2,8.6,7.4])[:,None]*np.array([1.,.88,.79])*.001
DT=.001
MASS=.005
POSITIVE=1.e-6
def _unit(v):
    return v/np.maximum(1.e-14,np.linalg.norm(v,axis=-1,keepdims=True))

def _quat(direction):
    z=_unit(direction)
    seed=np.eye(3)[np.argmin(abs(z),axis=-1)]
    y=_unit(np.cross(z,seed))
    rot=np.stack([np.cross(y,z),y,z],axis=-1)
    return Rotation.from_matrix(rot).as_quat()[:,[3,0,1,2]]

@lru_cache(maxsize=12)
def _model(length,radius,friction,only_pair):
    # Soft, nonadhesive contacts. The same properties apply to both surfaces.
    xml=f"""<mujoco>
    <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"
            solver="Newton" iterations="64" tolerance="1e-10" impratio="5"/>
    <default><geom type="capsule" margin="0" gap="0" condim="4"
           friction="{friction} {.002*friction} 0" solref=".006 1"
           solimp=".85 .95 .001 .5 2"/></default><worldbody>"""
    for j,(l,r) in enumerate(zip(LENGTHS.flat,RADII.flat)):
        mask='0 0' if only_pair and j>=6 else '1 2'
        ct,ca=mask.split()
        xml+=f'<body mocap="true"><geom size="{r} {l/2}" contype="{ct}" conaffinity="{ca}"/></body>'
    xml+=f'<body><freejoint/><geom size="{radius} {length/2}" mass="{MASS}" contype="2" conaffinity="1"/></body></worldbody></mujoco>'
    m=mj.MjModel.from_xml_string(xml)
    assert m.ngeom==16 and m.nv==6 and m.nmocap==15 and m.neq==0
    assert np.all(m.geom_margin==0) and np.all(m.geom_gap==0)
    assert np.allclose(m.geom_size[:15,:2],np.column_stack((RADII.ravel(),LENGTHS.ravel()/2)))
    return m

def _state(m,d):
    # Weighted centroid and resultant compression direction across all
    # contact points on each pad. MuJoCo directs positive force geom1 -> geom2.
    f=np.zeros(2);pos=np.zeros((2,3));normal=np.zeros((2,3));forces=np.zeros((2,3))
    all_force=np.zeros(3);loads=np.zeros(15)
    wrench=np.empty(6)
    for j in range(d.ncon):
        c=d.contact[j]
        if c.efc_address<0 or c.dist>0.:continue
        g1,g2=int(c.geom1),int(c.geom2)
        if g2==15:geom,sign=g1,1.
        elif g1==15:geom,sign=g2,-1.
        else:continue
        mj.mj_contactForce(m,d,j,wrench)
        if wrench[0]<=0.:continue
        basis=c.frame.reshape(3,3)
        force=sign*(wrench[:3]@basis)
        all_force+=force
        loads[geom]+=wrench[0]
        if geom!=2 and geom!=5:continue
        k=0 if geom==2 else 1
        f[k]+=wrench[0];pos[k]+=wrench[0]*c.pos
        normal[k]+=sign*wrench[0]*basis[0];forces[k]+=force
    if f[0]>POSITIVE and f[1]>POSITIVE:
        opposition=-float(normal[0]@normal[1])/max(1e-18,np.linalg.norm(normal[0])*np.linalg.norm(normal[1]))
        opposition=np.clip(opposition,-1.,1.)
    else:opposition=np.nan
    return f,pos,normal,forces,opposition,loads,all_force

def _axis(q):
    w,x,y,z=q
    return np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])

def test(o,h,friction=.8,steps=150,only_pair=False):
    """N independent frozen right hands. Missing trials have valid=False and NaN metrics.
    Pair arrays index thumb then index. Positions/velocities are SI except explicit
    _mm and _deg suffixes. The time axis includes both the initial and final instants.
    """
    if int(steps)!=steps or steps<0 or not np.isfinite(friction) or friction<0:
        raise ValueError('Use nonnegative integer steps and nonnegative finite friction')
    steps=int(steps)
    h=np.asarray(h,float)
    a=np.asarray(o['a'],float);b=np.asarray(o['b'],float);n=len(a)
    r=np.broadcast_to(np.asarray(o['radius'],float),(n,))
    if a.shape!=(n,3) or b.shape!=a.shape or h.shape!=(n,21,3):
        raise ValueError('Expected a,b (n,3), radius (n,), h (n,21,3)')
    L=np.linalg.norm(b-a,axis=1);origin=.5*(a+b);dir0=_unit(b-a)
    p=h[:,1:].reshape(n,5,4,3)
    vec=np.diff(p,axis=2).reshape(n,15,3)
    centers=.5*(p[:,:,1:]+p[:,:,:3]).reshape(n,15,3)
    required=slice(0,6 if only_pair else 15)
    valid=np.isfinite(vec[:,required]).all((1,2))&(np.linalg.norm(vec[:,required],axis=-1)>1e-9).all(1)
    valid&=np.isfinite(origin).all(1)&np.isfinite(L)&np.isfinite(r)&(L>0)&(r>0)
    def empty(*shape):return np.full((n,)+shape,np.nan)
    out={'valid':valid,'time_s':np.arange(steps+1)*DT,
         'compression_n':empty(steps+1,2),'opposition':empty(steps+1),
         'contact_slip_mm':empty(2),'loaded_ms':empty(2),
         'center_delta_m':empty(steps+1,3),'axis':empty(steps+1,3),
         'final_a':empty(3),'final_b':empty(3),'final_qpos':empty(7),'final_qvel':empty(6)}
    for pre in ('initial_','final_'):
        for key,shape in [('position',(2,3)),('normals',(2,3)),('force_world_n',(2,3)),
                          ('all_normal_n',(5,3)),('all_force_world_n',(3,))]:
            out[pre+key]=empty(*shape)
    for i in np.flatnonzero(valid):
        model=_model(round(float(L[i]),12),round(float(r[i]),12),float(friction),bool(only_pair))
        d=mj.MjData(model)
        d.mocap_pos[required]=centers[i,required]-origin[i]
        d.mocap_quat[required]=_quat(vec[i,required])
        d.qpos[3:]=_quat(dir0[i:i+1])[0]
        # Integrate local tangential speed at the force-weighted centre of
        # each loaded pad. A free joint's angular velocity is in body coordinates.
        slip=np.zeros(2);duration=np.zeros(2)
        spin=np.zeros(3);quat=np.zeros(4);twist=np.zeros(6)
        for k in range(steps+1):
            # Record the pose *before* stepping. With Euler integration mj_step
            # leaves d.contact and efc_force at that same pre-integration state.
            out['center_delta_m'][i,k]=d.qpos[:3]
            out['axis'][i,k]=_axis(d.qpos[3:])
            if k<steps:
                quat[:]=d.qpos[3:]
                twist[:]=d.qvel
                mj.mj_step(model,d)
            else:mj.mj_forward(model,d)
            f,pos,normals,forces,opp,loads,total=_state(model,d)
            out['compression_n'][i,k]=f
            out['opposition'][i,k]=opp
            if k<steps and (f[0]>POSITIVE or f[1]>POSITIVE):
                mj.mju_rotVecQuat(spin,twist[3:],quat)
                for digit in range(2):
                    if f[digit]<=POSITIVE:continue
                    lever=pos[digit]/f[digit]-out['center_delta_m'][i,k]
                    velocity=twist[:3]+np.cross(spin,lever)
                    direction=_unit(normals[digit])
                    tangent=velocity-direction*(velocity@direction)
                    slip[digit]+=np.linalg.norm(tangent)*DT*1000
                    duration[digit]+=DT*1000
            if k==0 or k==steps:
                for pre in (('initial_',) if k==0 else ())+(('final_',) if k==steps else ()):
                    present=f>POSITIVE
                    out[pre+'position'][i,present]=origin[i]+pos[present]/f[present,None]
                    out[pre+'normals'][i,present]=_unit(normals[present])
                    out[pre+'force_world_n'][i]=forces
                    out[pre+'all_normal_n'][i]=loads.reshape(5,3)
                    out[pre+'all_force_world_n'][i]=total
        if abs(d.time-DT*steps)>1e-8 or not np.isfinite(d.qpos).all():
            raise FloatingPointError(f'Unexpected integration state at row {i}')
        out['contact_slip_mm'][i]=slip
        out['loaded_ms'][i]=duration
        out['final_qpos'][i]=d.qpos
        out['final_qpos'][i,:3]+=origin[i]
        out['final_qvel'][i]=d.qvel
    both=(out['compression_n']>POSITIVE).all(2)
    opposed=both&(out['opposition']>=.5)
    for pre,k in [('initial_',0),('final_',-1)]:
        out[pre+'force_n']=out['compression_n'][:,k].copy()
        out[pre+'opposition']=out['opposition'][:,k].copy()
        out[pre+'pair']=both[:,k]
        out[pre+'opposed']=opposed[:,k]
    out['pair_fraction']=np.where(valid,both.mean(1),np.nan)
    out['opposed_fraction']=np.where(valid,opposed.mean(1),np.nan)
    delta=out['center_delta_m'];rotated=(out['axis']-dir0[:,None])*(L[:,None,None]/2)
    dist=np.linalg.norm(delta,axis=-1)*1000
    out['displacement_mm']=dist[:,-1]
    out['max_mm']=dist.max(1)
    out['drop_mm']=-1000*delta[:,-1,2]
    out['axial_slip_mm']=1000*np.abs(np.sum(delta[:,-1]*dir0,axis=1))
    out['peak_endpoint_mm']=1000*np.maximum(np.linalg.norm(delta+rotated,axis=-1),np.linalg.norm(delta-rotated,axis=-1)).max(1)
    out['angle_deg']=np.degrees(np.arccos(np.clip(np.sum(out['axis'][:,-1]*dir0,axis=1),-1,1)))
    out['final_a']=out['final_qpos'][:,:3]-.5*L[:,None]*out['axis'][:,-1]
    out['final_b']=out['final_qpos'][:,:3]+.5*L[:,None]*out['axis'][:,-1]
    out['retained']=valid&opposed[:,0]&opposed[:,-1]&(out['opposed_fraction']>=.90)&(out['peak_endpoint_mm']<=10.)
    return out
