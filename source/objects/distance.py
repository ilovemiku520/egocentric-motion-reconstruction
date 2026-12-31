"""Capsule and box probes without any recording or pose dependencies."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
def mag(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(mag(x)[...,None],1e-9)
rad=np.array([10.6,8.9,9.2,8.6,7.4])[:,None]*np.array([1.,.88,.79])
def quat(Q):return Rot.from_matrix(Q).as_quat()[:,[3,0,1,2]]
def along(d):
    z=unit(d)
    b=np.eye(3)[np.argmin(np.abs(z),axis=1)]
    y=unit(np.cross(z,b))
    return np.stack([np.cross(y,z),y,z],axis=-1)
def model(o,lengths_mm):
    box='center' in o
    def xyz(x):return ' '.join(str(float(j)) for j in x)
    if box:
        size=o['halfsize'][0];assert np.allclose(size,o['halfsize'])
    else:
        size=[o['radius'][0],mag(o['b'][0]-o['a'][0])/2]
        assert np.allclose(size[1],mag(o['b']-o['a'])/2,atol=.0001)
    typ='box' if box else 'capsule'
    xml='<mujoco><option timestep="0.001" gravity="0 0 0" /><worldbody>'
    for l,r in zip(lengths_mm.flatten(),rad.flatten()):
        xml+=f'<body mocap="true"><geom type="capsule" size="{r/1000} {l/2000}" contype="1" conaffinity="2"/></body>'
    xml+=f'<body><freejoint/><geom type="{typ}" size="{xyz(size)}" mass="0.1" contype="2" conaffinity="1"/></body></worldbody></mujoco>'
    m=mj.MjModel.from_xml_string(xml)
    assert m.ngeom==16 and m.geom_bodyid[15]==16
    return m
def probe(o,hand,lengths_mm,C,shift=0.,steps=12):
    m=model(o,lengths_mm);d=mj.MjData(m)
    points=hand[:,1:].reshape(-1,5,4,3);first=points[:,:,:3].reshape(-1,15,3);last=points[:,:,1:].reshape(-1,15,3)
    centers=(first+last)/2
    q=quat(along((last-first).reshape(-1,3))).reshape(-1,15,4)
    obj=o.get('center',(o['a']+o['b'])/2)
    rot=quat(o['axes'] if 'axes' in o else along(o['b']-o['a']))
    centers-=obj[:,None]+shift*.001*unit(obj-C[o['frames']])[:,None]
    gap=[];kick=[];counts=[];pair=np.empty(6)
    for i in range(len(hand)):
        mj.mj_resetData(m,d)
        d.mocap_pos[:]=centers[i];d.mocap_quat[:]=q[i];d.qpos[3:]=rot[i]
        mj.mj_forward(m,d)
        gap.append([mj.mj_geomDistance(m,d,j,15,1.0,pair)*1000 for j in range(15)])
        counts.append(d.ncon)
        if steps:mj.mj_step(m,d,nstep=steps)
        kick.append(mag(d.qpos[:3])*1000)
    return np.array(gap).reshape(-1,5,3),np.array(kick),np.array(counts)
