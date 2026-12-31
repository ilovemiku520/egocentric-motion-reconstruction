"""Local frozen AvatarPoser inference. No model code downloads or pickle deserialization.
See ../licenses/AvatarPoser-MIT.txt and https://github.com/eth-siplab/AvatarPoser."""
from pathlib import Path
import os,zipfile,pickletools,hashlib,json,time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import torch
from torch import nn
torch.set_num_threads(2)
P=Path(__file__).resolve().parent
HASH='02f8888e807579771a7e9959160d1461b62b7112a1e99557aae76bedc46f9e76'
URL='https://github.com/eth-siplab/AvatarPoser/releases'
def weights(net):
    f=Path(os.environ['BODY_WEIGHTS'])/'avatarposer.pth'
    if f.stat().st_size!=16515227 or hashlib.sha256(f.read_bytes()).hexdigest()!=HASH:
        raise ValueError('Unreviewed file')
    with zipfile.ZipFile(f) as z:
        assert set(z.namelist())=={'archive/data.pkl','archive/version'}|{f'archive/data/{i}' for i in range(46)}
        assert len(z.namelist())==48 and all(i.compress_type==0 and i.file_size<4*1024**2 for i in z.infolist())
        assert z.testzip() is None and z.read('archive/version')==b'3\n'
        ops=list(pickletools.genops(z.read('archive/data.pkl')))
        globs={a for o,a,i in ops if o.name=='GLOBAL'}
        assert globs=={'torch FloatStorage','collections OrderedDict','torch._utils _rebuild_tensor_v2'}
        names=[a for o,a,i in ops if o.name=='BINUNICODE']
        names.remove('storage')
        params=[(names[i-1],v) for i,v in enumerate(names) if v.isnumeric()]
        assert [s for s,n in params]==list(net.state_dict()) and len(params)==46
        raw={}
        for i,(k,n) in enumerate(params):
            assert str(i)==n
            a=np.frombuffer(z.read(f'archive/data/{i}'),dtype='<f4').reshape(net.state_dict()[k].shape)
            assert np.isfinite(a).all()
            raw[k]=torch.from_numpy(a.copy())
        net.load_state_dict(raw,strict=True)
    (P/'weight-check.json').write_text(json.dumps(dict(url=URL,local_sha256=HASH,publisher_digest=None,
        method='Static format check and raw FP32 buffers. No pickle loading.',globals_seen=sorted(globs),
        shapes={k:list(v.shape) for k,v in raw.items()}),indent=2))
class TrackingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_embedding=nn.Linear(54,256)
        self.transformer_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(256,8,batch_first=True),3,enable_nested_tensor=False)
        def out(n):return nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,n))
        self.stabilizer=out(6)
        self.joint_rotation_decoder=out(126)
    def forward(self,x):
        r=self.transformer_encoder(self.linear_embedding(x))[:,-1]
        return torch.cat((self.stabilizer(r),self.joint_rotation_decoder(r)),1).reshape(-1,22,6)
def unit(a):
    return a/np.maximum(1e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def basis(x,z):
    x=unit(x); y=unit(np.cross(z,x))
    return np.stack([x,y,np.cross(x,y)],-1)
def rot6(a):
    return a[...,:2].swapaxes(-1,-2).reshape(len(a),-1)
def interp(a):
    return PchipInterpolator(np.arange(len(a))*6,a,axis=0)(np.arange((len(a)-1)*6+1))
def observations(v):
    j=interp(v['J'][:,[4,5,7,8,9,11,12,13]])
    right=interp(v['R'][:,:,0])
    head=basis(-right,j[:,1]-j[:,0])
    wrists=[]
    for k,side in [(2,1),(5,-1)]:
        x=unit(.6*unit(j[:,k+1]-j[:,k])+.4*unit(j[:,k+2]-j[:,k+1]))*side
        # Parallel transport around the forearm axis to avoid discontinuous flips.
        z0=head[0,:,2]
        axes=[]
        for xt,h in zip(x,head):
            f=h[:,2]
            candidate=f-xt*np.dot(xt,f)
            z0=z0-xt*np.dot(xt,z0)
            z0=unit(z0+.075*candidate)
            axes.append(z0)
        wrists.append(basis(x,np.array(axes)))
    return j[:,[0,3,6]],np.stack([head,*wrists],1)
def windows(pos,rot):
    dr=rot[np.maximum(0,np.arange(len(rot))-1)].swapaxes(-1,-2)@rot
    dp=np.diff(pos,axis=0,prepend=pos[:1])
    a=np.column_stack([rot6(rot),rot6(dr),pos.reshape(len(pos),9),dp.reshape(len(dp),9)])
    x=a[np.maximum(0,np.arange(0,len(pos),6)[:,None]+np.arange(-39,1))].copy()
    # Training is in a room-scale coordinate system. Recenter XY once per window.
    for k in [36,39,42]:
        x[:,:,k:k+2]-=pos[::6,None,0,:2]
    return torch.tensor(x,dtype=torch.float32)
def orthogonal(r):
    x=unit(r[...,:3]); z=unit(np.cross(x,r[...,3:]))
    return np.stack((x,np.cross(z,x),z),axis=-1)
def retarget(r):
    hip=r[:,0:1]@r[:,1:3]
    knee=hip@r[:,4:6]
    ankle=knee@r[:,7:9]
    return np.stack([-hip[:,:,:,1],-knee[:,:,:,1],ankle[:,:,:,2]],axis=2)
@torch.inference_mode()
def main():
    start=time.time(); net=TrackingNet().eval(); weights(net)
    v=np.load(P/'temporal.npz'); pos,rot=observations(v)
    outs=[]; joints=[]
    for angle in [0,180,90,270]:
        T=Rotation.from_euler('z',angle,degrees=True).as_matrix()
        x=windows(pos@T.T,T@rot)
        out=torch.cat([net(b) for b in x.split(48)]).numpy()
        r=orthogonal(out)
        r[:,0]=T.T@r[:,0]
        dirs=retarget(r)
        outs.append(out);joints.append(dirs)
        flex=np.degrees(np.arccos(np.clip((dirs[:,:,0]*dirs[:,:,1]).sum(-1),-1,1)))
        print(angle,'pelvis up',np.percentile(r[:,0,2,1],[5,50,95]),'knee bend',np.percentile(flex,[5,50,95]),'sec',round(time.time()-start,2),flush=True)

    np.savez_compressed(P/'motion-prior.npz',output6=np.array(outs),directions=np.array(joints),
         rotation_ensemble_degrees=[0,180,90,270],pos=pos[::6],rot=rot[::6])
if __name__=='__main__':main()
