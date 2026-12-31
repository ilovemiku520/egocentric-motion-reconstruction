"""Local DINOv2-S/14 inference. Reads only hash-pinned safetensors weights via an existing library."""
import os,hashlib,sys,json,time,math
from pathlib import Path
os.environ['OMP_NUM_THREADS']='3'
from safetensors.torch import load_file
import torch,torch.nn.functional as F
import numpy as np,cv2 as cv
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
cv.setNumThreads(1)
here=Path(__file__).resolve().parent
model=Path(os.environ['BODY_WEIGHTS'])/'model.safetensors'
assert hashlib.sha256(model.read_bytes()).hexdigest()=='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
with model.open('rb') as f:
    prefix=int.from_bytes(f.read(8),'little')
    assert prefix<131072
    h=json.loads(f.read(prefix));h.pop('__metadata__')
    assert len(h)==223
    pos=0
    for name,v in sorted(h.items(),key=lambda t:t[1]['data_offsets'][0]):
        assert v['dtype']=='F32' and v['data_offsets']==[pos,pos+4*math.prod(v['shape'])]
        pos=v['data_offsets'][1]
    assert pos+8+prefix==model.stat().st_size
W=load_file(str(model),device='cpu')
assert all(torch.isfinite(x).all().item() for x in W.values())
def params(k):return W[k+'.weight'],W[k+'.bias']
def norm(t,k):return F.layer_norm(t,(384,),*params(k),eps=1e-6)
def fc(t,k):return F.linear(t,*params(k))
for i in range(12):
    root='encoder.layer.%d.attention.attention.'%i
    for s in ('.weight','.bias'):
        W[root+'qkv'+s]=torch.cat([W[root+l+s] for l in ('query','key','value')])
@torch.inference_mode()
def extract(images):
    x=(torch.from_numpy(images).permute(0,3,1,2).float()/255.-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    x=F.conv2d(x,*params('embeddings.patch_embeddings.projection'),stride=14)
    N,C,H,D=x.shape
    ps=W['embeddings.position_embeddings']
    pe=F.interpolate(ps[:,1:].transpose(1,2).reshape(1,384,37,37),size=(H,D),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
    x=torch.cat([(W['embeddings.cls_token']+ps[:,:1]).expand(N,-1,-1),x.flatten(2).transpose(1,2)+pe],1)
    for i in range(12):
        k='encoder.layer.%d.'%i
        q,k1,v=fc(norm(x,k+'norm1'),k+'attention.attention.qkv').reshape(N,-1,3,6,64).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k1,v).transpose(1,2).reshape(N,-1,384)
        x=x+fc(z,k+'attention.output.dense')*W[k+'layer_scale1.lambda1']
        x=x+fc(F.gelu(fc(norm(x,k+'norm2'),k+'mlp.fc1')),k+'mlp.fc2')*W[k+'layer_scale2.lambda1']
    return F.normalize(norm(x,'layernorm'),dim=-1).numpy()
def solve(patches):
    indices=np.arange(1503) if patches else np.r_[np.arange(0,1503,5),1502]
    dest=here/('patches.npy' if patches else 'places.npz')
    if patches:out=np.lib.format.open_memmap(dest,mode='w+',dtype='float16',shape=(len(indices),12,20,384))
    else:out=[]
    start=time.time()
    for j in range(0,len(indices),5):
        imgs=[]
        for i in indices[j:j+5]:
            left=cv.imread(str(here.parent/'frames'/('%04d.jpg'%i)))[:,768:]
            crop=left[192:480,144:624] if patches else left[:392,69:699]
            imgs.append(cv.resize(crop,(280,168) if patches else (252,154),interpolation=cv.INTER_AREA)[:,:,::-1])
        x=extract(np.stack(imgs))
        assert np.isfinite(x).all()
        if patches:out[j:j+len(x)]=x[:,1:].reshape(-1,12,20,384)
        else:out.append(x[:,0].copy())
        if j%100==0:print('patch' if patches else 'place',j,round(time.time()-start,2),flush=True)
    if patches:out.flush()
    else:
        feat=np.concatenate(out)
        assert np.isfinite(feat).all() and np.allclose(np.linalg.norm(feat,axis=1),1,atol=1e-5)
        np.savez(dest,indices=indices,feat=feat)
    print(dest.name,'complete',time.time()-start,flush=True)
if __name__=='__main__':
    if '--patches-only' not in sys.argv:solve(False)
    if '--places-only' not in sys.argv:solve(True)
