"""Joint-driven WebXR skin. World space in metres. Model is MIT, see assets/LICENSE.md."""
import numpy as np,hashlib,struct,json
from pathlib import Path
from scipy import sparse
D=Path(__file__).resolve().parent
P=dict(np.load(D.parent/'results/pose.npz',allow_pickle=False))
Q=dict(np.load(D.parent/'results/shaft.npz',allow_pickle=False))
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def norm(v):return np.linalg.norm(v,axis=-1)
def dot(a,b):return (a*b).sum(-1)
def frame(y,z):
    y=unit(y);x=unit(np.cross(y,z))
    return np.stack([x,y,np.cross(x,y)],-1)
def read():
    d=(D/'assets/right.glb').read_bytes()
    assert hashlib.sha256(d).hexdigest()=='291790c14f7f88a7f9bd35330c47392ed8e8d395ae6728f4bb7089f1bc1f2b96'
    assert struct.unpack('<4sIII4s',d[:20])==(b'glTF',2,94004,7772,b'JSON')
    g=json.loads(d[20:7792]);assert g['buffers']==[{'byteLength':86204}] and not set(g)&{'extensions','animations','images','scripts'}
    assert struct.unpack('<I4s',d[7792:7800])==(86204,b'BIN\0')
    s=d[7800:]
    def get(i,dt,cols):
        v=g['bufferViews'][i]
        assert v['buffer']==0 and 'byteStride' not in v
        buf=s[v['byteOffset']:v['byteOffset']+v['byteLength']]
        a=np.frombuffer(buf,dtype=dt).reshape(-1,cols)
        assert len(a)==g['accessors'][i]['count'] and np.isfinite(a).all()
        return a
    V=get(0,'<f4',3).astype(float)
    j=get(3,'u1',4);w=get(4,'<f4',4).astype(float)
    tri=get(5,'<u2',1).reshape(-1,3).astype(int)
    assert (V.shape,j.shape,w.shape,tri.shape)==((1360,3),(1360,4),(1360,4),(2314,3))
    assert j.max()<25 and tri.max()<len(V) and np.allclose(w.sum(1),1) and w.min()>=0
    B=np.linalg.inv(get(6,'<f4',16).reshape(-1,4,4).transpose(0,2,1).astype(float))
    t=B[:,:3,3]
    # Align the rest palm by wrist / knuckles. In our local coordinates +Z is palmar.
    M=frame(t[11]-t[0],np.cross(t[6]-t[21],t[11]-t[0]))
    u=(V-t[0])@M; t=(t-t[:1])@M
    # Weld UV seams before subdivision. Average joint influences at each seam.
    _,iv,back=np.unique(u.round(6),axis=0,return_index=True,return_inverse=True)
    tri=back[tri]
    a=np.zeros((len(iv),25))
    np.add.at(a,(back[:,None],j),w)
    a/=a.sum(1,keepdims=True)
    return u[iv],tri,a,t,-B[:,:3,1]@M

def loop(vn,tri):
    # One Loop refinement step, keeping open wrist edges on their boundary.
    edges=np.vstack([np.roll(tri,-k,axis=1) for k in range(3)])
    unique,back,cnt=np.unique(np.sort(edges[:,:2],axis=1),axis=0,return_inverse=True,return_counts=True)
    assert cnt.max()<=2
    i,j=unique.T
    a=sparse.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),shape=(vn,vn)).tocsr()
    n=np.asarray(a.sum(1)).ravel().astype(float);b=np.where(n==3,3/16,3/(8*n))
    upper=sparse.diags(1-b*n)+sparse.diags(b)@a
    mid=sparse.coo_matrix((np.repeat(np.where(cnt==2,.375,.5),2),(np.repeat(np.arange(len(i)),2),unique.ravel())),shape=(len(i),vn))
    c=cnt[back]==2
    mid+=sparse.coo_matrix((np.full(c.sum(),.125),(back[c],edges[c,2])),shape=mid.shape)
    x,y,z=tri.T;p,q,r=back.reshape(3,-1)+vn
    return sparse.vstack([upper,mid]).tocsr(),np.vstack([np.c_[x,p,r],np.c_[y,q,p],np.c_[z,r,q],np.c_[p,q,r]])
V,T,A,B,Z=read()
S,F=loop(len(V),T)
ids=np.array([[1,2,3],[6,7,8],[11,12,13],[16,17,18],[21,22,23]])
dig=np.array([0]+[1]*4+[2]*5+[3]*5+[4]*5+[5]*5)
parts=(S@A)@np.eye(6)[dig]
labels=parts.argmax(1)
mask=parts[:,1:]
W=np.where(A>1e-6)
finger=np.arange(1,21).reshape(5,4)[:,:3]
base=B.copy()
B0=frame((B[ids+1]-B[ids]),Z[ids])
scales=P['lengths_mm']*.001/norm(B[ids+1]-B[ids])
# Distal points lie near the centre of the contact pad. The mesh extends beyond them.
scales[:,-1]=(.001*P['lengths_mm'][:,-1]+[.005,.005,.005,.005,.004])/[.0247,.0227,.0248,.02355,.021]
L=np.broadcast_to(np.eye(3),(25,3,3)).copy()
L[ids]=B0
K=np.ones((25,3));K[ids,1]=scales
K[ids,0]=[.94,.97,1.];K[ids,2]=[.96,1.,1.02]
K[ids[0],:]*=[.95,1.,.99]
K[ids[4],:]*=[.91,1.,.94]
local=np.einsum('ij,ijk->ik',V[W[0]]-B[W[1]],L[W[1]])*K[W[1]]
influ=A[W][:,None];row,col=W
def pose(localhand,ang):
    h=localhand
    # Analytic tangent frames persist through straight-finger poses.
    s,f,b,d,tw=ang.T
    v=np.stack((np.sin(s),np.cos(s),0*s),-1)
    left=np.stack((-np.cos(s),np.sin(s),0*s),-1)
    flex=(np.cos(f)[:,None]*np.array([0.,0.,1.])-np.sin(f)[:,None]*v)*np.cos(tw)[:,None]+np.sin(tw)[:,None]*left
    dirs=unit(h[finger+1]-h[finger])
    axis=unit(np.cross(dirs[:,0],flex))
    basis=frame(dirs,np.cross(axis[:,None],dirs))
    rots=np.broadcast_to(np.eye(3),(25,3,3)).copy()
    rots[ids]=basis
    pos=base.copy()
    pos[ids]=h[finger]
    # Blend the four movable palm rays without a collapsing wrist.
    for m in [5,10,15,20]:
        pos[m]+=(pos[m+1]-base[m+1])*.45
        rots[m]=frame(pos[m+1]-pos[m],[0.,0.,1.])@frame(base[m+1]-base[m],[0.,0.,1.]).T
    verts=(np.einsum('ijk,ik->ij',rots[col],local)+pos[col])*influ
    out=np.stack([np.bincount(row,weights=u,minlength=len(V)) for u in verts.T],-1)
    return S@out
def mesh(d,k,s,rod=None):
    h=d['hands'][k,s];ax=d['axes'][k,s]
    out=pose((h-h[0])@ax,d['angles'][k,s])@ax.T+h[0]
    if rod is not None:
        from contact import deform
        out=deform(out,h,*rod)
    return out
def rod_at(k):
    j=k-int(Q['frames'][0])
    if j<0 or j>=len(Q['frames']):return None
    return Q['a'][j],Q['b'][j],Q['radius'][j]
def distance(v,a,b,r):
    e=b-a;u=(v-a)@e/(e@e)
    offset=v-(a+u.clip(0,1)[:,None]*e)
    return norm(offset)-r,unit(offset)
edges=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
