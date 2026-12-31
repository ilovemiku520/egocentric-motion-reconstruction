"""Anatomical interpolation between tracking anchors, with the palms bounded joint convention."""
from kinematics import *
def fk(angle,cmc):
    s,f,b,d,t=angle.transpose(2,0,1)
    v=np.stack([np.sin(s),np.cos(s),s*0],axis=-1)
    l=np.stack([-np.cos(s),np.sin(s),s*0],axis=-1)
    z=np.array([0.,0.,1.])
    first=np.cos(f)[...,None]*v+np.sin(f)[...,None]*z
    bend=np.cos(t)[...,None]*(np.cos(f)[...,None]*z-np.sin(f)[...,None]*v)+np.sin(t)[...,None]*l
    turns=np.stack([b*0,b,b+d],axis=2)[...,None]
    direction=first[:,:,None]*np.cos(turns)+bend[:,:,None]*np.sin(turns)
    roots=np.broadcast_to(palms['roots_mm'],(len(s),5,3)).copy()
    a,e=cmc.T;x,y,z=roots[0,0]
    xo=x*np.cos(a)-y*np.sin(a)
    roots[:,0]=np.stack([xo*np.cos(e)-z*np.sin(e),x*np.sin(a)+y*np.cos(a),xo*np.sin(e)+z*np.cos(e)],1)
    new=np.zeros((len(s),21,3))
    new[:,1:]=np.concatenate([roots[:,:,None],roots[:,:,None]+np.cumsum(direction*palms['lengths_mm'][None,:,:,None],2)],axis=2).reshape(-1,20,3)
    return .001*new
def interp_rotation(x,y,t):
    change=y@x.transpose(0,2,1)
    return Rot.from_rotvec(Rot.from_matrix(change).as_rotvec()*t[:,None]).as_matrix()@x
def interp(v):
    # Keep actual observations only at original indices. All intermediate shapes are inferred.
    a=np.arange(3*n);left=a//3;right=(left+(a%3!=0)).clip(max=n-1);t=(a%3)/3
    def mix(x):
        f=t.reshape([-1]+[1]*(x.ndim-1))
        return x[left]*(1-f)+x[right]*f
    def rr(x):return interp_rotation(x[left],x[right],t)
    d={k:v[k].copy() for k in ['names','lengths_mm','roots_mm','hand_names','events']}
    d['index']=a;d['ts_sec']=a/30;d['cam']=mix(v['cam']);d['R']=rr(v['R']);d['yaw']=mix(np.unwrap(v['yaw']))
    d['is_anchor']=a%3==0
    for k in ['status','quality','method','wrist_method','source_status','template']:
        d[k]=v[k][left].copy()
    present=(d['status']>0)&(v['status'][right]>0)
    d['status'][~present]=0;d['quality'][~present]=0;d['method'][~present]=0;d['template'][~present]=-1
    d['status'][present&~d['is_anchor'][:,None]]=1
    d['quality']=np.minimum(d['quality'],v['quality'][right])
    d['source_status'][~d['is_anchor']]=0
    d['J']=j=mix(v['J'])
    for k,a0 in [(6,2),(10,2),(14,0),(18,0),(7,6),(11,10),(15,14),(19,18),(8,7),(12,11),(16,15),(20,19),(17,16),(21,20)]:
        ref=v['J'][:,k]-v['J'][:,a0]
        j[:,k]=j[:,a0]+unit(mix(ref))*mix(mag(ref))[:,None]
    d['angles']=mix(v['angles']);d['thumb_cmc']=mix(v['thumb_cmc'])
    d['axes']=np.full((len(j),2,3,3),np.nan)
    d['hands']=np.full((len(j),2,21,3),np.nan)
    i,s=np.where(present)
    d['axes'][i,s]=interp_rotation(v['axes'][left[i],s],v['axes'][right[i],s],t[i])
    local=fk(d['angles'][i,s],d['thumb_cmc'][i,s])
    h=local@d['axes'][i,s].transpose(0,2,1)+j[i,8+4*s,None]
    d['hands'][i,s]=h
    j[i,9+4*s]=h[:,[5,9,13,17]].mean(1)
    print('reconstruct residual',np.nanmax(abs(d['hands'][::3]-v['hands'])))
    for key in ['J','hands','R','yaw','cam','axes']:d[key][::3]=v[key]
    return d
if __name__=='__main__':
    v=dict(np.load(P/'anchors.npz'));d=interp(v)
    print('max arm residual',abs(mag(d['J'][:,7]-d['J'][:,8])-.267).max())
