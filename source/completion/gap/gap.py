"""Offline whole-hand inpainting with a motion-conditioned Gaussian prior and endpoint constraints."""
import argparse, json, hashlib, csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d as gf
D=Path(__file__).resolve().parent
FIELDS=('angles','thumb_cmc','axes','hands')
def runs(x):
    return np.flatnonzero(np.diff(np.r_[False,x,False])).reshape(-1,2)

def local(q,cmc,p):
    # Same FK convention as tracking/skeleton.py. Radians, metres for output.
    s,f,b,d,t=q.transpose(2,0,1)
    v=np.stack([np.sin(s),np.cos(s),s*0],axis=-1)
    l=np.stack([-np.cos(s),np.sin(s),s*0],axis=-1)
    z=np.array([0.,0.,1.])
    first=np.cos(f)[...,None]*v+np.sin(f)[...,None]*z
    bend=np.cos(t)[...,None]*(np.cos(f)[...,None]*z-np.sin(f)[...,None]*v)+np.sin(t)[...,None]*l
    turns=np.stack([b*0,b,b+d],axis=2)[...,None]
    direction=first[:,:,None]*np.cos(turns)+bend[:,:,None]*np.sin(turns)
    roots=np.broadcast_to(p['roots_mm'],(len(s),5,3)).copy()
    a,e=cmc.T;x,y,z=roots[0,0]
    xo=x*np.cos(a)-y*np.sin(a)
    roots[:,0]=np.stack([xo*np.cos(e)-z*np.sin(e),x*np.sin(a)+y*np.cos(a),xo*np.sin(e)+z*np.cos(e)],1)
    new=np.zeros((len(s),21,3))
    new[:,1:]=np.concatenate([roots[:,:,None],roots[:,:,None]+np.cumsum(direction*p['lengths_mm'][None,:,:,None],2)],axis=2).reshape(-1,20,3)
    return .001*new

def trans(x):return x.transpose(0,2,1)
def project(x):
    a,_,b=np.linalg.svd(x)
    a[:,:,2]*=np.sign(np.linalg.det(a@b))[:,None]
    return a@b
def relative(a,b):return R.from_matrix(b@trans(a)).as_rotvec()
def move(a,d):return R.from_rotvec(d).as_matrix()@a
def mix(a,b,t):return move(a,relative(a,b)*np.asarray(t)[...,None])
def unit(x):return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))
def bridge(valid):
    i=np.arange(len(valid));obs=i[valid]
    pos=obs.searchsorted(i)
    x=obs[np.maximum(pos-1,0)];y=obs[np.minimum(pos,len(obs)-1)]
    t=np.clip((i-x)/np.maximum(y-x,1),0,1)
    return x,y,t,np.minimum(abs(i-x),abs(i-y))
def interp(x,a,b,t):return (1-t[:,None])*x[a]+t[:,None]*x[b]

def body(p,s):
    # Do not read J[:,9] or J[:,13]. These points are computed from hand pose.
    j=p['J'];u=8+4*s
    C=R.from_euler('z',p['yaw']).as_matrix()
    S,E,W=[j[:,i] for i in (u-2,u-1,u)]
    loc=lambda x:(x[:,None]@C)[:,0]
    f=loc(unit(W-E));g=loc(unit(E-S));r=loc(W-j[:,2])
    other=loc(j[:,12-4*s]-j[:,2])
    posture=np.c_[f/0.65,g/1.1,r/0.36,other/0.8]
    return C, gf(posture,.9,axis=0),W

def posterior(feat,labels,valid,source,quality):
    n=len(valid)
    # Retain reliable sparse exemplars and both gap boundaries.
    a,b=np.array(runs(valid)).T
    keep=valid & ((np.arange(n)%3==0)|np.isin(np.arange(n),np.r_[a,b-1]))
    ix=np.flatnonzero(keep & source)
    if len(ix)<16:raise ValueError('insufficient observed poses')
    y=labels[ix]
    mu=np.mean(y,0)
    def kernel(ids):
        d=cdist(feat[ids],feat[ix])
        r=np.abs(ids[:,None]-ix[None,:])
        def m(x):return (1+x)*np.exp(-x)
        return .28*m(d*1.7)+.30*m(r/37.)+.42*m(r/10.)*m(d*.95)
    k=kernel(ix);k.flat[::len(k)+1]+=.014+.09*(1-quality[ix])**2
    alpha=cho_solve(cho_factor(k),y-mu)
    out=np.empty_like(labels)
    for st in range(0,n,256):
        ids=np.arange(st,min(st+256,n))
        out[ids]=kernel(ids)@alpha+mu
    return out

def toward(ref,direction,cap=0.):
    axis=np.cross(ref,direction)
    r=np.arctan2(np.linalg.norm(axis,axis=1),np.sum(ref*direction,axis=1))
    return unit(axis)*np.maximum(0.,r-cap)[:,None]

def regularize(A,q,fore,valid):
    # Keep observed endpoints fixed. Damp isolated excursions on SO(3), and restrict virtual wrist bends.
    A=A.copy();q=q.copy()
    idx=np.where(~valid)[0]
    l=np.maximum(0,idx-1);r=np.minimum(len(valid)-1,idx+1)
    reg=A[idx].copy(); orig=q[idx].copy()
    for _ in range(12):
        mid=mix(A[l],A[r],np.full(len(idx),.5))
        cur=mix(mid,reg,.075)
        adj=mix(A[idx],cur,.76)
        A[idx]=move(adj,toward(adj[:,:,1],fore[idx],np.deg2rad(71.75)))
        q[idx]=.46*(q[l]+q[r])+.08*orig
    return A,q

def derive(p,s,valid,method='prior',strength=1.,hand_strength=.85,transport=.0):
    C,feat,W=body(p,s)
    n=len(valid);jj=np.flatnonzero(valid)
    qi=np.full((n,27),np.nan);qi[jj,:25]=p['angles'][jj,s].reshape(-1,25);qi[jj,25:]=p['thumb_cmc'][jj,s]
    # Reflection converts the left wrist to a proper rotation for interpolation.
    mirror=np.diag([2*s-1.,1.,1.]);rot=np.full((n,3,3),np.nan);rot[jj]=p['axes'][jj,s]@mirror
    a,b,t,dist=bridge(valid);q0=interp(qi,a,b,t)
    A0=mix(rot[a],rot[b],t)
    if method=='nearest':
        k=np.where(t<.5,a,b);q=q0*0+qi[k];A=rot[k]
    elif method=='linear':
        q,A=q0,A0
    else:
        # Train independently by side, excluding interpolated and retrieved poses that could contain held-out poses.
        gold=(p['method'][:,s]==1)&(p['is_anchor'])&(p['quality'][:,s]>.50)
        if 'template' in p:
            # Nonnegative template slots refer to the earlier 10 Hz track.
            template=p['template'][:,s].astype(int)*3
            gold &= (template<0)|valid[np.clip(template,0,n-1)]
        vals=np.c_[qi,(trans(C)@rot).reshape(n,9)]
        m=posterior(feat,vals,valid,gold,p['quality'][:,s])
        # Interpolate corrections to the predicted pose. Corrections decay as evidence vanishes.
        raw=C@project(m[:,27:].reshape(-1,3,3))
        # Keep orientation adjacent to the endpoint geodesic for short gaps.
        diff=relative(A0,raw)
        off=qi-m[:,:27]
        fall=np.exp(-dist/13.)
        qg=m[:,:27]+fall[:,None]*interp(off,a,b,t)
        # A tapered window limits the velocity step at either edge.
        taper=(1-np.exp(-dist/4.))**1.5
        q=q0+np.minimum(1.,hand_strength)*taper[:,None]*(qg-q0)
        change=gf(diff,1.7,axis=0)
        A=move(A0,change*(strength*taper)[:,None])
        fore=unit(W-p['J'][:,7+4*s])
        if transport:
            fore0=unit(interp(fore,a,b,t))
            A=move(A,toward(fore0,fore)*(transport*taper)[:,None])
        A[valid]=rot[valid]
        A,q=regularize(A,q,fore,valid)
        q=np.clip(q,qi[jj].min(0),qi[jj].max(0))
    q[valid]=qi[valid]; A[valid]=rot[valid]
    h=local(q[:,:25].reshape(n,5,5),q[:,25:],p)@trans(A@mirror)+W[:,None]
    # Confidence denotes support, not a probability that a hidden gesture is correct.
    confidence=np.minimum(.46,.46*np.exp(-dist/13.)*(.6+.4*np.maximum(p['quality'][a,s],p['quality'][b,s])))
    confidence[valid]=p['quality'][valid,s]
    out={'axes':A@mirror,'hands':h,'angles':q[:,:25].reshape(n,5,5),'thumb_cmc':q[:,25:],'confidence':confidence,'distance':dist}
    for key in FIELDS:out[key][jj]=p[key][jj,s]
    return out

def masks(p,s):
    # All runs are deterministic, consecutive tracked estimates with short context on both sides.
    mask=(p['method'][:,s]==1)&(p['quality'][:,s]>.50)
    blocks=[]
    for i,(a,b) in enumerate(runs(mask)):
        start=a+4
        while b-4-start>=8:
            limit=b-4-start
            # Choose 10 Hz anchors at both ends to avoid borrowing poses from inside the mask.
            assert (start-1)%3==0
            length=max(x for x in [8,17,29,59] if x<=limit)
            blocks.append((start,start+length))
            start+=length+13
    return [(int(a),int(b),'dev' if i%3==s else 'test') for i,(a,b) in enumerate(blocks)]

def evaluate(p,split,settings):
    rows=[]
    for s in (0,1):
        valid=p['method'][:,s]>0
        blocks=masks(p,s)
        for a,b,_ in blocks:valid[a:b]=False
        for name,kwargs in settings:
            # All held-out poses are removed before inference. Body estimates, including wrists, stay fixed.
            masked=dict(p)
            for field in (*FIELDS,'quality','J'):
                masked[field]=p[field].copy()
                if field=='J':masked[field][:,[9,13]]=np.nan
                else:masked[field][~valid,s]=np.nan
            z=derive(masked,s,valid,**kwargs)
            pos=z['hands'];truth=p['hands'][:,s]
            error=np.linalg.norm(truth-pos,axis=2)*1000.
            palmtrue=(truth-truth[:,:1])@p['axes'][:,s]
            palmest=(pos-pos[:,:1])@z['axes']
            finger=np.linalg.norm(palmtrue-palmest,axis=2)*1000.
            for a,b,part in blocks:
                if part!=split:continue
                rows.append(dict(side=int(s),start=a,stop=b,model=name,length=b-a,
                  mean_tip_mm=float(error[a:b,4::4].mean()),mean_all_mm=float(error[a:b,1:].mean()),mean_palm_tip_mm=float(finger[a:b,4::4].mean())))
    summary={}
    for name,_ in settings:
        r=[o for o in rows if o['model']==name]
        w=np.array([o['length']for o in r])
        summary[name]=dict(blocks=len(r),frames=int(w.sum()))
        for key in ('mean_tip_mm','mean_all_mm','mean_palm_tip_mm'):
            x=np.array([o[key] for o in r]);summary[name][key]=float(np.average(x,weights=w))
            summary[name]['median_block_'+key]=float(np.median(x))
    with (D/f'{split}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (D/f'{split}.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=1))

def fill(p,kwargs):
    valid=p['method']>0
    assert np.array_equal(valid,np.isfinite(p['hands']).all((2,3)))
    both=[derive(p,s,valid[:,s],**kwargs) for s in range(2)]
    z={k:np.stack([x[k] for x in both],1) for k in both[0]}
    z['inferred']=~valid
    assert all(np.isfinite(a).all() for a in z.values())
    assert all(np.array_equal(z[k][valid],p[k][valid]) for k in FIELDS)
    assert np.max(abs(np.linalg.det(z['axes'])-[-1,1]))<1e-5
    assert np.array_equal(z['hands'][:,:,0],p['J'][:,[8,12]])
    q=z['angles'];cmc=z['thumb_cmc']
    posed=local(q.reshape(-1,5,5),cmc.reshape(-1,2),p).reshape(len(valid),2,21,3)@z['axes'].swapaxes(-1,-2)+z['hands'][:,:,:1]
    err=abs(posed-z['hands'])
    check={'known_max_fk_error_mm':float(err[valid].max()*1000),'filled_max_fk_error_mm':float(err[~valid].max()*1000),'missing_count_by_side':(~valid).sum(0).tolist()}
    h=z['hands'][:,:,4::4]-z['hands'][:,:,:1]
    v=np.linalg.norm(np.diff(h,axis=0),axis=-1)*1000
    for mask,name in [(valid[1:]!=valid[:-1],'seam'),(valid[1:]&valid[:-1],'tracked'),(~valid[1:]&~valid[:-1],'inside')]:
        check[name+'_tip_speed_mm_per_frame_q50_q95_q99_max']=np.percentile(v[mask],[50,95,99,100]).tolist()
    np.savez_compressed(D/'filled.npz',**z)
    (D/'checks.json').write_text(json.dumps(check,indent=2))
    print(json.dumps(check,indent=1))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--pose',type=Path,default=D.parents[1]/'interaction'/'pose-interaction.npz')
    cli.add_argument('--mode',choices=('dev','test','fill'),default='fill')
    args=cli.parse_args()
    p=dict(np.load(args.pose,allow_pickle=False))
    params=dict(strength=.85,hand_strength=.5)
    if args.mode=='fill':fill(p,params)
    else:
        settings=[('nearest',dict(method='nearest')),('slerp',dict(method='linear')),('prior',params)]
        if args.mode=='dev':
            settings.extend([('less',dict(strength=.45,hand_strength=.5)),('more',dict(strength=1.,hand_strength=1.)),('carry',dict(strength=.6, hand_strength=.40,transport=.35)),('dynamic',dict(strength=.40,hand_strength=.3,transport=.72))])
        evaluate(p,args.mode,settings)
