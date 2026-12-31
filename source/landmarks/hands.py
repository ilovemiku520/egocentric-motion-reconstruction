"""Fuse calibrated stereo and the model's wrist-relative depth. Express all 21 joints in body world coordinates."""
from detect import *
from scipy.ndimage import gaussian_filter1d as gf
parents=np.array([0,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19])
names=['wrist']+[k+'_'+j for k in ['thumb','index','middle','ring','little'] for j in (['cmc','mcp','ip','tip'] if k=='thumb' else ['mcp','pip','dip','tip'])]
def sm(x,w,s):
    return gf(np.nan_to_num(x)*w[:,None],s,axis=0,mode='nearest')/np.maximum(1.e-7,gf(w,s,mode='nearest')[:,None])
def mul(x,y):return x*y[...,None]
def tangent(displacement,d):
    # Orient the crop-relative frame tangent to the viewing ray.
    x=unit(np.cross([0.,1.,0.],d));y=np.cross(d,x)
    return displacement@np.stack([x,y,d],1)
def track(data,side):
    uv2=data['points'][:,:,side].copy()
    score=data['conf'][:,:,side,2].copy()
    cls=data['conf'][:,:,side,1]
    hand=cls if side else 1-cls
    score*=.4+.6*np.clip(hand/.36,0,1)
    k=8+4*side
    dl,dr=ray(uv2[:,0]),ray(uv2[:,1],1)
    rel=data['rel'][:,:,side]
    hl=tangent(rel[:,0],dl[:,0]);hr=tangent(rel[:,1]@R01.T,dr[:,0])
    ref=mag(local[:,k])
    pos,depth,epi=triangulate(uv2[:,0],uv2[:,1])
    relative=(hl*score[:,0,None,None]+hr*score[:,1,None,None])/np.maximum(1e-5,score.sum(1)[:,None,None])
    zoff=dot(relative,dl[:,0,None])
    diff=depth-zoff
    # A robust consensus over palm joints protects against isolated disparity failures on tiny fingers.
    ok=(depth>.21)&(depth<1.43)&(epi<5)&(abs(diff-ref[:,None])<.28)
    use=np.where(ok,diff,99.)
    total=ok.sum(1)
    med=np.take_along_axis(np.sort(use,1),(total//2)[:,None],1)[:,0]
    good=ok&(abs(diff-med[:,None])<.088)
    count=good.sum(1)
    depth_est=np.sum(good*diff,axis=1)/np.maximum(count,1)
    stereo=(score.min(1)>.36)&(count>=7)&(np.abs(depth_est-ref)<.205)
    wt=np.where(stereo,np.clip(count/15,0,1)*np.clip(score.min(1)/.75,0,1),0)
    dist=ref+sm(np.clip(depth_est-ref,-.16,.16)[:,None],wt,1.05)[:,0]*np.minimum(1,gf(wt,1.05)*2.1)*.86
    # Estimate each landmark's depth from world landmarks. Favor the left image on inconsistent rays.
    d=unit(mul(dl[:,0],score[:,0])+mul(dr[:,0],score[:,1]))
    z=dist[:,None]+dot(relative,d[:,None])
    ql=mul(dl,z)
    qr=base+mul(dr,z-dot(dr,base))
    gap=mag(ql-qr)
    w0=np.where(score[:,0]>.26,score[:,0]**2,0.)
    w1=np.where(score[:,1]>.26,score[:,1]**2,0.)
    ambig=(~stereo)&(w0*w1>0)&(np.median(gap,1)>.052)
    w1[ambig&(w0>=w1)]=0;w0[ambig&(w1>w0)]=0
    pts=(w0[:,None,None]*ql+w1[:,None,None]*qr)/np.maximum((w0+w1)[:,None,None],1.e-7)
    # Keep the wrist-to-finger skeleton close to a plausible local shape when either eye is occluded.
    dx=pts-pts[:,0,None,:]
    fused=dx+.17*(relative-dx)
    bones=fused-fused[:,parents]
    length=mag(bones)
    conf=score.max(1)
    ok=(conf>.47)&(mag(fused[:,9])>.042)&(mag(fused[:,9])<.156)&(mag(fused[:,5]-fused[:,17])>.028)
    ok&=(mag(pts[:,0]-local[:,k])<.198)&(mag(fused).max(1)<.26)
    if not ok.any():raise RuntimeError('No supported hand observations')
    typical=np.median(length[ok],axis=0)
    measurement=unit(bones@R.transpose(0,2,1))
    stable=unit(sm(measurement.reshape(n,-1),ok*conf,.60).reshape(n,21,3))
    segments=mul(stable,typical[None]*.54+.46*np.clip(length,.73*typical,1.26*typical))
    h=np.zeros_like(segments)
    for u in range(1,21):h[:,u]=h[:,parents[u]]+segments[:,u]
    diff=cam+np.einsum('nij,nj->ni',R,pts[:,0])-J[:,k]
    delta=sm(diff,conf*ok,.68)
    weight=gf(ok.astype(float),1.15)
    strength=np.clip(weight*1.82,0,1)*.93
    # Only bridge up to two consecutive missed times when adjacent shapes and wrists agree.
    status=np.where(ok,np.where(stereo,3,2),0)
    ids=np.flatnonzero(ok)
    for a,b in zip(ids,ids[1:]):
        if b-a not in [2,3] or mag(diff[a]-diff[b])>.13 or mag(h[a]-h[b]).mean()>.09:continue
        for t in range(a+1,b):
            blend=(t-a)/(b-a)
            h[t]=h[a]*(1-blend)+h[b]*blend
            status[t]=1
    # Use a bounded wrist correction. Re-solve the two-bone chain so fingers stay attached.
    sh,el,wr=J[:,k-2:k+1].transpose(1,0,2)
    tgt=wr+mul(delta,strength*np.minimum(1,.15/np.maximum(mag(delta),1.e-7)))
    d=unit(tgt-sh)
    L=np.clip(mag(tgt-sh),.147,.580)
    W=sh+mul(d,L)
    along=(.316**2-.267**2+L**2)/(2*L)
    pole=unit(el-sh-mul(d,dot(el-sh,d)))
    E=sh+mul(d,along)+mul(pole,np.sqrt(np.maximum(0,.316**2-along**2)))
    h+=W[:,None];h[status==0]=np.nan
    return h,status,W,E,conf,typical
def main():
    data=dict(np.load(P/'detections.npz'))
    body=J.copy();hands=[];codes=[];weights=[];lens=[]
    for s in range(2):
        h,c,w,e,q,typ=track(data,s)
        k=8+s*4;body[:,k-1]=e;body[:,k]=w
        body[:,k+1]+=w-J[:,k]
        body[c>0,k+1]=h[c>0][:,[5,9,13,17]].mean(1)
        hands.append(h);codes.append(c);weights.append(q);lens.append(typ)
        print('LR'[s],np.bincount(c,minlength=4),'bone lengths mm',np.rint(1000*typ))
    hands=np.stack(hands,1);codes=np.stack(codes,1)
    assert np.isfinite(body).all()
    assert np.array_equal(np.isfinite(hands).all((-1,-2)),codes>0)
    assert np.allclose(hands[:,:,0][codes>0],body[:,[8,12]][codes>0])
    assert np.array_equal(body[:,14:],J[:,14:])
    np.savez_compressed(P/'pose-landmarks.npz',J=body,hands=hands,status=codes,quality=np.stack(weights,1),hand_names=names,
                        names=v['names'],ts_sec=v['ts_sec'],index=v['index'],yaw=v['yaw'],cam=cam,R=R,events=v['events'])
    print('any direct',np.sum(codes.max(1)>=2),'both direct',np.sum(codes.min(1)>=2),'any including bridge',np.sum(codes.max(1)>0))
if __name__=='__main__':main()
