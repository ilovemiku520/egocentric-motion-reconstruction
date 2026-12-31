"""Two-view thin object fitting. No pose estimates or contact labels as input."""
from core import *
from scipy.optimize import least_squares
out=P/'stirrer';out.mkdir(exist_ok=True)
def detect(im):
    pic,offset=sample(im,[403,289],482,515)
    mask=cv.inRange(cv.cvtColor(pic,cv.COLOR_BGR2HSV),(10,33,112),(33,179,255))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,5)))
    n,labels,stats,cent=cv.connectedComponentsWithStats(mask)
    cands=[]
    for i,(x,y,w,h,count) in enumerate(stats[1:],1):
        if not (35<h<133 and 3<w<72 and 170<count<1300 and y>30 and y+h<513):continue
        rr=np.column_stack(np.where(labels==i))[:,::-1]
        rect=cv.minAreaRect(rr.astype(np.float32))
        if min(rect[1])>21 or min(rect[1])<3:continue
        line=cv.fitLine(rr,cv.DIST_HUBER,0,.01,.01).ravel()
        axis=unit(line[:2]);axis=axis if axis[1]>0 else -axis
        if axis[1]<.77:continue
        start=line[2:];along=(rr-start)@axis;cross=(rr-start)@np.array([axis[1],-axis[0]])
        a,b=np.percentile(along,[1.5,98.5]);width=np.percentile(cross,97)-np.percentile(cross,3)
        if b-a<4.1*width or width>14.5:continue
        high=(start+axis*(a-1)+offset+.5)/2.5-.5
        low=(start+axis*b+offset+.5)/2.5-.5
        cands.append((high,low,width,count))
    return cands
def paired(L,R):
    best=None;loss=1e5
    for a,b,w,n in detect(L):
        for x,y,vv,m in detect(R):
            t,z,e=st.triangulate(a,x)
            if not (.32<z<1.2 and e<3.4 and mag(a-b)>14 and mag((a-b)-(x-y))<9):continue
            cost=e+mag((a-b)-(x-y))*.16+abs(w-vv)*.17-(m+n)*.00045
            if cost<loss:loss=cost;best=np.array([[*a,*b,w],[*x,*y,vv]])
    return best
def interp(x):
    flat=x.reshape(len(x),-1);t=np.arange(len(x));valid=np.isfinite(flat[:,0])
    return np.stack([np.interp(t,t[valid],col[valid]) for col in flat.T],1).reshape(x.shape)
def normalize(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
if __name__=='__main__':
    keys=np.arange(1296,1398);raw=np.full((len(keys),2,5),np.nan)
    for k,(l,r) in read(keys[0],keys[-1]+1):
        pair=paired(l,r)
        if pair is not None:raw[k-keys[0]]=pair
    np.save(out/'detections.npy',raw)
    ok=np.isfinite(raw[:,0,0]);print('stereo detections',ok.sum(),'miss',keys[~ok])
    sampled=interp(raw)
    a,z,e=st.triangulate(sampled[:,0,:2],sampled[:,1,:2])
    vec=normalize(sampled[:,:,2:4]-sampled[:,:,:2])
    proj=sampled[:,:,:2]+vec*17
    b,z1,e1=st.triangulate(proj[:,0],proj[:,1])
    # Estimate along-axis depth variation on the same projected shaft length, regularize disparity noise.
    dz=gf(np.clip(z1-z,-.029,.029),2)
    z=gf(z,1.05)
    a=st.ray(sampled[:,0,:2])*z[:,None]
    b=st.ray(proj[:,0])*(z+dz)[:,None]
    axis=normalize(gf(normalize(b-a),1.65,axis=0))
    # Estimate constant width and visible extent from both images. Extend through the hidden grip.
    rad=sampled[:,:,4].mean(1)*mag(a-b)/17/5
    length=mag(a-b)*mag(sampled[:,0,:2]-sampled[:,0,2:4])/17
    print('rad, len',np.percentile(rad[ok],[20,50,80]),np.percentile(length[ok],[20,50,80]))
    w=float(np.clip(np.median(rad[ok]),.003,.0065));L=np.percentile(length[ok],85)+.038
    b=a+L*axis
    aa=C[keys]+np.einsum('kij,kj->ki',R[keys],a)
    bb=C[keys]+np.einsum('kij,kj->ki',R[keys],b)
    valid=gf(ok.astype(float),1.8)>.36
    print(keys[valid][[0,-1]],w,L)
    confidence=np.where(ok,.93,.55)*np.exp(-.055*e)
    np.savez(out/'object.npz',frames=keys[valid],a=aa[valid],b=bb[valid],radius=np.full(valid.sum(),w),confidence=confidence[valid],direct=ok[valid])
    for l in np.flatnonzero(valid)[::6]:
        k=keys[l];tip=H[k,1,[4,8,12,16,20]];closest=aa[l]+np.clip((tip-aa[l])@unit(bb[l]-aa[l]),0,L)[:,None]*unit(bb[l]-aa[l])
        print(k,int(ok[l]),round(z[l],3),np.round(mag(tip-C[k])[:2],3),'gap',np.round(1e3*(mag(tip-closest)-w-.007),1))
