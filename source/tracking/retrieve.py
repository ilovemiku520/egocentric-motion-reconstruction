"""Recover wrist positions. Rank feasible shapes from this same person's supported track.
Template IDs refer to the original matched subject and side. No evaluation marks."""
from kinematics import *
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from recover.recover import mask
cv.setNumThreads(1)
def library(side,size=42):
    ix=np.flatnonzero((palms['status'][:,side]==3)&(palms['quality'][:,side]>.81))
    local=(palms['hands'][ix,side]-palms['hands'][ix,side,:1])@palms['axes'][ix,side]
    feats=local[:,4::4].reshape(len(ix),-1)
    # Deterministic farthest-point sampling in fingertip space.
    ids=[np.argmin(mag(feats-np.median(feats,axis=0)))]
    dis=np.full(len(ix),10.)
    for _ in range(size-1):
        dis=np.minimum(dis,mag(feats-feats[ids[-1]]));ids.append(np.argmax(dis))
    return ix[ids],local[ids]
def contour_score(im,projected,origin,axis,scale):
    side=106;cx,cy=np.rint(origin).astype(int);x0,y0=cx-side,cy-side
    if not (106<cx<662 and 106<cy<460):return np.zeros(len(projected))
    crop=im[y0:y0+side+48,x0:x0+2*side].copy()
    binary=mask(crop)
    _,idx=cv.connectedComponents(binary)
    region=idx[side-5:side+6,side-5:side+6].ravel();region=region[region>0]
    if len(region)<25:return np.zeros(len(projected))
    comp=(idx==np.bincount(region).argmax()).astype(np.uint8)
    p=projected-[x0,y0]
    dist=cv.distanceTransform(1-comp,cv.DIST_L2,3)
    xx,yy=np.rint(p).astype(int).transpose(2,0,1)
    out=dist[yy.clip(0,len(comp)-1),xx.clip(0,comp.shape[1]-1)]
    cost=np.mean(np.minimum(out,18)**2,axis=1)*1.85
    # The outer hull of the identified limb constrains reach and fingers, including a narrow extended fingertip.
    yy,xx=np.where(comp);obs=np.column_stack((xx-side,yy-side))
    keep=obs@axis>3.
    if keep.sum()<40:return cost
    angles=np.deg2rad([-70,-45,-23,0,23,45,70])
    dirs=np.stack([axis,np.array([-axis[1],axis[0]])],1)@np.stack([np.cos(angles),np.sin(angles)])
    rim=np.percentile(obs[keep]@dirs,99.5,axis=0)
    pred=((projected-origin)@dirs).max(1)+scale*2.8
    return cost+np.mean(np.minimum(20,np.abs(pred-rim))**2,1)*.46
def admissible(j,i,s):
    S,E,W=j[i,6+s*4:9+s*4]
    return S,E,W
def process(d):
    rec=np.load(P/'recover/result2.npz');rec0=np.load(P/'recover/result.npz')
    rd=np.load(P/'redetect.npz');red=rd['points'];rc=rd['quality'];cl=rd['cls']
    v=palms;r=v['R'];c=v['cam'];j=v['J']
    for s in range(2):
        conf=rec['score'][:,s];length,width,pad=rec['aux'][:,s,:3].T
        strong=(length>111)&(pad>width*1.03)&(conf>.53)
        # Retain weaker stereo frames inside otherwise continuous long-arm observations.
        filled=np.zeros(n,bool)
        filled[1:-1]=strong[:-2]&strong[2:]&(conf[1:-1]>.40)&(abs(length[:-2]-length[2:])<27)&(length[1:-1]>111)
        strong|=filled
        # For shorter/foreshortened arms demand agreement of independent measures.
        match=(rec0['score'][:,s]>.48)&(conf>.48)&(mag(rec0['wrist'][:,s]-rec['wrist'][:,s])<.037)
        measured=(strong|(match&(length>83)&(pad>width)))&(v['status'][:,s]==0)
        valid=np.zeros(n,bool);observed=np.zeros(n,bool);tracks={}
        for i in np.flatnonzero(measured):
            S,E,W=admissible(j,i,s);z=r[i];cam=c[i];k=8+4*s
            a=rc[i,s];pick=a.argmax(1);u=red[i,s,np.arange(2),pick]
            q=a.max(1);x,dep,epi=st.triangulate(u[0],u[1])
            point=rec['wrist'][i,s];o=(point-cam)@z
            direct=(min(q)>.57 and np.median(epi)<4.8 and mag(st.project(o)-u[0,0])<16 and abs(mag(o)-dep[0])<.18)
            if direct:
                goal=cam+st.ray(u[0,0])*mag(o)@z.T
                point=.32*point+.68*goal
            pw=1. if strong[i] else .44
            t=point*pw+W*(1-pw)
            ee,ww=arm(S,E,W,t,cam)
            if mag(ee-E)>.185 or mag(ww-W)>.18 or mag(ww-t)>.07:continue
            valid[i]=True;observed[i]=direct;tracks[i]=(ww,u,q)
        # Exclude isolated, uncorroborated hypotheses.
        ids=np.flatnonzero(valid)
        source,local=library(s)
        bank=np.array([[a,b,g] for a in (-24,0,21) for b in (-45,0,45) for g in (-13,0,13)])
        diff=Rot.from_euler('xyz',bank,degrees=True).as_matrix()
        # Retain continuity of shape and palm rotation via discrete candidate tracking.
        for seq in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
            if len(seq)<2:continue
            allcost=[];rots=[];Wnew=[];Enew=[]
            for count,i in enumerate(seq):
                S,E,W=admissible(j,i,s);z=r[i];cam=c[i]
                ww,u,q=tracks[i]
                # Taper the boundary instead of teleporting the elbow in an unsupported frame.
                taper=min(1.,(count+1)/3,(len(seq)-count)/3)
                ee,ww=arm(S,E,W,W+(ww-W)*taper,cam)
                w=(ww-cam)@z
                y=unit((rec['palm'][i,s]-rec['wrist'][i,s])@z)
                x=unit(np.cross(unit(w),y))*(1-2*s)
                b=unit(np.cross(x,y))*(2*s-1)
                core=np.stack([x,y,b],1)
                basis=core@diff
                rot=basis.reshape(-1,1,3,3)
                shape=local[None]@rot.swapaxes(-1,-2)
                xyz=shape.reshape(-1,21,3)+w
                im=cv.imread(str(ROOT/'frames'/f'{i:04d}.jpg'))
                cost=np.zeros(len(xyz))
                for e in (0,1):
                    uv=st.project(xyz,e);orig=st.project(w,e)
                    axis=unit(st.project(w+.06*y,e)-orig)
                    cost+=.5*contour_score(im[:,768*(1-e):768*(2-e)],uv,orig,axis,.68/mag(w))
                    if observed[i]:
                        distance=mag(uv-u[e])
                        cost+=.78*np.mean(np.minimum(distance[:,1:],22)**2,1)
                cost+=np.repeat((bank[:,0]/15.)**2+(bank[:,1]/32.)**2+(bank[:,2]/12.)**2,len(local))
                allcost.append(cost.reshape(len(bank),-1))
                rots.append(basis);Wnew.append(ww);Enew.append(ee)
            obs=np.array(allcost)
            # Dynamic program over a per-frame shortlist. Penalize shape, identity and roll changes separately.
            K=34;ix=np.argsort(obs.reshape(len(seq),-1),1)[:,:K]
            carry=np.zeros(K);backs=[];last=None
            for row,i in enumerate(seq):
                bi,li=np.divmod(ix[row],len(local))
                vals=obs[row,bi,li]
                now=np.c_[(local[li,4::4]*1000).reshape(K,-1)/15,bank[bi]/10]
                if last is not None:
                    trans=cdist(last,now,'sqeuclidean')
                    paths=carry[:,None]+np.minimum(trans,96)
                    backs.append(paths.argmin(0));vals=vals+paths.min(0)
                carry=vals;last=now
            best=[int(carry.argmin())]
            for bp in backs[::-1]:best.append(int(bp[best[-1]]))
            chosen=ix[np.arange(len(seq)),best[::-1]];bi,li=np.divmod(chosen,len(local))
            orientations=np.stack([r[i]@rots[t][bi[t]] for t,i in enumerate(seq)])
            u,_,vh=np.linalg.svd(gaussian_filter1d(orientations,.86,axis=0))
            orientations=u@vh
            for row,i in enumerate(seq):
                k=8+4*s;src=int(source[li[row]])
                ww=Wnew[row];ee=Enew[row]
                d['J'][i,k-1:k+1]=[ee,ww];d['wrist_method'][i,s]=3 if observed[i] else 2
                adj=orientations[row]@v['axes'][src,s].T
                original=v['hands'][src,s]-v['hands'][src,s,:1]
                update(d,i,s,ww,original,src,adj)
                d['method'][i,s]=6 if observed[i] else 5
                d['status'][i,s]=1
                d['quality'][i,s]=min(.55,float(conf[i])*.5)
    print('all',np.unique(d['method'],return_counts=True))
if __name__=='__main__':
    d=dict(np.load(P/'supported.npz'));process(d)
    np.savez(P/'recovered.npz',**d)
