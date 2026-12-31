"""Offline calibrated place verification and gravity-preserving camera graph.
Usage: python -B graph.py RECORDING_DIRECTORY
No learned model is loaded here. Final retrieval uses ../features/places.npz.
"""
from fit import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from collections import Counter
import csv
seed_motion=dict(np.load(HERE/'motion.npz',allow_pickle=False))
r0,p0=seed_motion['R'],seed_motion['p']
n=len(p0)
orb=cv2.ORB_create(nfeatures=1300,nlevels=5,fastThreshold=11,edgeThreshold=18)
matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
def extract(i):
    left,right=read(i)
    k,h=orb.detectAndCompute(left,mask)
    p=np.asarray([a.pt for a in k],np.float32)
    x=rays(p)
    guess=project((x*1.6-B)@Q[0].T@Q[1],1)
    kw=dict(winSize=(17,17),maxLevel=2,criteria=(3,16,.025),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,e=cv2.calcOpticalFlowPyrLK(left,right,p,guess,**kw)
    b,ok2,_=cv2.calcOpticalFlowPyrLK(right,left,q,p.copy(),**kw)
    y=rays(q,1)@Q[1].T@Q[0]
    xy=(x*y).sum(1)
    depth=((x@B)-xy*(y@B))/np.maximum(1e-10,1-xy*xy)
    xyz=x*depth[:,None]
    err=norm(project((xyz-B)@Q[0].T@Q[1],1)-q)
    good=(ok[:,0]>0)&(ok2[:,0]>0)&(e[:,0]<22)&(norm(p-b)<1.2)&(err<1.4)&(depth>.42)&(depth<8)&(x[:,2]>.12)
    # Suppress repeat pyramid detections at one corner.
    cell=(p[good]//7).astype(int)
    _,jj=np.unique(cell[:,0]+120*cell[:,1],return_index=True)
    keep=np.flatnonzero(good)[jj]
    return h[keep],p[keep],xyz[keep]
def get_keys(idx):
    rows={}
    for i in idx:
        rows[i]=extract(i)
    return rows
def propose(idx,f):
    sim=f@f.T
    candidates={}
    for a,i in enumerate(idx):
        used=[]
        for b in np.argsort(-sim[a]):
            j=idx[b]
            if abs(j-i)<75 or any(abs(j-k)<15 for k in used):continue
            if norm(p0[i]-p0[j])>2.4:continue
            if min(i,j)<3 and max(i,j)>1499:continue # already used in axis_y
            candidates[tuple(sorted([i,j]))]=float(sim[a,b])
            used.append(j)
            if len(used)>=5:break
    return sorted(candidates.items(),key=lambda v:-v[1])
def fit_pair(x,y,px,py):
    # RANSAC uses stereo xyz in one camera and undistorted unit bearings in the other.
    keep=(y[:,2]/norm(y))>.34
    if keep.sum()<10:return
    good,rv,tv,ins=cv2.solvePnPRansac(x[keep],y[keep,:2]/y[keep,2,None],np.eye(3),None,iterationsCount=90,
        reprojectionError=.023,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
    if not good or ins is None or len(ins)<8:return
    # U maps camera j to i. delta is the j centre in camera i.
    U=cv2.Rodrigues(rv)[0].T
    delta=-U@tv[:,0]
    I=np.eye(3)
    for scale in [.04,.02,.01,.006,.005]:
        f=x-delta
        b=y@U.T
        v=unit(b)
        res=f-v*(f*v).sum(1)[:,None]
        D=I-v[:,None,:]*v[:,:,None]
        H=np.cross(I[None],v[:,None,:]).transpose(0,2,1)*norm(f)[:,None,None]
        # Include both reprojection directions in outlier suppression.
        rev=norm(unit(delta+b)-unit(x))
        w=1/(1+(norm(res)/norm(f)/scale)**2+(rev/scale)**2)/np.maximum(.4,norm(f))**2
        A=np.concatenate((D,H),axis=2)
        M=A.reshape(-1,6)
        W=(A*w[:,None,None]).reshape(-1,6).T
        d=np.linalg.solve(W@M+I6*1e-7,W@res.ravel())
        delta+=d[:3]
        U=Rot.from_rotvec(d[3:]).as_matrix()@U
    err=np.maximum(norm(project((x-delta)@U)-py),norm(project(y@U.T+delta)-px))
    return delta,U,err
I6=np.eye(6)
def verify(i,j,k1,k2):
    a,pa,xa=k1
    b,pb,xb=k2
    if min(len(a),len(b))<18:return 'few_keypoints'
    left=matcher.knnMatch(a,b,k=2)
    possible=[(m.queryIdx,m.trainIdx) for m,n in left if m.distance<65 and m.distance<.82*n.distance]
    if len(possible)<17:return 'few_matches'
    reverse=matcher.match(b,a)
    pairs=[(s,t) for s,t in possible if reverse[t].trainIdx==s]
    if len(pairs)<17:return 'few_mutual'
    aa,bb=np.asarray(pairs).T
    x,y=xa[aa],xb[bb]
    px,py=pa[aa],pb[bb]
    cv2.setRNGSeed(int(3+i*2000+j))
    f=fit_pair(x,y,px,py)
    r=fit_pair(y,x,py,px)
    if f is None or r is None:return 'ransac'
    d,U,err=f
    dr,Ur,errr=r
    good=np.maximum(err,errr)<4.0
    count=int(good.sum())
    if count<15 or count<len(aa)*.38:return 'inliers'
    area=min(cv2.contourArea(cv2.convexHull(p[good])) for p in (px,py))
    if area<14000:return 'coverage'
    if norm(d+U@dr)>.065 or Rot.from_matrix(U@Ur).magnitude()>.035:return 'symmetry'
    u=Rot.from_matrix(U@Ur).as_rotvec()
    U=Rot.from_rotvec(-u*.5).as_matrix()@U
    d=.5*(d-U@dr)
    delta=r0[i]@d
    omega=Rot.from_matrix(r0[i]@U@r0[j].T).as_rotvec()
    if norm(omega[:2])>.06 or abs(omega[2])>.23 or norm(p0[j]-p0[i]-delta)>.85:return 'prior'
    quality=np.maximum(err,errr)[good]
    return dict(i=int(i),j=int(j),matches=len(aa),support=count,area_px2=int(area),resid_px=float(np.median(quality)),
                dx=float(delta[0]),dy=float(delta[1]),dz=float(delta[2]),dyaw=float(omega[2]),
                tilt_deg=float(np.degrees(norm(omega[:2]))),sym_m=float(norm(d+U@dr)))
def get_edges():
    start=time.monotonic()
    desc=np.load(HERE.parent/'features'/'places.npz',allow_pickle=False)
    idx=desc['indices'].astype(int)
    feats=desc['feat'].astype(float)
    assert np.all(np.diff(idx)>0) and idx[0]>=0 and idx[-1]<n and np.isfinite(feats).all() and feats.shape[0]==len(idx)
    keys=get_keys(idx)
    props=propose(idx,unit(feats))
    print(len(keys),'keyframes',len(props),'candidate pairs in',round(time.monotonic()-start,2),'s')
    failed=Counter()
    edges=[]
    for (i,j),sim in props:
        edge=verify(i,j,keys[i],keys[j])
        if isinstance(edge,str):failed[edge]+=1
        else:edge['cosine']=sim;edges.append(edge)
    print('accepted',len(edges),'rejected',failed,'elapsed',time.monotonic()-start)
    return edges,dict(retrieval='features/places.npz',dim=feats.shape[1],keyframes=len(keys),num_candidates=len(props),rejected=dict(failed))
def pack(edges):
    i=np.array([e['i'] for e in edges],int)
    j=np.array([e['j'] for e in edges],int)
    d=np.array([[e[k] for k in ('dx','dy','dz','dyaw')] for e in edges],float).reshape(-1,4)
    return i,j,d
def rotz(theta):
    return Rot.from_rotvec(np.column_stack((np.zeros((len(theta),2)),theta))).as_matrix()
def residual(state,i,j,m):
    # Node state is the axis_y world position and an additive world-axis yaw.
    t=np.einsum('ijk,ik->ij',rotz(state[i,3]),m[:,:3])
    e=state[j]-state[i]
    e[:,:3]-=t
    e[:,3]-=m[:,3]
    return e,t
def solve(E):
    a,b,l=pack(E)
    # axis_y sequential motion and original endpoint observation retained as priors.
    i=np.r_[np.arange(n-1),0,a]; j=np.r_[np.arange(1,n),n-1,b]
    state=np.column_stack((p0.copy(),np.zeros(n)))
    m=np.vstack((state[j[:n]]-state[i[:n]],l))
    sigma=np.tile([.004,.004,.004,.0008],(len(i),1))
    sigma[n-1]=[.013,.013,.013,.004]
    for k,e in enumerate(E):
        q=np.clip((40/e['support'])**.5,.7,1.45)
        sigma[n+k]=np.array([.026,.026,.026,.009])*q
    row=np.arange(len(i)*4)
    rr=np.r_[row,row,row[0::4],row[1::4]]
    ii=(i[:,None]*4+np.arange(4)).ravel()
    jj=(j[:,None]*4+np.arange(4)).ravel()
    cc=np.r_[ii,jj,4*i+3,4*i+3]
    for iteration in range(9):
        err,t=residual(state,i,j,m)
        # Joint Cauchy weight per nonlocal measurement, with a gradual tightening.
        z=norm(err[n:]/sigma[n:])
        g=max(3.5,16/2**iteration)
        w=1/sigma
        w[n:]/=np.sqrt(1+(z[:,None]/g)**2)
        vals=np.r_[-w.ravel(),w.ravel(),t[:,1]*w[:,0],-t[:,0]*w[:,1]]
        A=coo_matrix((vals,(rr,cc)),shape=(len(row),n*4)).tocsc()[:,4:]
        x=spsolve(A.T@A,-A.T@(err*w).ravel())
        state[1:]+=x.reshape(-1,4)
    return state
def assess(E,state):
    i,j,d=pack(E)
    old=residual(np.column_stack((p0,np.zeros(n))),i,j,d)[0]
    new=residual(state,i,j,d)[0]
    for k,edge in enumerate(E):
        edge.update(before_m=float(norm(old[k,:3])),after_m=float(norm(new[k,:3])),
                    before_yaw_deg=float(abs(np.degrees(old[k,3]))),after_yaw_deg=float(abs(np.degrees(new[k,3]))))
        edge['split']='train' if i[k]%10==0 and j[k]%10==0 else ('holdout' if i[k]%10==5 and j[k]%10==5 else 'mixed')
    return E
def summary(E):
    out={'n':len(E)}
    if not E:return out
    for key in ('support','resid_px','before_m','after_m','before_yaw_deg','after_yaw_deg'):
        vals=[e[key] for e in E]
        out[key+'_median']=float(np.median(vals))
        out[key+'_p90']=float(np.percentile(vals,90))
    out['position_improved']=sum(e['after_m']<e['before_m'] for e in E)
    return out
def run(E,meta):
    state=solve([e for e in E if e['i']%10==0 and e['j']%10==0])
    R=rotz(state[:,3])@r0
    p=state[:,:3]
    E=assess(E,state)
    for key in ['train','holdout','mixed']:
        meta[key]=summary([e for e in E if e['split']==key])
    meta['accepted']=len(E)
    meta['sep_over_30sec']=sum(e['j']-e['i']>=300 for e in E)
    meta['max_step_m']=float(norm(np.diff(p,axis=0)).max())
    meta['max_step_change_m']=float(norm(np.diff(p-p0,axis=0)).max())
    meta['max_position_change_m']=float(norm(p-p0).max())
    meta['max_yaw_change_deg']=float(abs(np.degrees(state[:,3])).max())
    meta['max_yaw_increment_change_deg']=float(abs(np.degrees(np.diff(state[:,3]))).max())
    print(json.dumps(meta,indent=2))
    i,j,d=pack(E)
    result={**seed_motion,'R':R,'p':p,'loop_i':i,'loop_j':j,'loop_train':np.array([e['split']=='train' for e in E],bool),
        'loop_holdout':np.array([e['split']=='holdout' for e in E],bool),'loop_inliers':np.array([e['support'] for e in E]),
        'loop_resid_px':np.array([e['resid_px'] for e in E]),'loop_delta_seed_world':d,'yaw_correction':state[:,3]}
    target=HERE/('motion_graph.npz')
    assert np.isfinite(p).all() and np.isfinite(R).all() and np.allclose(np.linalg.det(R),1) and np.allclose(p[0],p0[0])
    np.savez(target,**result)
    with np.load(target,allow_pickle=False) as final:
        assert np.array_equal(final['R'],R) and np.array_equal(final['p'],p)
        train, test = final['loop_train'], final['loop_holdout']
        assert not set(np.r_[i[train],j[train]]) & set(np.r_[i[test],j[test]])
    with (HERE/('graph_edges.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(E[0].keys()) if E else ['i','j'])
        w.writeheader();w.writerows(E)
    (HERE/('graph_report.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
if __name__=='__main__':
    run(*get_edges())

