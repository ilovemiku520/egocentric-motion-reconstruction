"""Suppress transfers with poor endpoints. Correct detector-backed gaps without flipping the hand."""
from kinematics import *
def refit(d):
    points=np.load(ROOT/'landmarks/detections.npz')['points']
    for i,s in np.argwhere(d['method']==4):
        k=8+4*s;c=d['cam'][i];z=d['R'][i];u=points[i,:,s].astype(float)
        S,E,W=palms['J'][i,k-2:k+1]; ww=d['J'][i,k]
        base=palms['axes'][i,s]; start=(ww-c)@z
        # Angular deviation and wrist depth are penalized in addition to landmark reprojection.
        wt=np.sqrt(np.tile(np.array([1.]+[.06,.18,.34,1.]*5),(2,1)))[:,:,None]
        best=1e10;winner=None
        for a in [i-1,i,i+1]:
            if not (0<=a<n and palms['status'][a,s]):continue
            local=palms['hands'][a,s]-palms['hands'][a,s,:1]
            axes=palms['axes'][a,s];ph=local@axes@base.T@z
            def decode(x):
                mat=Rot.from_rotvec(x[:3]).as_matrix()
                w=start+unit(start)*x[3]
                return mat,w
            def fun(x):
                mat,w=decode(x)
                img=(both(w+ph@mat.T)-u)*wt
                return np.r_[img.ravel(),x[:3]*15,x[3]*325]
            result=least_squares(fun,np.zeros(4),bounds=([-.38]*3+[-.045],[.38]*3+[.045]),loss='soft_l1',f_scale=7,max_nfev=20)
            mat,w=decode(result.x)
            obj=result.cost+22*(i!=a)
            if obj<best:
                best=obj;winner=local,a,z@mat@z.T@base@axes.T,c+w@z.T
        local,a,mat,target=winner
        el,wp=arm(S,E,W,target,c)
        d['J'][i,k-1:k+1]=el,wp
        update(d,i,s,wp,local,a,mat)
def revert(d,i,s):
    for key in ['status','quality','angles','thumb_cmc','axes','hands']:
        d[key][i,s]=palms[key][i,s]
    k=8+4*s;d['J'][i,k-1:k+2]=palms['J'][i,k-1:k+2]
    d['method'][i,s]=int(d['status'][i,s]>0);d['template'][i,s]=i if d['status'][i,s] else -1
    d['wrist_method'][i,s]=0
def turn(d):
    a=d['axes'][:,:,:,2]
    return np.degrees(np.arccos(np.clip(dot(a[:-1],a[1:]),-1,1)))
def stabilize(d):
    m=d['method']
    # A brief transfer that leads to a grossly incompatible directly observed pose is rejected.
    for i,s in np.argwhere(turn(d)>65):
        if m[i,s]==3 and m[i+1,s] in (1,2,4):
            while i>=0 and m[i,s]==3:
                revert(d,i,s);i-=1
    for it in range(60):
        errs=turn(d)
        if np.nanmax(errs)<56:break
        for i,s in np.argwhere(errs>55)[::(-1 if it%2 else 1)]:
            l=i;u=i+1
            if m[l,s]<4 and m[u,s]<4:
                for t in (l,u):
                    if m[t,s]==2:revert(d,t,s)
                continue
            move=u if m[u,s]>m[l,s] or (m[u,s]==m[l,s] and it%2) else l
            other=l+u-move
            axis=d['axes'][move,s,:,2]
            adj=parallel(axis,d['axes'][other,s,:,2])
            mat=Rot.from_rotvec(Rot.from_matrix(adj).as_rotvec()*(1-54/errs[i,s])).as_matrix()
            hand=d['hands'][move,s];hand[:]=(hand-hand[0])@mat.T+hand[0]
            d['axes'][move,s]=mat@d['axes'][move,s]
            d['J'][move,9+4*s]=hand[[5,9,13,17]].mean(0)
    print('peak turn',np.nanmax(turn(d)))
def mesh_guard(d,checkall=False):
    changed=np.flatnonzero((d['method']>1).any(1))
    hits=guard(d,None if checkall else changed)
    print('crossing frames before',len(hits),str(hits[:4])[:345])
    for i,errors in hits:
        # Preserve the opposite hand if only one side is responsible.
        sides=[s for s in range(2) if d['method'][i,s]>1]
        def responsibility(s):
            prefix='LR'[s]+'.'
            cnt=sum(1 for _,a,b in errors for name in (a,b) if name.startswith(prefix) and name[2:] not in ('thigh','thighband','knee','shin','ankle','shoe','sole','hip'))
            return (-cnt,-int(d['method'][i,s]))
        for s in sorted(sides,key=responsibility):
            revert(d,i,s)
            if not guard(d,[i]):break
        assert not guard(d,[i]),(i,errors)
    return hits
if __name__=='__main__':
    d=dict(np.load(P/'recovered.npz'));refit(d)
    legs=P/'legs/result.npz'
    d['J'][:,15:18]=np.load(legs)['J'][:,15:18]
    stabilize(d)
    for num in range(5):
        if not mesh_guard(d,not num):break
        stabilize(d)
    else:raise RuntimeError('remaining collisions')
    print('shape sources',np.unique(d['method'],return_counts=True))
    print('peak angle',np.nanmax(turn(d)))
    np.savez_compressed(P/'anchors.npz',**d)
