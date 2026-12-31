"""Native 30 Hz pose. Use cycle-checked patch trajectories as deviations from the two anchors."""
from skeleton import *
import json,time
def update_flow(d,v):
    tracks=np.load(P/'measured.npz');f=tracks['f'];b=tracks['b'];seed=tracks['seed']
    ww=(v['J'][:,[8,12]]-v['cam'][:,None])@v['R']
    assert np.allclose(seed[:,0,:,0],st.project(ww))
    assert np.allclose(seed[:,0,:,1:21],st.project((v['hands'][:,:,1:]-v['cam'][:,None,None])@v['R'][:,None]),equal_nan=True)
    val=np.zeros((len(d['J']),2,2,25),np.float32)
    for step in [1,2]:
        t=step/3
        k=np.arange(0,len(f)-1)
        fa=f[k,:,step]; ba=b[k,:,step];x=seed[k];y=seed[k+1]
        # Both tracks, when available, estimate the nonlinear offset relative to their own endpoints.
        ef=f[k,:,3];eb=b[k,:,0]
        df=fa[...,:2]-((1-t)*x+t*ef[...,:2]);db=ba[...,:2]-((1-t)*eb[...,:2]+t*y)
        def conf(end,ref):
            return np.nan_to_num(end[...,2]*np.exp(-np.minimum(24,(mag(end[...,:2]-ref)/8.0)**2)))
        cf=conf(ef,y);cb=conf(eb,x)
        weight=np.maximum(cf,cb)*np.exp(-np.minimum(22,np.nan_to_num(mag(df-db)/4.)**2)*(np.minimum(cf,cb)>.2))
        target=((1-t)*x+t*y)+(np.nan_to_num(df)*cf[...,None]+np.nan_to_num(db)*cb[...,None])/np.maximum(.00001,(cf+cb)[...,None])
        val[3*k+step]=weight
        for left in k:
            ind=int(3*left+step)
            j=d['J'][ind];h=d['hands'][ind];z=d['R'][ind];cam=d['cam'][ind]
            for s in range(2):
                idx=8+4*s;S,E,W=j[idx-2:idx+1]
                w=(W-cam)@z
                u=target[left,:,s,:21];wt=weight[left,:,s,:21].copy()
                # Ignore patches which follow background under the moving or occluded wrist.
                have=d['status'][ind,s]>0
                if not have:continue
                extra=(h[s]-W)@z
                pred=both(w+extra)
                residual=u-pred
                wt*=np.exp(-np.minimum(20,(mag(residual)/9.)**2))
                support=wt[:,[0,1,5,9,13,17]]
                palm=residual[:,[0,1,5,9,13,17]]
                centre=np.sum(palm*support[:,:,None],axis=(0,1))/max(.05,support.sum())
                good=np.minimum(1,support.sum()/3.)
                delta=.80*good*centre
                if mag(delta)>.06:
                    dst=cam+(st.ray(pred[0,0]+delta)*mag(w))@z.T
                    el,wr=arm(S,E,W,dst,cam)
                    if mag(el-E)<.036 and mag(wr-W)<.025:
                        j[idx-1:idx+1]=el,wr
                        w=(wr-cam)@z
                # Fit one small SO(3) update, preserving all interpolated joint angles.
                mat=np.eye(3)
                if wt.sum()>4 and np.isfinite(u).all():
                    q=wt*np.tile([0.]+[.06,.14,.28,.9]*5,(2,1))
                    mat=align(extra,w,u,q,reg=24.,bound=.13)
                h[s]=extra@mat.T@z.T+j[idx]
                d['axes'][ind,s]=z@mat@z.T@d['axes'][ind,s]
                j[idx+1]=h[s,[5,9,13,17]].mean(0)
    d['flow_confidence']=val
    d['events_10hz']=d['events'].copy()
    d['events'][:,[0,2]]*=3
    d['is_tail']=np.arange(n*3)>3*(n-1)
def run():
    start=time.time()
    v=dict(np.load(P/'anchors.npz'));d=interp(v)
    update_flow(d,v)
    print('native',time.time()-start)
    anchors=d['is_anchor']
    assert np.array_equal(d['J'][anchors],v['J'])
    assert np.nanmax(mag(d['hands'][:,:,0]-d['J'][:,[8,12]]))<1e-7
    np.savez(P/'native-raw.npz',**d)
if __name__=='__main__':run()
