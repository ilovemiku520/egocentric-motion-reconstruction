"""Choose arm depth and elbow branch jointly through each partial visibility interval."""
from edge import *
from scipy.spatial.distance import cdist
def smoothpath(d,targets,strength):
    influence=np.zeros_like(strength)
    for side in (0,1):
        idx=np.flatnonzero((strength[:,side]>0)&(d['status'][:,side]==0))
        for segment in np.split(idx,np.where(np.diff(idx)!=1)[0]+1):
            if not len(segment):continue
            k=8+4*side; choices=[];basis=[];total=None;paths=[]
            for i in np.r_[max(0,segment[0]-1),segment,min(len(strength)-1,segment[-1]+1)]:
                S,E,W,M=d['J'][i,k-2:k+2].copy()
                cam=d['cam'][i];z=d['R'][i]
                alpha=strength[i,side];g=targets[i,side]
                rows=[np.stack((E,W,M))];prices=[alpha**2*1900];gains=[0.]
                if i>=segment[0] and i<=segment[-1]:
                    for dep in [0.,.035,.07,.11,-.05,-.105]:
                        goal=g+unit(g-cam)*dep
                        el,wr=arm(S,E,W,W+alpha*(goal-W),cam)
                        new=(M-W)@parallel(W-E,wr-el).T
                        axis=unit(wr-S)
                        for swivel in (0.,.42,-.42):
                            ee=S+Rot.from_rotvec(axis*swivel).apply(el-S)
                            d['J'][i,k-1:k+2]=[ee,wr,wr+new]
                            if not guard(d,[i]):
                                rows.append(d['J'][i,k-1:k+2].copy());gains.append(alpha)
                                prices.append((dep/.046)**2+8*swivel**2)
                                break
                    d['J'][i,k-1:k+2]=rows[0]
                rows=np.array(rows)
                state=rows.reshape(len(rows),-1)
                if total is None:total=np.array(prices)
                else:
                    trans=cdist(prev,state,'sqeuclidean')/.016**2
                    combined=total[:,None]+trans
                    paths.append(combined.argmin(0));total=combined.min(0)+np.array(prices)
                choices.append((i,rows,gains));prev=state
            selected=[int(total.argmin())]
            for bp in paths[::-1]:selected.append(int(bp[selected[-1]]))
            for a,(i,rows,gains) in zip(selected[::-1],choices):
                if not gains[a]:continue
                d['J'][i,k-1:k+2]=rows[a];influence[i,side]=gains[a]
                d['wrist_method'][i,side]=4
    d['edge_weight']=influence
    return d
if __name__=='__main__':
    d=dict(np.load(P/'pose-tracking.npz'));observations=np.load(P/'edge-raw.npy')
    d=smoothpath(d,*chained(d,observations))
    for side in (0,1):
        active=d['edge_weight'][:,side]>0
        if not active.any():continue
        delta=mag(np.diff(d['J'][:,8+4*side],axis=0))
        print('wrist step',np.percentile(delta[active[1:]|active[:-1]],[50,95,100]))
    np.savez_compressed(P/'pose-tracking-path.npz',**d)
