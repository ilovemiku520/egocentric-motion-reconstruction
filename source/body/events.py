"""Infer stance starts and side using head acceleration and stereo evidence. No hand phase table."""
from observe import *
import csv
from scipy.ndimage import maximum_filter1d
p=dict(np.load(P/'points.npz'))
xy=p['xy'];ur=p['ur'];world=p['ground'];lat=p['lateral'];fore=p['fore'];support=p['support']
low=sat(sm((1.68-H)/.75,1.1))
crouch=sat((1.42-H)/.55)
def phase_inputs():
    data=[]
    with open(P/'imu/events.csv') as stream:
        for row in csv.DictReader(stream):
            t=float(row['frame']); q=float(row['confidence']); side=row['side']
            k=int(round(t))
            if q<.46 and (speed[k]<.41 or H[k]<1.39):continue
            if H[k]<1.30 and speed[k]<.40:continue
            data.append((t,q,side))
    return data
def locate(t,side):
    # A distal patch that decelerates on the ground at an IMU event is better evidence than a single dark patch.
    center=int(np.rint(t-.62)); k=center
    ids=np.arange(max(0,k-2),min(n,k+5))
    pts=world[ids].reshape(-1,3); ti=np.repeat(ids,8)
    off=pts-cen[k];l=off@rt[k];f=off@fw[k]
    dt=ti-t
    quality=p['quality'][ids].reshape(-1)
    alpha=(.18+.82*sat(speed[k]/.85))
    lateral_width=.13+.073*(1-alpha)
    sgn=2*side-1
    expected=.122+.234*speed[k]
    position=np.exp(-.5*((l-sgn*.106)/lateral_width)**2-.5*((f-expected)/.185)**2)
    good=(quality>.13)&(abs(l)<.43)&(abs(f-expected)<.37)
    if not good.any():return np.zeros(3),0.,0.,center
    consistency=np.exp(-.5*(mag(pts[:,None]-pts[None])/.043)**2)*(ti[:,None]!=ti[None])
    interest=quality*good*np.exp(-.5*((dt-.10)/2.)**2)
    pair=consistency@interest
    score=position*interest**.72*(.29+np.minimum(1.6,pair))
    winner=score.argmax()
    probs=interest*np.exp(-.5*(mag(pts-pts[winner])/.045)**2)
    if probs.sum()<1e-6:return np.zeros(3),0.,0.,center
    center_pt=np.average(pts,axis=0,weights=probs)
    # First point in the ground cluster, limited by the head impact neighborhood.
    near=(mag(pts-center_pt)<.054)&(quality>.20)&(dt>=-1.95)
    first=np.min(ti[near]) if near.any() else center
    frame=int(np.rint(np.clip(.55*(t-.6)+.45*first,t-1.24,t+.28)))
    return center_pt,score[winner],float(pair[winner]),frame
def infer():
    peaks=phase_inputs()
    # If the head advances through an isolated missed peak, test a visually supported intermediate placement.
    extras=[]
    for a,b in zip(peaks,peaks[1:]):
        if 10.7<b[0]-a[0]<15.8:
            mid=(a[0]+b[0])/2
            if speed[round(mid)]>.4 and max(locate(mid,s)[1] for s in [0,1])>.25:extras.append((mid,.38,''))
    peaks=sorted(peaks+extras)
    candidates=[]; pairs=[]; unaries=[]
    for t,q,side in peaks:
        L,Rp=locate(t,0),locate(t,1)
        if q<.51 and max(L[1],Rp[1])<.175:continue
        # Lateral head sway votes only when the inertial classifier supplied a side.
        val=np.log(.11+np.asarray([L[1],Rp[1]]))
        if side:val[int(side=='R')]+=1.28*q+.2
        candidates.append((t,q,side));pairs.append((L,Rp));unaries.append(val)
    cost=np.array(unaries); paths=np.zeros_like(cost,dtype=int)
    for i in range(1,len(cost)):
        gap=candidates[i][0]-candidates[i-1][0]
        alt=3.15*sat((10.7-gap)/2.1)*sat((gap-3.3)/1.9)
        choices=cost[i-1,:,None]-alt*np.eye(2)
        paths[i]=np.argmax(choices,axis=0);cost[i]+=np.max(choices,axis=0)
    labels=[np.argmax(cost[-1])]
    for i in range(len(cost)-1,0,-1):labels.append(paths[i,labels[-1]])
    result=[]
    for (t,q,side),pair,s in zip(candidates,pairs,reversed(labels)):
        anchor,val,votes,k=pair[s]
        if q<.59 and val<.067 and not side:continue
        weight=sat(val/1.00)*(.30+.70*sat(votes/.85))
        result.append([k,int(s),round(t,4),q,weight,*anchor[:2]])
    return np.array(result)
def phase(events):
    gait=np.zeros((n,2));swing=np.zeros_like(gait)
    for i,e in enumerate(events):
        k,s=map(int,e[:2]);start=events[i-1] if i else None
        paired=start is not None and k-start[0]<11 and start[1]!=s
        a=int(start[0]) if paired else k-6
        amp=np.clip(speed[k]/.56,.43,1.)
        t=np.arange(a,k+1); z=(t-a)/(k-a)
        # The foot remains on the ground briefly during double support.
        lift=sat((z-.12)/.88)
        sign=(1-2*s)
        previous=gait[a,0] if paired else 0
        gait[t,0]=previous+(sign*amp-previous)*.5*(1-np.cos(np.pi*z))
        swing[t,s]=amp*np.maximum(0,np.sin(lift*np.pi))**1.55
        if i+1==len(events) or events[i+1,0]-k>=11 or events[i+1,1]==s:
            tail=np.arange(k,min(n,k+6))
            gait[tail,0]=sign*amp*.5*(1+np.cos(np.pi*(tail-k)/6))
    gait[:,1]=-gait[:,0]
    return gait,swing
def select(events,gait,swing):
    uv=p['uv'].copy();score=p['score'].copy()
    # Rank candidate rays by agreement with the anticipated phase, side and stance point.
    stepper=np.zeros((n,2,8))
    for k,s,t,q,w,x,y in events:
        k=int(k);s=int(s)
        ids=np.arange(k-1,min(n,k+6))
        delta=mag(world[ids,:,:2]-[x,y])
        stepper[ids,s]=np.maximum(stepper[ids,s],np.exp(-.5*(delta/.081)**2)*sat(w*3))
    walk=maximum_filter1d(abs(gait[:,0]),size=9)
    for i in T:
        options=[]
        for s in [0,1]:
            sn=2*s-1
            width=.117+.05*low[i]
            side=sn*(.152+.11*low[i]-.054*walk[i])
            f=.135+.085*low[i]+gait[i,s]*np.clip(speed[i]*.26,.11,.28)
            prior=np.exp(-.5*((lat[i]-side)/width)**2-.5*((fore[i]-f)/(.166+.06*low[i]))**2)
            val=support[i]*(.10+.90*prior+1.65*stepper[i,s])
            for m in np.flatnonzero(val>.118):options.append((val[m],s,m))
        used=set()
        for a,s,k in sorted(options,reverse=True):
            if k in used or score[i,0,s,1]>0:continue
            if score[i,0,1-s,1]>0 and (2*s-1)*(xy[i,k,0]-uv[i,0,1-s,1,0])<17:continue
            used.add(k)
            uv[i,:,s,1]=[xy[i,k],ur[i,k]]
            score[i,:,s,1]=np.clip(.55*support[i,k]+.62*a,.045,.98)*np.array([1,.90])
    for s in (0,1):
        ids=np.flatnonzero(score[:,0,s,1])
        for i in ids:
            neighbors=ids[(abs(ids-i)<=3)&(ids!=i)]
            if not np.any(mag(uv[neighbors,0,s,1]-uv[i,0,s,1])<13+16*abs(neighbors-i)) and score[i,0,s,1]<.74:
                score[i,:,s,1]=0;uv[i,:,s,1]=0
    return uv,score
if __name__=='__main__':
    from extend import complete
    events=complete(infer(),world,support,xy,H,cen,speed)
    gait,swing=phase(events)
    uv,score=select(events,gait,swing)
    with open(P/'landings.csv','w',newline='') as out:
        w=csv.writer(out);w.writerow(['frame','side','imu_peak','imu_conf','anchor_conf','toe_x','toe_y'])
        for k,s,t,q,r,x,y in events:w.writerow([int(k),'LR'[int(s)],t if t>=0 else '',q,round(r,5),round(x,6),round(y,6)])
    print('placements',len(events),'visual support',sum(events[:,4]>.15),'toe cues',np.sum(score[:,0,:,1]>0,axis=0))
    print(' '.join(f"{int(k)}{'LR'[int(s)]}{'*' if r<.2 else ''}" for k,s,t,q,r,x,y in events))
    np.savez_compressed(P/'legs-auto.npz',uv=uv,score=score,gait=gait,swing=swing,crouch=crouch,events=events)
