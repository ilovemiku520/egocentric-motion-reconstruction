"""Per-stance world anchors with robust calibrated stereo updates, contact release and two-link IK."""
from contact_base import *
import csv
events=legs['events']
def solve_steps(b):
    out=b.copy()
    stance=np.zeros((n,2));ground_target=np.full((n,2,2),np.nan)
    records=[]
    for side in [0,1]:
        h=14+4*side
        hip,k0,a0,toe0=b[:,h:h+4].transpose(1,0,2)
        orient=unit(plane(toe0-a0))
        # Fuse both calibrated rays where they hit the assumed toe plane.
        cue=legs['score'][:,:,side,1]
        rays=[]
        for eye in [0,1]:
            d=mat(R,ray(legs['uv'][:,eye,side,1],eye))
            start=cam+(R@base if eye else 0)
            rays.append(start+scale(d,(start[:,2]-.036)/np.maximum(.3,-d[:,2])))
        observed=np.stack(rays,axis=1)
        goal=toe0.copy(); fixed=orient.copy(); angle=np.zeros(n); entry=np.zeros(n)
        for k,e in enumerate(events):
            t,s,peak,imu,conf,tx,ty=e
            if s!=side:continue
            t=int(t)
            init=np.array([tx,ty,.036])
            if conf<.04:init=toe0[t].copy()
            a=init.copy();a[2]=.036
            after=events[k+1,0] if k<len(events)-1 else n+1
            prev=events[k-1,0] if k>0 else -1000
            end=min(t+6,int(after),n-1)
            entry[t:min(n,t+3)]=1.
            if k+2<len(events) and events[k+2,1]==side and 4<=after-t<=9 and 4<=events[k+2,0]-after<=9:
                # Late support rolls over a stationary toe. The heel reaches its high point near toe-off.
                t2=int(events[k+2,0])
                travel=mag(plane(hip[t2]-hip[t]))
                size=.49*sat((travel-.27)/.87)
                tau=(idx-after-.6)/np.where(idx<after+.6,1.42,1.23)
                angle=np.maximum(angle,size*np.exp(-.5*tau**2))
            # A short collection window excludes the late trailing ankle band.
            I=np.arange(t,min(t+5,end+1))
            obs=observed[I].reshape(-1,3)
            data_w=(cue[I]*[1.,.65]).reshape(-1)*np.repeat(np.linspace(1.3,.65,len(I)),2)
            for _ in range(4):
                w=data_w/(1+(mag(obs-a)/.037)**2)
                a=(scale(obs,w).sum(0)+init*.64)/(w.sum()+.64)
            a[2]=.036
            # Reduce the step correction for ambiguous evidence or large conflicts.
            conf=sat(.23*imu+.88*sat(conf*1.7)+.11*sat(w.sum()/2.5))
            if mag(init-toe0[t])>.18:conf*=.35
            # Foot orientation changes slowly while toes support body weight.
            hd=unit(np.mean(orient[I],0))
            line=np.arange(t,end+1)
            track=a[None]-toe0[line]
            distance=mag(plane(track))
            rolloff=np.clip((idx-t+2.5)/2.5,0,1)*np.clip((end+2.6-idx)/2.6,0,1)
            c0=conf*(rolloff**2)*(3-2*rolloff)
            # A fast turn or a missed event must be able to break a contact.
            c0*=1/(1+(mag(plane(a-toe0))/.173)**6)
            c0[t:end+1]*=np.clip(1-np.maximum(0,line-t-3)*.035,.82,1)
            c0[:max(0,t-2)]=0;c0[min(n,end+3):]=0
            update=c0>stance[:,side]
            stance[update,side]=c0[update]
            goal[update]=a
            fixed[update]=hd
            ground_target[t:end+1,side]=a[:2]
            records.append([t,'LR'[side],end,round(conf,4),*a[:2],float(w.sum()),int((w>.13).sum())])
        alpha=stance[:,side]
        footdir=unit(mix(orient,fixed,alpha*.93))
        # Gradual engagement and release. Preserve the network's flight shape.
        correction=clipstep(plane(goal-toe0),.15)
        delta=scale(correction,alpha)
        delta=mix(sm(delta,.70),delta,alpha**2)
        toe=toe0+delta
        toe[:,2]=.036+(toe0[:,2]-.036)*(1-alpha)
        # Penalize sudden release and keep the initial evidence stronger than in-flight estimates.
        cost=1+alpha*(2.5+entry*16)
        toe[:,:2]=temporal(toe[:,:2],cost,np.zeros(n-1),.92)
        base_drop=.046-.026*sat((toe[:,2]-.036)/.13)
        dist=.159*np.cos(angle)-base_drop*np.sin(angle)
        ankle=toe-scale(footdir,dist)
        ankle[:,2]=toe[:,2]+base_drop*np.cos(angle)+.159*np.sin(angle)
        sn=side*2-1
        # A foot in front of its peer can be close to or across the projected midline.
        peer=b[:,20-4*side]
        gap=np.abs(dot(ankle-peer,fw))
        halfspace=np.maximum(-.164,sn*dot(peer-hip,rt)+.108-.145*sat((gap-.045)/.22))
        # Keep the original limit only if no visual stance was obtained.
        bound=-.046+sat(1.7*alpha)*(np.minimum(-.046,halfspace)+.046)
        ankle+=scale(rt,sn*np.maximum(0,bound-sn*dot(ankle-hip,rt)))
        # Bounded heel rise if the desired ankle lies just beyond reach, then clamp the residual.
        d=plane(ankle-hip)
        zmin=hip[:,2]-np.sqrt(np.maximum(0,.892**2-mag(d)**2))
        ankle[:,2]+=np.clip(zmin-ankle[:,2],0,.012)*alpha
        radius=np.sqrt(np.maximum(0,.892**2-(hip[:,2]-ankle[:,2])**2))
        ankle[:,:2]=hip[:,:2]+clipstep(d,radius)[:,:2]
        toe[:,:2]=ankle[:,:2]+scale(footdir,dist)[:,:2]
        axis=unit(ankle-hip);length=mag(ankle-hip)
        along=(.45**2-.445**2+length**2)/(2*length)
        mid=hip+scale(axis,along)
        radius=np.sqrt(np.maximum(0,.45**2-along**2))
        oldaxis=unit(a0-hip)
        pole=k0-hip-scale(oldaxis,dot(k0-hip,oldaxis))
        bend=unit(pole-scale(axis,dot(pole,axis)))
        knee=mid+scale(bend,radius)
        out[:,h+1]=knee;out[:,h+2]=ankle;out[:,h+3]=toe
    records.sort()
    with (P/'anchors.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['frame','side','support_end','strength','toe_x','toe_y','effective_support','rays_in_cluster'])
        wr.writerows(records)
    return out,stance
if __name__=='__main__':
    z=np.zeros(n,bool)
    assert np.max(np.abs(baseline(z)-j))<1e-6
    from stationary import fill
    fill(legs,v)
    ctrl,params=fit(z)
    body,stance=solve_steps(ctrl)
    assert np.isfinite(body).all() and np.array_equal(body[:,:14],j[:,:14])
    for h in [14,18]:
        assert np.max(abs(mag(body[:,h]-body[:,h+1])-.45))<1e-5
        assert np.max(abs(mag(body[:,h+1]-body[:,h+2])-.445))<1e-5
        assert np.min(body[:,h+3,2])>.03
    np.savez_compressed(P/'pose-body.npz',**{**v,'J':body,'prior_weights':params,'stance':stance,'events':events})
    np.savetxt(P/'joints-body.csv',np.column_stack([v['index'],v['ts_sec'],v['sensor_sec'],body.reshape(n,-1)]),delimiter=',',fmt='%.6f',comments='',header='frame,video_sec,sensor_sec,'+','.join(k+'_'+d for k in v['names'] for d in 'xyz'))
