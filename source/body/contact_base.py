"""Adapt sparse head/hand prior to the initial fit with visual cues, ground, contact and leg lengths."""
import sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import solve_new as old
from stereo import np,mag,unit,dot,project,ray,base,Rotation
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d as gauss
from solve_new import sm,sat,scale,mat
v=dict(np.load('body/temporal.npz')); legs=dict(np.load('body/legs-auto.npz'))
seed_motion=dict(np.load('body/base.npz'));j=v['J'];n=len(j); idx=np.arange(n)
rp=np.load(P/'motion-prior.npz')['directions']
rt=np.column_stack((np.cos(v['yaw']),np.sin(v['yaw']),np.zeros(n)))
up=np.tile([0.,0.,1.],(n,1)); fw=np.cross(up,rt)
R,cam=v['R'],v['cam']
old.p=seed_motion['raw_cam']
low=sat(sm((1.68-old.plane())/.75,1.1)); c=sat(legs['crouch']*.40+low*.68)*sat(low*2)
D=diags([-1.,1.],[0,1],shape=(n-1,n)).tocsr()
DD=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
def baseline(mask):
    # Repeat the initial leg fit so that the stationary cue update keeps the same kinematic constraints.
    a=old
    a.legs={**legs,'score':legs['score'].copy()};a.legs['score'][mask]=0
    a.J=seed_motion['J'].copy(); a.quality=seed_motion['score'].copy()
    a.R=seed_motion['R'];a.cam=seed_motion['cam'];a.crouch=c;a.low=low;a.up=up
    yaw=seed_motion['yaw'];a.rt=np.column_stack([np.cos(yaw),np.sin(yaw),np.zeros(n)])
    a.fw=np.cross(up,a.rt);center=a.cam+a.R[:,:,0]*.03-.285*np.cross(up,a.hnorm(a.R[:,:,0]))
    a.speed=mag(np.gradient(sm(center,2.3),axis=0)[:,:2])*10
    a.leg_fit(0);a.leg_fit(1)
    body=j.copy()
    body[:,14:]=(a.J[:,14:]-a.cam[:,None])@(R@a.R.transpose(0,2,1)).transpose(0,2,1)+cam[:,None]
    return body
def temporal(x,w,plant,reg=2.8):
    # First differences lock the foot during estimated support. Second differences span lift-off and landing.
    a=diags(w)+D.T@diags(plant)@D+reg*(DD.T@DD)
    return spsolve(a.tocsc(),scale(x,w))
def clipstep(x,limit):
    return scale(x,np.minimum(1,np.asarray(limit)/np.maximum(1e-8,mag(x))))
def plane(x):return x*[1.,1.,0.]
def mix(x,y,w):return x+scale(y-x,w)
def fit(mask,use_prior=True):
    body=baseline(mask)
    cue=legs['score'].copy();cue[mask]=0
    old.cam,old.R=cam,R
    result=j.copy();debug=[]
    for side in [0,1]:
        h=14+side*4; hip=j[:,h]; a0=body[:,h+2]; k0=body[:,h+1]
        foot=body[:,h+3]
        sgn=2*side-1; sw=sm(legs['swing'][:,side],.68)
        conf=cue[:,0,side,1]; missing=1-sat(sm(conf,1.15)*1.45)
        # Estimate the local ankle vector. The 40-sample causal history tends to lag quick foot exchanges.
        heading=unit(plane(foot-a0))
        pred=rp[:,:,side]
        A=.45*pred[:,:,0]+.445*pred[:,:,1]
        delta=mag(A-np.median(A,0)).mean(0)
        d=unit(sm(np.median(pred,0),.83))
        agree=1/(1+(delta/.145)**2)*int(use_prior)
        walk=sat(sm(np.abs(legs['gait'][:,side])+sw,1.5)*1.7)
        advance=sat(walk)*.83
        def ahead(x):return mix(x,x[np.minimum(idx+1,n-1)],advance)
        upper,lower,footdir=(unit(ahead(a)) for a in d.transpose(1,0,2))
        shift=plane(.45*upper+.445*lower)
        # Keep the measured stride and posture when the tracking inputs are ambiguous.
        learned=clipstep(shift-plane(a0-hip),.155)
        prior_w=agree*(.26+.60*missing)*(.95-.22*walk)
        target=a0+scale(learned,prior_w)
        # Lift from the neural shank, bounded by approximate swing windows.
        lift=sat((1+(.45*upper[:,2]+.445*lower[:,2])/.895)*6)
        lift=sw*(.106+agree*(.105*lift-.064))
        z=.082+lift
        # Separate foot yaw from body yaw. Do not extrapolate large roll/pitch from wrist rotations.
        orient=mix(heading,unit(plane(footdir)),.56*agree)
        # Contact weighting softens when turning or taking an unmarked step.
        speed=mag(plane(np.diff(sm(hip,1.35),axis=0)))*10
        turn=np.abs(np.diff(sm(v['yaw'],1.3)))*10
        swing_edge=np.maximum(sw[:-1],sw[1:])
        support=np.exp(-(swing_edge/.14)**2)
        plant=support*(68+130*np.exp(-np.square(speed/.26)))/(1+1.4*turn**2)
        orient=unit(temporal(orient,np.ones(n),plant*.23,5))
        toevec=.159*orient-scale(up,.046-.026*sw)
        # World ankle targets from both calibrated eye rays, downweighted where observations conflict.
        numerator=target.copy();w=np.ones(n)
        for eye in (0,1):
            ray_w=mat(R,ray(legs['uv'][:,eye,side,1],eye))
            origin=cam+(R@base if eye else 0)
            measured=origin+scale(ray_w,(origin[:,2]-z-toevec[:,2])/np.maximum(.25,-ray_w[:,2]))-toevec
            residual=mag(plane(measured-target))
            confidence=cue[:,eye,side,1]*(6.3 if eye==0 else 3.1)
            alpha=confidence/(1+(residual/.215)**4)
            numerator+=scale(measured,alpha);w+=alpha
        xy=temporal(numerator/w[:,None],w,plant,3.2)
        # Limit medial crossover and project to the reach disk above the floor.
        dist=sgn*dot(xy-hip,rt)
        xy+=scale(rt,sgn*np.maximum(0,-.043-dist))
        horizontal=np.sqrt(np.maximum(0,.892**2-(hip[:,2]-z)**2))
        ankle=hip+clipstep(plane(xy-hip),horizontal)
        ankle[:,2]=z
        axis=unit(ankle-hip);length=mag(ankle-hip)
        along=(.45**2-.445**2+length**2)/(2*length)
        center=hip+scale(axis,along)
        radius=np.sqrt(np.maximum(0,.45**2-along**2))
        def ortho(x):return unit(x-scale(axis,dot(x,axis)))
        default=ortho(fw+scale(rt,sgn*(.07+.36*c)))
        # The direction from the shank towards the thigh in the learned pose determines the bend plane.
        arc=upper-lower
        limb=ortho(arc)
        trust=agree*sat((mag(arc)-.07)/.43)*sat((dot(default,limb)-.12)/.58)
        bias=scale(rt,np.clip(dot(limb,rt)-dot(default,rt),-.55,.55))
        pole=ortho(sm(default+scale(bias,.86*trust),1.06))
        knee=old.refine(center,pole,axis,radius,legs['uv'][:,:,side,0],cue[:,:,side,0]*2,.45,22.)
        result[:,h+1]=knee;result[:,h+2]=ankle;result[:,h+3]=ankle+toevec
        debug.append(np.stack([prior_w,trust,sw,conf,delta],1))
    assert np.isfinite(result).all()
    return result,np.stack(debug,1)
