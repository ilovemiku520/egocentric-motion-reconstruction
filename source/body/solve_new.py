"""Sequence-specific full-body fitting. No 3D labels or person measurements are assumed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from stereo import *
from scipy.ndimage import maximum_filter1d
import json
N=1503
T=np.arange(N)
def sm(a,s=1.25):return smooth(a,s,axis=0,mode='nearest')
def sat(p):return np.clip(p,0.,1.)
def scale(x,y):return x*np.asarray(y)[...,None]
def mat(A,x):return np.einsum('tij,tj->ti',A,x)
def hnorm(x):return unit(x*[1.,1.,0])
def nearfill(x,w,window=1.1,prior=None,reg=.0005):
    a=sm(w,window)
    return (sm(scale(x,w),window)+reg*(prior if prior is not None else 0))/(a[:,None]+reg)
def plane():
    # Ground mode near inertially aligned camera translation; exclude nearer tabletops.
    f=np.load('floor.npz')
    H=f['h']; votes=f['d']
    expected=p[::3,2]+1.69
    prior=np.exp(-.5*((H[None]-expected[:,None])/.12)**2)
    support=votes*prior
    height=H[np.argmax(support,axis=1)]
    wt=np.minimum(support.max(axis=1)/7,1)
    corr=sm((height-expected)*wt,6)/(sm(wt,6)+.09)
    floor=1.69+p[:,2]+np.interp(T,T[::3],corr)
    return sm(floor,.8)
def refine(mid,pole,direction,width,obs,w,lim,px):
    # Search only the feasible bend circle and keep a strong temporal prior.
    angles=np.linspace(-lim,lim,35)
    tangent=np.cross(direction,pole)
    guess=mid[:,None]+width[:,None,None]*(pole[:,None]*np.cos(angles)[None,:,None]+tangent[:,None]*np.sin(angles)[None,:,None])
    local=(guess-cam[:,None])@R
    err=(angles/lim)**2
    for eye in range(2):
        residual=mag(project(local,eye)-obs[:,eye,None])
        err=err+np.sqrt(1+(residual/px)**2)*w[:,eye,None]
    rel=np.argmin(sm(err,.85),axis=1)
    angle=sm(angles[rel],.88)
    return mid+scale(scale(pole,np.cos(angle))+scale(tangent,np.sin(angle)),width)
def arm_fit(side):
    side_sign=2*side-1
    S=J[:,6+side*4]
    # The two cameras observe sleeve endpoints and wrist proxies independently.
    def obs(k):
        depth=a['depth'][:,side,k];depw=a['w'][:,side,k]
        weight=a['scores'][:,:,side,k]
        wl,wr=weight.T
        pl=ray(a['uv'][:,0,side,k])
        pr=ray(a['uv'][:,1,side,k],1)
        nominal=.615 if k==0 else .74
        d=np.where((depth>.26)&(depth<.97),depth,nominal)
        d=d*sat(sm(depw,2)*4)+nominal*(1-sat(sm(depw,2)*4))
        xyz=scale(pl,d)
        xyz2=base+scale(pr,mag(xyz-base))
        xyz=(scale(xyz,wl)+scale(xyz2,wr))/np.maximum(.0001,(wl+wr)[:,None])
        v=mat(R,xyz)
        wt=np.maximum(wl,wr)*(.25+.75*sat(sm(depw,.9)*2))
        rel=v+cam-S
        # Reject anatomically implausible positions without moving an outlier to the edge.
        wt*=np.exp(-(np.maximum(0,mag(rel)-(.405 if k==0 else .694))/.108)**2)
        wt*=np.where((side_sign*dot(rel,rt)<-.385),.15,1)
        # Smooth in shoulder coordinates rather than global space.
        local=np.column_stack([side_sign*dot(rel,rt),dot(rel,fw),rel[:,2]])
        for _ in range(2):
            pred=nearfill(local,wt,1.3)
            wt*=np.exp(-np.square(np.maximum(0,mag(local-pred)-.065)/.157))
        return local,wt
    el,we=obs(0); wr,ww=obs(1)
    # Fit a small recording-specific ridge model for wrist offsets from partially visible elbow and gait.
    # Low-confidence gaps converge to a relaxed arm rather than extrapolating the last detection forever.
    g=legs['gait'][:,side]
    neutral=np.column_stack([.060+g*0,.052-.177*g,-.561+.035*g*g])
    default_el=np.column_stack([.061+g*0,-.041-.106*g,-.285+.02*g*g])
    ef=nearfill(el,we,1.1,default_el,.028)
    q=np.column_stack([np.ones(N),g,low,moves,ef*5,np.sin(bend),dot(heading,fw)])
    train=ww*sat(sm(we,1.0)*3)
    co=np.linalg.solve((q.T*train)@q+np.eye(q.shape[1])*2.4,(q.T*train)@wr)
    trust=sat(sm(we,1.35)*2)*.85
    pred=neutral+scale(q@co-neutral,trust)
    fallback=nearfill(wr,ww,4.2,pred,.175)
    prior=pred+.72*(fallback-pred)
    end=nearfill(wr,ww,1.04,prior,.03)
    def world(v):return scale(rt,side_sign*v[:,0])+scale(fw,v[:,1])+scale(up,v[:,2])
    UL,FL=.316,.267
    # The forearm often occludes its sleeve. Use a continuous pole prior for these intervals.
    w=world(end)
    wd=unit(w)
    length=np.clip(mag(w),.147,UL+FL-.003)
    wp=scale(wd,length)
    pole=side_sign*.45*rt-.8*fw-.65*up
    e=world(ef)
    hint=e-scale(wd,dot(wd,e))
    pole=unit(pole-scale(wd,dot(wd,pole)))
    h=sat(sm(we,1)*1.9)*sat(mag(hint)/.085)
    axis=unit(sm(scale(unit(hint),.75*h)+scale(pole,1-.75*h),1.12))
    axis=unit(axis-scale(wd,dot(axis,wd)))
    t=(UL*UL-FL*FL+length*length)/(2*length)
    offset=np.sqrt(np.maximum(0,UL**2-t*t))
    E=refine(S+scale(wd,t),axis,wd,offset,a['uv'][:,:,side,0],a['scores'][:,:,side,0],.82,15.)
    W=S+wp
    handdir=unit(.80*unit(W-E)+.23*fw-.06*up)
    j=7+4*side
    J[:,j]=E;J[:,j+1]=W;J[:,j+2]=W+handdir*.119
    quality[:,j]=sat(we);quality[:,j+1]=sat(ww)
    return co
def leg_fit(side):
    sn=side*2-1
    hip=J[:,14+4*side]
    gait=legs['gait'][:,side]
    swing=sm(legs['swing'][:,side],.68)
    s=legs['score'][:,0,side,1]
    d=mat(R,ray(legs['uv'][:,0,side,1]))
    footdir=unit(fw+scale(rt,sn*(.09+.31*crouch)))
    # Toe-ground intersection. During swing, raise the toe rather than forcing it to the floor.
    toe_z=.038+.105*swing
    measured=cam+scale(d,(cam[:,2]-toe_z)/np.maximum(.23,-d[:,2]))
    vec=measured-hip-.146*footdir
    travel=np.clip(speed*.27,.105,.295)
    lateral=sn*(.018+.13*crouch)
    fore=.008+travel*gait+.118*crouch-.02*low
    offset=scale(rt,lateral)+scale(fw,fore)
    delta=vec*[1.,1.,0.]-offset
    weight=s*np.exp(-np.maximum(0,mag(delta)-.10)**2/.027)
    correction=nearfill(delta,weight,1.08,reg=.099)
    tar=hip+offset+.85*correction
    tar[:,2]=.082+.106*swing
    # A stance foot stays more stable in the world frame than in the camera frame.
    stance=sat(1-2.4*swing)
    anch=nearfill(tar,stance,1.5,tar,.02)
    tar=sm(tar+scale(anch-tar,.78*stance),.68)
    tar[:,2]=.082+.106*swing
    vec=tar-hip
    norm=mag(vec)
    long=norm>.891
    ds=np.minimum(.891,norm)
    An=hip+scale(unit(vec),ds)
    direction=unit(An-hip)
    pole=fw+scale(rt,sn*(.07+.36*crouch))
    pole=unit(pole-scale(direction,dot(direction,pole)))
    length=mag(An-hip)
    dist=(.45**2-.445**2+length**2)/(2*length)
    knee=refine(hip+scale(direction,dist),pole,direction,np.sqrt(np.maximum(0,.45**2-dist**2)),legs['uv'][:,:,side,0],legs['score'][:,:,side,0]*2,.45,22.)
    toe=An+footdir*.159-scale(up,.046-.026*swing)
    j=15+side*4
    J[:,j]=knee;J[:,j+1]=An;J[:,j+2]=toe
    quality[:,j+2]=weight
    quality[:,j]=legs['score'][:,0,side,0]
    return int(long.sum())
if __name__=='__main__':
    m=np.load('motion/motion.npz')
    p=m['p']; R=m['R']
    legs=np.load('body/legs-auto.npz')
    a=np.load('observations.npz')
    cam=sm(p,.53);cam[:,2]=plane()
    yh=np.unwrap(np.arctan2(R[:,1,0],R[:,0,0]))
    # Body heading responds more slowly than the head, with a capped twist.
    yaw=sm(yh,3.45)
    yaw=yh+np.clip(yaw-yh,-.47,.47)
    rt=np.column_stack((np.cos(yaw),np.sin(yaw),np.zeros(N)))
    up=np.zeros_like(rt);up[:,2]=1
    fw=np.cross(up,rt)
    heading=np.cross(up,hnorm(R[:,:,0]))
    center=cam+R[:,:,0]*.03-.285*heading
    speed=mag(np.gradient(sm(center,2.3),axis=0)[:,:2])*10
    moves=sat(speed/.70)
    h=cam[:,2]
    # Height correction at standing limit, measured descent retained for reaching and squats.
    low=sat(sm((1.68-h)/.75,1.1))
    crouch=sat((legs['crouch']*.40+low*.68))*sat(low*2)
    down=np.arcsin(np.clip(R[:,2,1],-1.,1.))
    bend=sm(np.clip(.088+.51*low+.46*np.maximum(down+.284,0)+.33*np.sin(low*3.14),.034,.98),1.3)
    axis=scale(up,np.cos(bend))+scale(fw,np.sin(bend))
    chest=center-scale(fw,.026+.036*low)
    drop=.272-.045*low+.050*down
    chest[:,2]=h-drop
    hip=chest-.534*axis
    # Limit vertical drift when the head is upright; the relaxed knee stays slightly flexed.
    maxz=.957-.030*moves-.024*np.abs(legs['gait'][:,0])
    # Use an upright hip-height constraint when the camera is near standing height.
    stand=sat((h-1.48)/.16)
    tall=(.947-.026*moves-.021*np.abs(legs['gait'][:,0]))
    delta=sm(np.maximum(0,tall-hip[:,2])*stand,1.1)
    hip[:,2]=np.clip(hip[:,2]+delta,.282,maxz)
    cam[:,2]+=delta
    chest=hip+.534*axis
    # Small roll from the gravity-aligned head. Maintain the shoulder span.
    side=unit(rt+scale(up,sm(R[:,2,0],1.5)*.34))
    hipline=unit(rt+scale(up,(legs['gait'][:,1]-legs['gait'][:,0])*.035))
    J=np.zeros((N,22,3)); quality=np.zeros((N,22))
    J[:,0]=hip;J[:,1]=hip+.268*axis-.022*fw;J[:,2]=chest
    J[:,3]=chest+.070*axis
    tilt=sm(np.clip(down+.53,-.18,.95),.85)
    ahead=scale(heading,np.cos(tilt))-scale(up,np.sin(tilt))
    J[:,4]=J[:,3]+scale(up,.147-.047*np.sin(tilt))+.055*heading
    J[:,5]=J[:,4]+.113*ahead
    J[:,6]=chest-.191*side;J[:,10]=chest+.191*side
    J[:,14]=hip-.098*hipline;J[:,18]=hip+.098*hipline
    co=np.stack([arm_fit(i) for i in (0,1)])
    print('leg reach cap',leg_fit(0),leg_fit(1))
    names='pelvis spine chest neck head nose l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split()
    assert np.isfinite(J).all()
    np.savez_compressed('body/base.npz',J=J,yaw=yaw,ts_sec=T/10,sensor_sec=m['ts_sec'],index=T*3,score=quality,cam=cam,R=R,raw_cam=m['p'],names=names,imu_support=m['pair_inliers'],regression=co)
    print('hip,head height',np.percentile(J[:,[0,4],2],[0,5,50,95,100],axis=0))
