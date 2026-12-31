"""Find a small wrist orientation correction, preserving rigid hand anatomy and wrist positions."""
import sys,os,math,csv,argparse
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'landmarks/diagnosis'))
import surfaces as sf
def unit(x):return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def solve(data):
    j=data['J'];h=data['hands'].copy()
    fore=unit(j[:,[8,12]]-j[:,[7,11]])
    up=unit(np.nan_to_num(h[:,:,[5,9,13,17]].mean(2)-h[:,:,0]))
    axis=unit(np.cross(up,fore))
    ang=np.arccos((up*fore).sum(-1).clip(-1,1))
    original=(sf.J,sf.H,sf.yaw);sf.J=j;sf.H=h;sf.yaw=data['yaw']
    delta=np.zeros_like(ang)
    for i in range(len(h)):
        active=(data['status'][i]>0)&(ang[i]>.16)
        if not active.any():continue
        parts=sf.get(i,5)
        for a in np.flatnonzero(active):
            side='LR'[a]
            base={k:p for k,p in parts.items() if k in (side+'.forearm',side+'.band')}
            palm={k:p for k,p in parts.items() if k.startswith(side+'.') and sf.classify(k)[1] in ['palm','finger']}
            hand=h[i,a,0]
            def hit(rad):
                rot=Rotation.from_rotvec(axis[i,a]*rad).as_matrix()
                vol={**base,**{k:((v-hand)@rot.T+hand,t) for k,(v,t) in palm.items()}}
                # Check only the forearm/hand boundary between the specified groups.
                for k,(v,t) in base.items():
                    low,high=v.min(0),v.max(0)
                    vb=sf.bounds(v,t)
                    for k2 in palm:
                        vv,tt=vol[k2]
                        if (vv.min(0)>high).any() or (vv.max(0)<low).any():continue
                        if sf.scan(v,t,*vb,vv,tt,*sf.bounds(vv,tt))[0]>=0:return True
                return False
            if not hit(0.):continue
            # Find the nearest safe arc. Test both at the chosen angle and a margin.
            for theta in np.arange(.025,min(ang[i,a],1.30)+.025,.025):
                if not hit(theta) and not hit(theta+.013):
                    delta[i,a]=theta+.008;break
    sf.J,sf.H,sf.yaw=original
    # Soft shoulders of a raised-cosine envelope avoid framewise on/off switches.
    weight=delta.copy()
    for k in [1,2]:
        for shift in [k,-k]:
            ramp=np.roll(delta,shift,0)*(.55 if k==1 else .16)
            if shift>0:ramp[:k]=0
            else:ramp[-k:]=0
            ok=(data['status']>0)&(np.roll(data['status'],shift,0)>0)
            match=(np.roll(axis,shift,0)*axis).sum(-1).clip(0,1)
            weight=np.maximum(weight,np.minimum(.5*ang,ramp*match*ok))
    rot=Rotation.from_rotvec((axis*weight[:,:,None]).reshape(-1,3)).as_matrix().reshape(len(h),2,3,3)
    new=(h-h[:,:,:1])@rot.swapaxes(-1,-2)+h[:,:,:1]
    data['hands']=new
    for a,k in enumerate([9,13]):
        ok=data['status'][:,a]>0
        j[ok,k]=new[ok,a][:,[5,9,13,17]].mean(1)
    print('wrist flex corrections',np.sum(delta>0),np.sum(weight>0),np.percentile(np.degrees(weight[weight>0]),[50,90,100]).round(1))
    return weight
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('output')
    p.add_argument('--foot')
    a=p.parse_args()
    data=dict(np.load(a.source))
    if a.foot:
        foot=np.load(a.foot)['J']
        data['J'][:,[17,21]]=foot[:,[17,21]]
    weight=solve(data)
    np.savez_compressed(a.output,**data)
    np.save(Path(a.output).with_suffix('.wrist.npy'),weight)
