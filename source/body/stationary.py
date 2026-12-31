"""Second recognition pass with pose geometry fixed, outside automatic walking intervals."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from pathlib import Path
P=Path(__file__).resolve().parent
def fill(legs,v):
    J=v['J'];n=len(J);p=np.load(P/'points.npz')
    big=np.load(P/'large.npy')
    xy=p['xy'];ur=p['ur'];wp=p['ground'];s=p['support']
    stop=maximum_filter1d(abs(legs['gait'][:,0]),size=15)<.05
    pt=wp-J[:,None,0]
    rt=np.column_stack([np.cos(v['yaw']),np.sin(v['yaw']),np.zeros(n)])
    fw=np.cross([0,0,1],rt)
    lat=np.sum(pt*rt[:,None],-1)
    depth=np.sum(pt*fw[:,None],-1)
    low=legs['crouch']
    uv=legs['uv'].copy();confidence=legs['score'].copy()
    for i in np.where(stop)[0]:
        confidence[i,:,:,1]=0;uv[i,:,:,1]=0
        choices=[]
        for side in [0,1]:
            sign=side*2-1
            # Projected lateral order helps compensate for roll of the downward-facing camera.
            across=sign*(xy[i,:,0]-384)
            where=.5*np.tanh((sign*lat[i]+.034)/.135)+.76*np.tanh((across+5)/26)
            side_score=np.clip(.53+.53*where,0,1)
            f_score=np.exp(-.5*((depth[i]-.165-.131*low[i])/.206)**2)
            possible=(xy[i,:,1]>275)&(xy[i,:,1]<427)&(np.abs(xy[i,:,0]-383)<111)
            votes=s[i]*side_score*(.48+.52*f_score)*possible
            for k in np.flatnonzero(votes>.17):choices.append((votes[k],side,k))
        used=set()
        for quality,side,k in sorted(choices,reverse=True):
            if k in used or confidence[i,0,side,1]>0:continue
            used.add(k)
            uv[i,:,side,1]=[xy[i,k],ur[i,k]]
            confidence[i,:,side,1]=np.array([1,.90])*min(.96,.27*s[i,k]+quality)
        for side in (0,1):
            xx=big[i,side]
            a=big[max(0,i-4):i+5,side,:2]
            if xx[2]>0 and sum(np.linalg.norm(a-xx[:2],axis=1)<19)>=3:
                uv[i,:,side,1]=xx.reshape(2,2)
                confidence[i,:,side,1]=[.89,.68]
    for side in [0,1]:
        ids=np.flatnonzero(confidence[:,0,side,1]>.05)
        for i in ids[stop[ids]]:
            nbs=ids[(abs(ids-i)<=3)&(ids!=i)]
            if not np.any(np.linalg.norm(uv[nbs,0,side,1]-uv[i,0,side,1],axis=1)<23):
                confidence[i,:,side,1]=0;uv[i,:,side,1]=0
    legs.update(score=confidence,uv=uv)
    np.savez_compressed(P/'final_cues.npz',score=confidence,uv=uv,stationary=stop)
