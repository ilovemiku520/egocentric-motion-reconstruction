"""Look for unreported steps after inertial tracking drops out. Only the ground clusters supply timing."""
import numpy as np
from stereo import mag
def complete(E,world,support,xy,H,cen,speed):
    extra=[];decisions=[]
    output=[]
    for ix,row in enumerate(E):
        output.append(row)
        t0=int(row[0]); stop=int(E[ix+1,0]) if ix+1<len(E) else len(H)-3
        if stop-t0<12:continue
        t=t0
        while t+6<stop and t+10<len(H):
            if mag(cen[t+9,:2]-cen[t,:2])<.25:break
            # A fresh cluster develops near the end of the next stride. Require repeat observations,
            # not just one template match near the expected foot.
            options=[]
            for k in range(t+4,min(t+11,stop-4)):
                if H[k]<1.18 or speed[k]<.31:continue
                for m in np.where(support[k]>.36)[0]:
                    u,v=xy[k,m]
                    if abs(u-383)>79 or not 260<v<430:continue
                    a=world[k,m]
                    dist=mag(a[:2]-output[-1][5:])
                    if not .235<dist<.96:continue
                    near=mag(world[k-4:k+4]-a)
                    match=(support[k-4:k+4]*np.exp(-.5*(near/.057)**2)).max(axis=1)
                    if max(match[:3])>.30 or match[3]>.47:continue
                    if sum(match[4:]>.21)<3 or match[4:].sum()<1.65:continue
                    # In short bouts a late impact can occur on a previously stationary toe.
                    # Compare side order to the prior patch to avoid swapping when the head is turning.
                    side=1-int(output[-1][1])
                    if abs(u-383)>22:side=int(u>383)
                    elif u>=388 and output[-1][3]<.56:side=1
                    ids=np.arange(k,k+4)
                    w=support[ids]*np.exp(-.5*(near[4:]/.05)**2)
                    anchor=np.average(world[ids].reshape(-1,3),axis=0,weights=w.ravel())
                    evidence=match[4:].sum()*np.exp(-.5*((k-t-6.5)/2.3)**2)
                    options.append((evidence,k,side,anchor))
            if not options:break
            quality,k,side,anchor=max(options,key=lambda z:z[0])
            if side==int(output[-1][1]):
                if output[-1][3]>=.56:break
                decisions.append(('replace',int(output[-1][0]),k))
                output.pop()
            else:decisions.append(('append',t,k))
            # Zero peak confidence and an empty peak timestamp designate a stereo-only step.
            output.append(np.asarray([k,side,-1.,0.,min(1.,quality/2.),*anchor[:2]]))
            t=k
    print('terminal visual steps',decisions)
    return np.array(output)
