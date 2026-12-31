"""Kinematic proposal generator, endpoints here are IK targets only."""
from contact_scene import *
import dynamic
o=dict(np.load(D/'shaft/object.npz'))
pilot=dict(np.load(D/'grip0.55_0.44_4.npz'))
ax=stickframe(o);w=(pilot['h']-o['a'][:,None])@ax*1000
def proposal(slide,along,twist,thumb=0):
    local=w.copy()
    local[:,7:9]-=slide*unit(w[:,8]-w[:,7])[:,None]
    local[:,3:5]-=thumb*unit(w[:,4]-w[:,3])[:,None]
    local[:,:,2]+=along
    local=local@Rot.from_euler('z',twist,degrees=True).as_matrix()
    return o['a'][:,None]+.001*local@ax.transpose(0,2,1)
def metrics(h):
    sim=dynamic.test(o,h);vis=np.load(D/'visibility.npz')
    q=np.load(D/'pads.npz')['q'];errors=[]
    for j,p,mask in [(4,q,slice(None)),(8,vis['q'],vis['weight']>.55)]:
        err=mag(np.stack([img(h[:,j:j+1],e)[:,0]/2.5 for e in [0,1]],1)-p)
        errors.append(round(np.median(err[mask]),2))
    return [int(sim['opposed'].sum()),np.round(np.percentile(sim['center_error_mm'],95),1),np.round(np.percentile(sim['angle_error_deg'],95),1),*errors]
if __name__=='__main__':
    for slide,along,twi,b in [(0,0,0,0),(8,0,0,0),(9,0,0,0),(8,-6,0,0),(8,-4,8,0),(8,-4,15,0),(8,-3,18,3),(8,-7,16,3),(8,-8,23,5),(8,-9,9,4),(8,-8,0,4),(8,-11,0,4),(8,-10,12,6)]:
        print((slide,along,twi,b),np.array(metrics(proposal(slide,along,twi,b))).round(2))
