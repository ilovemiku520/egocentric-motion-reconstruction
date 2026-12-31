"""Measure trim sides and free end from native RGB photometric transitions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
from scipy.ndimage import gaussian_filter1d
def refine_peak(y,k):
    inds=np.arange(len(y))
    a,b,c=y[inds,k-1],y[inds,k],y[inds,k+1]
    return k+np.clip((a-c)*.5/np.minimum(a-2*b+c,-.01),-.5,.5)
def edges(im,axis,w):
    # Independent search in each native image; initial projection only seeds ROI.
    lum=im[:,:,1].astype(float)*.8+im[:,:,2]*.2
    sy=np.arange(32,84)
    s=axis[0]/axis[1]
    xx=np.arange(130)
    img=gf(lum,.78,axis=1)
    grad=np.gradient(img,axis=1)[sy]
    center=65+s*(sy-28)
    def side(sign):
        guess=center+sign*w*.50
        response=grad*-sign
        loss=np.exp(-.5*((xx[None,:]-guess[:,None])/3.3)**2)
        k=np.argmax(response*loss,axis=1)
        xp=refine_peak(response,k)
        near=np.mean(np.stack([lum[sy,k-sign*j] for j in [2,3,4]]),0)
        far=np.mean(np.stack([lum[sy,k+sign*j] for j in [2,3,4]]),0)
        q=np.clip((near-far-21)/53,0,1)*np.clip((near-88)/31,0,1)
        q*=np.clip((response[np.arange(len(k)),k]-6)/17,0,1)
        q*=np.clip((6-abs(xp-guess))/2,0,1)
        return xp,q
    l,ql=side(-1);r,qr=side(1)
    both=np.minimum(ql,qr)*np.clip((3.-abs(r-l-w))/1.7,0,1)
    width=np.median((r-l)[both>.3]) if (both>.3).sum()>=6 else w
    center=(l+r)*.5
    xl=l+width*.5
    xr=r-width*.5
    X=np.stack([center,xl,xr],1)
    Q=np.stack([both,.25*ql*(1-both),.25*qr*(1-both)],1)
    # IRLS local projected center, then subpixel tip by edge-normal sampling
    mat=np.stack([np.ones_like(sy),sy-28],1)
    coeff=np.array([65.,s])
    for reg in [1.9,1.1,.66,.46]:
        err=X-(mat@coeff)[:,None]
        rw=Q/(1+(err/reg)**2)
        regm=np.array([.035,4.])
        coeff=np.linalg.solve(mat.T@(rw.sum(1)[:,None]*mat)+np.diag(regm),mat.T@(rw*X).sum(1)+regm*[65.,s])
    cen=mat@coeff
    direction=unit(np.array([coeff[1],1.]))
    ns=direction[::-1]*[1,-1]
    a=np.arange(-11,11.01,.125)
    u=np.linspace(-.29,.29,11)*width
    p=np.array([coeff[0],28])+direction*a[:,None,None]+ns*u[None,:,None]
    col=cv.remap(lum.astype(np.float32),p[:,:,0].astype(np.float32),p[:,:,1].astype(np.float32),cv.INTER_LINEAR)
    resp=gaussian_filter1d(col,6,axis=0,order=1).T*8
    k=np.argmax(resp*np.exp(-.5*(a/6)**2),axis=1)
    k=np.clip(k,1,len(a)-2)
    peak=refine_peak(resp,k)*.125-11
    qtip=np.max(resp,axis=1)
    weight=np.clip((qtip-6)/16,0,1)
    weight/=1+((peak-np.median(peak))/.95)**2
    d=np.average(peak,weights=weight+1e-5)
    tip=np.array([coeff[0],28])+direction*d
    return tip,direction,width,np.mean(weight),np.stack([sy,l,r,ql,qr,both,cen,rw.sum(1)],axis=1)
def run():
    inp=data()
    det=[]
    seed=uv(b0)-uv(a0)
    # Estimate broadside image width from focal calibration and observed distance.
    for i,pair in enumerate(inp):
        eye=[edges(im,seed[i,e],.0092*630/a0[i,2]) for e,im in enumerate(pair)]
        det.append(eye)
    tip,direction,width,quality,raw=[np.array([[item[j] for item in x] for x in det]) for j in range(5)]
    tip+=O
    np.savez(P/'lines.npz',tip=tip,direction=direction,width=width,quality=quality,raw=raw)
    xyz,t,err=tri(tip)
    b,tb,errb=tri(tip+direction*46)
    d=unit(b-xyz)
    for i in range(0,n,2):
        print(F[i], 'support',raw[i,:,:,-1].sum(1).round(1),quality[i].round(1),'width',width[i].round(1),'depth',round(t[i],3), 'epi',round(err[i]*2.5,2), 'axis',d[i].round(2))
if __name__=='__main__':run()
