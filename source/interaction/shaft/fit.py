"""Subpixel two-view fit of free boundary and projected line using calibrated rays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
D=np.load(P/'lines.npz')
tip,dr,raw,quality,width=(D[k] for k in ('tip','direction','raw','quality','width'))
init,t,epi=tri(tip)
up,tb,err=tri(tip+46*dr)
t0=unit(up-init)
end_e=np.array([np.zeros(3),st.base])
# Split long shaft measurements into independent strips and weight by pair support
sy,l,ri,ql,qr,both,cen,wt=np.moveaxis(raw,-1,0)
def bins():
    # Optical center driven by paired dark/light edges. Single edges fill occluded rows with lower weight.
    mp=(l+ri)*.5
    center=np.where(both>.22,mp,cen)
    measure=[];quality=[]
    for sl in np.array_split(np.arange(sy.shape[-1]),6):
        rw=wt[:,:,sl]*np.where(both[:,:,sl]>.22,1,.44)
        rw/=1+((center[:,:,sl]-cen[:,:,sl])/.6)**2
        shift=np.sum(rw*(center[:,:,sl]-cen[:,:,sl]),axis=-1)/np.maximum(.01,rw.sum(-1))
        h=sy[:,:,sl].mean(-1)
        left=cen[:,:,sl].mean(-1)+shift
        measure.append(np.stack([left,h],-1)+O)
        quality.append(np.sqrt(np.clip(rw.sum(-1)/6,.01,1)))
    return np.stack(measure,2),np.stack(quality,2)
meas,support=bins()
rays=np.stack([ray(meas[:,e],e) for e in (0,1)],1)
# Angular pixel scale at each local contour point
hstep=np.stack([norm(ray(meas[:,e]+[.5,0],e)-ray(meas[:,e]-[.5,0],e)) for e in (0,1)],1)
def rot(v):
    yaw,pitch=v.T
    return np.c_[np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
def pars(axis):return np.c_[np.arctan2(axis[:,0],axis[:,1]),np.arcsin(axis[:,2])]
def unpack(x):
    p=x.reshape(n,5)
    return p[:,:3],rot(p[:,3:])
def lineerr(p,d):
    normal=unit(np.cross(p[:,None]-end_e,d[:,None]))
    return dot(rays,normal[:,:,None])/hstep
def residual(x):
    p,d=unpack(x)
    err=(uv(p)-tip)*np.sqrt(quality)[...,None]/.63
    le=lineerr(p,d)*support/.33
    reg=np.diff(x.reshape(n,5),n=2,axis=0)/[.0026,.0026,.00145,.023,.025]
    return np.r_[np.concatenate([err,le],-1).ravel(),reg.ravel()]
def solve():
    x=np.c_[init,gf(pars(t0),1.8,axis=0)].ravel()
    pat=lil_matrix((len(residual(x)),len(x)),dtype=int)
    k=n*16
    for i in range(n):pat[i*16:(i+1)*16,i*5:(i+1)*5]=1
    for i in range(n-2):
        for j in range(5):pat[k+i*5+j,i*5+j:i*5+j+11:5]=1
    result=least_squares(residual,x,jac_sparsity=pat.tocsr(),loss='soft_l1',f_scale=2.,x_scale=np.tile([.01,.01,.01,.06,.1],n),max_nfev=30,ftol=1e-6,xtol=1e-7)
    print(result.message,result.nfev)
    return unpack(result.x)
def broadside(p,d):
    # Convert each pair of exposed pixels to local widths at fitted line depth
    ctr=np.stack([(l+ri)*.5,sy],-1)+O[:,:,None]
    left=np.stack([l,sy],-1)+O[:,:,None]
    right=np.stack([ri,sy],-1)+O[:,:,None]
    def rr(z):return np.stack([ray(z[:,e],e) for e in [0,1]],1)
    raymid=rr(ctr)
    plane=unit(np.cross(p[:,None]-end_e,d[:,None]))
    pp=p[:,None,None]-end_e[None,:,None]
    dd=d[:,None,None]
    m=dot(raymid,dd)
    dist=(dot(raymid,pp)-m*dot(dd,pp))/np.maximum(1e-5,1-m*m)
    widths=abs(dot(rr(right)-rr(left),plane[:,:,None]))*dist
    return np.where((both>.4)&(abs((l+ri)*.5-cen)<.7)&(wt>.24),widths,np.nan)
def diag(p,d):
    w=broadside(p,d)
    ev=norm(uv(p)-tip)
    le=abs(lineerr(p,d))
    q=np.percentile(ev,[50,95,100]);r=np.percentile(le[support>.6],[50,95,100])
    print('tip',q.round(3),'line',r.round(3),'width',np.nanpercentile(w,[5,50,95]).round(5))
    return ev,le,w
if __name__=='__main__':
    p,d=solve()
    print('new fit');ev,le,w=diag(p,d)
    print('camera z flat');diag(p,unit(d*[1,1,0]))
    for i in range(0,n,4):
        print(F[i],p[i].round(3),d[i].round(3),'diff a,bmm',int(norm(p[i]-a0[i])*1000),int(norm(p[i]+L*d[i]-b0[i])*1000),'width',np.nanmedian(w[i]).round(4))
    np.savez(P/'fit.npz',p=p,d=d,ev=ev,le=le,w=w)
