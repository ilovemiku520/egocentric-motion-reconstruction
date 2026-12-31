"""Robust calibrated stereo fit of front trim, shared width and level pose."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from init import *
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
D=dict(np.load(P/'ridge.npz'))
obs=D['obs']
n=len(obs)
Q=r[frames].transpose(0,2,1)
C=c[frames]
def points(w):return (w-C[:,None])@Q.transpose(0,2,1)
def uv(w):
    x=points(w)
    return np.stack([project(x,e) for e in range(2)],1)
def basis(phi):
    u=np.array([-np.cos(phi),-np.sin(phi),phi*0]).T
    z=np.broadcast_to([0.,0.,1.],u.shape)
    return np.stack([u,np.cross(z,u),z],2)
def endpts(w,axes,width):
    return w[:,None]+axes[:,None,:,0]*np.array([-.5,.5])[None,:,None]*width
def fit():
    xyz,depth,err=st.triangulate((obs[:,0]+off)/2.5,(obs[:,1]+off)/2.5)
    w=C[:,None]+xyz@Q
    line=w[:,1]-w[:,0]
    width=np.median(st.mag(line))
    yaw=np.arctan2(-line[:,1],-line[:,0])
    print('triangulated edge widths',np.percentile(st.mag(line),[0,10,25,50,75,90,100]),'median epi native',np.median(err)*2.5,'max',err.max()*2.5)
    x=np.r_[np.c_[w.mean(1),np.clip(yaw,.18,.23)].ravel(),width]
    # residuals in native pixels, with weaker terms on the difficult along-edge direction
    weight=np.sqrt(np.clip(D['edge']/1.55,.12,1))
    def res(x):
        q=x[:-1].reshape(n,4);mid=q[:,:3];theta=q[:,3]
        ax=basis(theta);pred=uv(endpts(mid,ax,x[-1]))
        err=pred-obs
        den=st.unit(obs[:,:,1]-obs[:,:,0])
        tangent=st.dot(err,den[:,:,None])*weight/1.40
        normal=st.dot(err,den[:,:,None,::-1]*[1,-1])/.50
        # Smooth reconstructed world motion and discourage lateral and vertical drift.
        dv=np.diff(mid,axis=0)
        return np.r_[tangent.ravel(),normal.ravel(),np.diff(q,n=2,axis=0).ravel()/np.tile([.0015,.002,.0015,.0025],n-2),
                     st.dot(dv,ax[:-1,:,0])/.0009,dv[:,2]/.0012,np.diff(theta)/.0017]
    pat=lil_matrix((len(res(x)),len(x)),dtype=int)
    for i in range(n):
        for j in (0,4*n):pat[j+i*4:j+(i+1)*4,i*4:(i+1)*4]=1
    pat[:8*n,-1]=1
    k=8*n
    for i in range(n-2):
        for j in range(4):pat[k+4*i+j,4*i+j:4*i+j+9:4]=1
    k+=4*(n-2)
    for i in range(n-1):
        for j in range(3):pat[k+j*(n-1)+i,4*i:4*i+8]=1
    sol=least_squares(res,x,jac_sparsity=pat.tocsr(),loss='soft_l1',f_scale=2.0,ftol=1e-7,xtol=2.e-9,max_nfev=50)
    print(sol.message,sol.nfev)
    m=sol.x[:-1].reshape(n,4)
    mid=m[:,:3]; ax=basis(m[:,3]);width=sol.x[-1]
    pred=uv(endpts(mid,ax,width))
    err=st.mag(pred-obs)
    for i in range(0,n,4):print(frames[i],mid[i].round(4),round(m[i,3],4),err[i].round(1).ravel())
    print(width,'err',np.percentile(err,[0,50,95,99,100]),'d2 mm',np.percentile(st.mag(np.diff(mid,n=2,axis=0))*1000,[50,95,100]))
    np.savez(P/'fit.npz',trim=mid,axes=ax,width=width,pred=pred)
if __name__=='__main__':fit()
