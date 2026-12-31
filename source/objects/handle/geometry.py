"""Fit a fixed-size capsule to the silver handle; estimates only from object pixels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from track import *
def edge_xyz(z):
    # Pair the same point on the long outer edge in both eyes. The right
    # correspondence slides along that edge to satisfy the epipolar condition.
    axes=vec(z[:,:,2]);xy=z[:,:,:2].copy()
    q,r,e=triangulate(toview(xy[:,0]),toview(xy[:,1]))
    repro=project_crop(q,1)-xy[:,1]
    xy[:,0]-=.5*repro
    xyz=xy+60*axes
    for _ in range(5):
        b,_,_=triangulate(toview(xyz[:,0]),toview(xyz[:,1]))
        diff=project_crop(b,1)-xyz[:,1]
        xyz[:,1]+=axes[:,1]*diff[:,1,None]/axes[:,1,1,None]
    u=R[frames,2]
    # Stereo depth across a narrow strip is noisy. Estimate downward angle
    # using nearby robust observations, regularized toward a level door lever.
    tilt=np.arcsin(np.clip(np.sum(unit(b-q)*u,axis=1),-1.,1.))
    tilt=gaussian_filter1d(median_filter(np.clip(tilt,-.34,.08),size=7,mode='nearest'),3.,mode='nearest')*.68
    dist=gaussian_filter1d(.20*r+.80*median_filter(r,size=3,mode='nearest'),1.25,mode='nearest')
    p=ray(toview(xy[:,0]))*dist[:,None]
    eye_ray=ray(toview(xyz[:,0]))
    end=eye_ray*(np.sum(u*p,1)/np.sum(u*eye_ray,1))[:,None]
    # Direction in the left viewing plane with the prescribed downward angle.
    w=unit(end-p)
    for _ in range(4):
        w=unit(w+unit(p)*((np.sin(tilt)-np.sum(u*w,1))/np.sum(u*unit(p),1))[:,None])
    n=unit(np.cross(u,w))
    n*=np.sign(np.sum(perp(axes[:,0])*(project_crop(p+n*.01,0)-xy[:,0]),axis=1))[:,None]
    return p,w,n,u,e*2.5,dist,tilt
def dimension(z,p,w,n,u):
    pics=np.load('images.npy',mmap_mode='r')
    lengths=[];widths=[]
    for j,f in enumerate(frames):
        for eye in (0,1):
            im=cv.cvtColor(pics[f-start,eye],cv.COLOR_BGR2GRAY).astype('f')
            origin=z[j,eye,:2];along=vec(z[j,eye,2]);side=perp(along)
            if f<=3768: # Last clear, unoccluded end before the grasp
                mm=np.arange(103.,153.5,.5)
                dst=project_crop(p[j]+w[j]*mm[:,None]/1000,eye)
                pts=dst[:,None,:]+side*np.arange(-8.,-3.)[None,:,None]
                line=np.median(sample(im,pts),1)
                slope=line[:-10]-line[10:]
                k=np.argmax(slope)
                if slope[k]>25:lengths.append([f,eye,mm[k+5],slope[k]])
            # Locate the opposite edge of the silver bar in a cross section
            # beyond the pivot. Reject weak transitions.
            mm=np.arange(9.,32.25,.25)
            scale=(origin-project_crop(p[j]-.02*n[j],eye))@side/20.
            d=(project_crop(p[j],eye)-origin)@side
            samp=origin+(d-mm[:,None,None]*scale)*side+np.arange(28.,45.)[None,:,None]*along
            line=np.median(sample(im,samp),1)
            slope=line[:-14]-line[14:]
            k=np.argmax(slope)
            if slope[k]>22:widths.append([f,eye,mm[k+7],slope[k]])
    lengths=np.array(lengths);widths=np.array(widths)
    print('length findings (mm)',lengths)
    print('width median and quartiles (mm)',len(widths),np.percentile(widths[:,2],[10,25,50,75,90]))
    print('width left/right median (mm)',[np.median(widths[widths[:,1]==eye,2]) for eye in (0,1)])
    return lengths,widths
def align_bar(z,p,w,n,u,rad):
    # Fit the round proxy against the actual leading and long silhouettes.
    # Keep its centre one measured radius below the top visible metal face.
    # Horizontal shifts compensate for the difference between a rectangular
    # top corner and the outline of a rounded cross section in oblique views.
    a=p-rad*(u+n)+w*rad
    for _ in range(2):
        terms=[];jac=[]
        for eye in (0,1):
            camdir=unit(a-eye*base)
            across=unit(np.cross(camdir,w))
            along=unit(np.cross(camdir,across))
            dirs=vec(z[:,eye,2])
            origin=z[:,eye,:2]
            def dist(point):
                return np.stack([np.sum((project_crop(point,eye)-origin)*t,axis=1) for t in (-perp(dirs),dirs)],1)
            d=dist(a)
            extent=np.sqrt((dist(a+rad*across)-d)**2+(dist(a+rad*along)-d)**2)
            terms.append(extent-d)
            jac.append(np.stack([dist(a+.001*n)-d,dist(a+.001*w)-d],axis=-1))
        M=np.concatenate(jac,axis=1)
        residual=np.concatenate(terms,axis=1)
        MT=M.transpose(0,2,1)
        delta=np.linalg.solve(MT@M+.025*np.eye(2),(MT@residual[:,:,None]))[:,:,0]
        a+=.001*(n*delta[:,0,None]+w*delta[:,1,None])
    return a
def fit(z):
    p,w,n,u,epi,dist,tilt=edge_xyz(z)
    lengths,widths=dimension(z,p,w,n,u)
    length=np.median(lengths[:,2])/1000.
    rad=np.median(widths[:,2])/2000.
    # The bright outer top corner is on the envelope. Move to centre of the bar
    # and inset the two capsule centres by one radius to preserve the overall length.
    a=align_bar(z,p,w,n,u,rad)
    b=a+w*(length-2*rad)
    toworld=lambda points:C[frames]+np.einsum('ijk,ik->ij',R[frames],points)
    strength=z[:,:,3:5].min((1,2))
    disparity=np.abs(np.degrees(z[:,0,2]-z[:,1,2]))
    confidence=.87*np.clip(strength/35,.2,1)*np.exp(-.5*(epi/1.45)**2-.5*(disparity/3.)**2)
    print('summary',length,rad,'camera samples',len(a),'median confidence',np.median(confidence))
    for f in frames[np.linspace(0, len(frames) - 1, 6, dtype=int)]:
        j=f-frames[0]
        print(f,'camera',a[j].round(4),b[j].round(4),'angle',round(np.degrees(tilt[j]),1),'nominal thickness',round(rad*2000,1),'confidence',round(confidence[j],3))
    return dict(frames=frames,a=toworld(a),b=toworld(b),radius=np.full(len(a),rad),confidence=confidence),dict(corner=p,w=w,n=n,up=u,epi=epi,dist=dist,tilt=tilt,lengths=lengths,widths=widths,obs=z)
if __name__=='__main__':
    obj,dbg=fit(np.load('corners.npy'))
    # Stop at the first tracking breakdown, which occurs at grazing angle.
    fail=np.flatnonzero(obj['confidence']<.46)
    stop_at=fail[0] if len(fail) else len(frames)
    np.savez('object.npz',**{k:v[:stop_at] for k,v in obj.items()})
    np.savez('debug.npz',**dbg)
