"""Render synthesized fingernail and crease cues in rest-surface coordinates."""
import numpy as np
from numba import njit
from skin import B,V,S,F,L,labels
rest=S@V
uv=np.zeros((len(rest),4))
for m,(x0,y0,half,deep) in enumerate([(1.05,14.65,6.18,7.35),(-.35,13.3,4.81,6.),(.6,14.48,4.99,6.76),(.04,13.65,4.71,6.18),(.35,12.36,4.05,5.36)]):
    j=3+m*5;tag=labels==m+1
    p=(rest[tag]-B[j])@L[j]*1000
    before=np.linalg.norm(B[j]-B[j-1])*1000
    uv[tag]=np.stack([(p[:,0]-x0)/half,(p[:,1]-y0)/deep,p[:,2],p[:,1]/before],1)
sel=F[(labels[F[:,0]]>0)&(np.ptp(labels[F],axis=1)==0)&(uv[F,3].max(1)>-1.18)]
@njit(cache=True)
def finish(buffer,image,p,coords,faces):
    h,w=image.shape[:2]
    for i,j,k in faces:
        x,y,z=p[i]
        a=p[j,0]-x;b=p[j,1]-y;c=p[k,0]-x;d=p[k,1]-y
        det=a*d-b*c
        if abs(det)<.0001:continue
        for yy in range(max(0,int(min(y,p[j,1],p[k,1]))),min(h,int(max(y,p[j,1],p[k,1]))+1)):
            for xx in range(max(0,int(min(x,p[j,0],p[k,0]))),min(w,int(max(x,p[j,0],p[k,0]))+1)):
                r=((xx+.5-x)*d-(yy+.5-y)*c)/det
                s=(a*(yy+.5-y)-b*(xx+.5-x))/det
                q=1.-r-s
                if min(r,s,q)<-1.e-6:continue
                depth=q*z+r*p[j,2]+s*p[k,2]
                if abs(buffer[yy,xx,0]-depth)>.002:continue
                X=q*coords[i,0]+r*coords[j,0]+s*coords[k,0]
                Y=q*coords[i,1]+r*coords[j,1]+s*coords[k,1]
                Z=q*coords[i,2]+r*coords[j,2]+s*coords[k,2]
                t=q*coords[i,3]+r*coords[j,3]+s*coords[k,3]
                val=1.
                cool=0.
                warm=0.
                if Z< -1.35 and abs(X)<1.12 and abs(Y)<1.28:
                    # Nail bed and off-white free edge. These are generic surface cues.
                    e=abs(X*(1.+.05*Y))**2.75+abs(Y+.096*X*X)**2.7
                    if e<1.:
                        spec=max(0.,-.28*buffer[yy,xx,1]-.41*buffer[yy,xx,2]+.866*abs(buffer[yy,xx,3]))
                        val=.98+.12*(1.-e)+.18*spec**30
                        cool=13.
                        warm=8.
                        if Y>.73-.10*X*X:val+=.10;cool+=9.
                        if e>.80:val-=.115*(e-.8)/.2
                    elif e<1.19:val-=.18*(1.19-e)/.19
                if -1.18<t<.20 and abs(Z)>1.35:
                    # Palmar and dorsal fold cues above PIP and DIP joints.
                    x1=min(1.,abs(X)*.63)
                    u=min(abs(t-.06*x1*x1),abs(t+1.-.065*x1*x1))
                    val-=(.095*np.exp(-(u/.025)**2)+.041*np.exp(-((u-.064)/.016)**2))*min(1.,abs(Z-1.35)*.34)
                if t>.1 and Z>0:
                    warm+=6*min(1.,t*1.5)
                for dim in range(3):
                    c0=image[yy,xx,dim]
                    value=c0*val+(warm if dim==2 else cool if dim==0 else -warm*.26)
                    image[yy,xx,dim]=min(255.,max(0.,value))
