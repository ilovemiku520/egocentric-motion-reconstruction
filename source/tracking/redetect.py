"""Re-run the reviewed landmark model around independent stereo silhouette estimates."""
from pathlib import Path
import sys,time,os
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'landmarks'))
import detect as detector
from stereo import *
cv.setNumThreads(1)
d=np.load(ROOT/'palms/pose-palms.npz')
reco=np.load(P/'recover/result.npz')
w=(reco['wrist']-d['cam'][:,None])@d['R']; palm=(reco['palm']-d['cam'][:,None])@d['R']
bank=[(1.,.31,0,0),(.84,.29,0,1),(1.18,.18,0,2),(1.03,.33,-25,1),(.97,.24,25,1),(.81,.26,0,2)]
model=detector.Model(Path(os.environ['BODY_WEIGHTS'])/'hand_landmarker.task')
lut=(np.linspace(0.,1.,256)**.55*255).astype(np.uint8);clahe=cv.createCLAHE(3,(4,4))
q=np.zeros((len(w),2,2,len(bank)));pts=np.zeros((*q.shape,21,2));cls=q.copy();rel=np.zeros((*q.shape,21,3))
start=time.time()
for num,(i,s) in enumerate(np.argwhere(reco['score']>0)):
    img=cv.imread(str(ROOT/'frames'/f'{i:04d}.jpg'))
    for e in range(2):
        im=img[:,768*(1-e):768*(2-e)]
        u=project(w[i,s],e);direction=unit(project(palm[i,s],e)-u)
        size=np.clip(102./mag(w[i,s]),90,212)
        yc=cv.cvtColor(im,cv.COLOR_BGR2YCrCb);yc[:,:,0]=clahe.apply(yc[:,:,0])
        src=(im,cv.LUT(im,lut),cv.cvtColor(yc,cv.COLOR_YCrCb2BGR))
        for t,(scale,along,angle,g) in enumerate(bank):
            a=np.radians(angle);A=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            xy,h,prob,cl=model.call(src[g],u+along*size*direction,A@direction,scale*size)
            pts[i,s,e,t]=xy;rel[i,s,e,t]=h;cls[i,s,e,t]=cl
            error=mag(xy[0]-u)/size
            if error<.23 and .11<np.ptp(xy,axis=0).max()/size<.9:q[i,s,e,t]=prob*np.exp(-4*error**2)
    if num%100==0:print(num,model.count,time.time()-start,flush=True)
np.savez_compressed(P/'redetect.npz',points=pts,quality=q,rel=rel,cls=cls)
print('valid',np.sum(q.max(3).min(2)>.50), 'strong',np.sum(q.max(3).min(2)>.72))
print('near handle',q[1250:1301,0].max(2).round(2).T)
