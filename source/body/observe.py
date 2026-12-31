"""Stereo toe candidates without per-frame hand gates. Static appearance templates from legs/detect.py."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import solve_new as geom
from stereo import *
import cv2
from solve_new import sm,sat,scale
def geometry():
    g=np.load("motion/motion_graph.npz")
    geom.p=np.load('motion/motion.npz')['p']
    H=geom.plane(); cam=g['p'].copy();cam[:,2]=H
    R=g['R']; rt=unit(R[:,:,0]*[1,1,0]); fw=np.cross([0,0,1],rt)
    cen=cam+.03*rt-.285*fw
    speed=mag(np.gradient(sm(cen,2.3),axis=0)[:,:2])*10
    return H,cam,R,rt,fw,cen,speed
H,cam,R,rt,fw,cen,speed=geometry()
n=len(H); T=np.arange(n)
def match(im,u,v,dx,dy):
    # Match against the expected floor disparity, allowing for the airborne foot.
    left=im[v-9:v+10,u+768-9:u+768+10]
    x,y=u+int(round(dx)),v+int(round(dy))
    right=im[y-13:y+14,x-15:x+16]
    if right.shape!=(27,31) or left.shape!=(19,19):return u,v,0.
    _,q,_,(i,j)=cv2.minMaxLoc(cv2.matchTemplate(right,left,cv2.TM_CCOEFF_NORMED))
    return x+i-6,y+j-4,q
def knee_cues(i,frame,im,score,uv):
    # Upper trouser contour only. Lower reliability than a sock observation.
    for side,(u0,u1) in enumerate([(235,338),(412,521)]):
        a=frame[284:416,768+u0:768+u1].astype(np.int16)
        b,g,r=cv2.split(a)
        m=((r>85)&(g-b>0)&(r-g<10)&(r-b>-2)).astype(np.uint8)
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        num,label,stat,cent=cv2.connectedComponentsWithStats(m)
        if num==1:continue
        k=int(stat[1:,4].argmax()+1)
        x0,y0,w,h,area=map(int,stat[k])
        if area<440 or h<25 or w<20 or y0<6:continue
        dy,dx=np.where(label==k)
        x=int(np.percentile(dx[dy<y0+25],45 if side==0 else 27))+u0
        y=y0+284+17
        B,G,R=frame[y-6:y+7,768+x-6:768+x+7].mean((0,1))
        if R-G>9 or G-B<2 or (side==1 and x>476):continue
        # Estimate local correspondence using a patch containing the contour.
        t=im[y-27:y+11,x+768-16:x+768+17]
        zone=im[y-40:y+13,x-26:x+30]
        _,q,_,(a1,b1)=cv2.minMaxLoc(cv2.matchTemplate(zone,t,cv2.TM_CCOEFF_NORMED))
        if q>.76 and -7<=a1-10<=9:
            uv[i,:,side,0]=[(x,y),(x+a1-10,y+b1-13)]
            score[i,:,side,0]=[.32*q,.29*q]

def main():
    raw=np.load('legs/raw2.npy')
    r=raw[:,0]
    xy=r[:,:,:2]; direction=ray(xy)@R.transpose(0,2,1)
    ground=cam[:,None]+direction*((H[:,None]-.036)/np.maximum(.3,-direction[:,:,2]))[:,:,None]
    perp=dot(ground-cen[:,None],rt[:,None])
    along=dot(ground-cen[:,None],fw[:,None])
    parallax=project((ground-cam[:,None])@R,1)-xy
    quality=np.zeros(r.shape[:2])
    ur=np.zeros_like(xy)
    uv=np.zeros((n,2,2,2,2),np.float32)
    score=np.zeros((n,2,2,2),np.float32)
    for i in T:
        frame=cv2.imread(f'frames/{i:04d}.jpg')
        im=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if H[i]<1.21:knee_cues(i,frame,im,score,uv)
        for k,(x,y,s) in enumerate(r[i]):
            if s<.63 or abs(perp[i,k])>.49 or not -.285<along[i,k]<.68 or y>453:continue
            x,y=int(x),int(y)
            dx,dy=parallax[i,k]
            rx,ry,q=match(im,x,y,dx,dy)
            ur[i,k]=[rx,ry]
            errx,erry=abs(rx-x-dx),abs(ry-y-dy)
            if errx>4.2 or erry>2.75 or q<.54:continue
            second=max([s2 for x2,y2,s2 in raw[i,1] if abs(x2-rx)<5 and abs(y2-ry)<5] or [.54])
            # Black sock tips have lighter fabric immediately behind them.
            a=im[y-3:y+4,768+x-4:768+x+5].mean()
            b=im[y+6:y+17,768+x-6:768+x+7].mean()
            color=.50+.5*sat((b-a-12)/40)
            stereo=(.6+.4*sat((q-.52)/.36))*np.exp(-.35*((errx/2.8)**2+(erry/1.8)**2))
            quality[i,k]=sat((.77*s+.23*second-.60)*3.4)*stereo*color
    # Persistence in world space. Prefer stationary candidates with two or more views across time.
    votes=np.zeros_like(quality)
    for dt in [-3,-2,-1,1,2,3]:
        ix=np.clip(T+dt,0,n-1)
        d=mag(ground[:,:,None]-ground[ix,None])
        votes+=np.max(np.exp(-np.square(d/.055))*quality[ix,None],-1)
    support=quality*(.46+.54*sat(votes/.85))
    np.savez_compressed(P/'points.npz',xy=xy,ur=ur,ground=ground,lateral=perp,fore=along,quality=quality,support=support,votes=votes,uv=uv,score=score)
    print('stereo candidates, supported, knees',np.count_nonzero(quality),np.count_nonzero(support>.15),np.count_nonzero(score[:,0,:]))
if __name__=='__main__':main()
