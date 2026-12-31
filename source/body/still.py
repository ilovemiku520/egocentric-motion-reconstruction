"""Appearance cues near the floor. Apply the same image bank to every low-head frame."""
from observe import *
from legs.detect import pts
def main():
    # Use only static appearance crops. Their source times are never used for gating or pose.
    images=[cv2.imread(f'frames/{i:04d}.jpg',0)[y-10:y+11,x+758:x+779] for i,x,y in pts if H[i]<1.27]
    images=[x for x in images if x.shape==(21,21)]
    cand=np.zeros((n,2,4))
    for i in np.where(H<1.37)[0]:
        im=cv2.imread(f'frames/{i:04d}.jpg',0)
        area=im[267:418,768+251:768+519]
        maps=np.maximum.reduce([cv2.matchTemplate(area,t,cv2.TM_CCOEFF_NORMED) for t in images])
        q=cv2.dilate(maps,np.ones((13,13),np.uint8))
        yy,xx=np.where((q==maps)&(q>.735))
        for k in np.argsort(-maps[yy,xx])[:9]:
            x=xx[k]+261;y=yy[k]+277
            if im[y,768+x]>88 or np.mean(im[y+7:y+16,768+x-5:768+x+6])-int(im[y,768+x])<24:continue
            s=int(x>388)
            if cand[i,s,2]>0:continue
            dp=ray([x,y]);d=R[i]@dp
            if d[2]>-.43:continue
            shift=project(dp*((H[i]-.036)/-d[2]),1)-[x,y]
            rx,ry,q=match(im,x,y,*shift)
            if q<.56 or mag(np.array([rx-x,ry-y])-shift)>4.1:continue
            cand[i,s]=[x,y,rx,ry]
    np.save(P/'large.npy',cand)
    print('large matches',np.count_nonzero(cand[:,:,2],axis=0))
if __name__=='__main__':main()
