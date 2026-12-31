"""Native stereo crops prepared by exact source-frame index. No pose hands or labels read."""
from pathlib import Path
import sys
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
P=Path(__file__).resolve().parent
root=P.parents[1]
sys.path.insert(0,str(root))
import stereo as st
with np.load(root/'tracking/pose-tracking-30hz.npz') as d:
    c,r=d['cam'],d['R']
    assert np.array_equal(d['index'],np.arange(len(c)))
frames=np.arange(564,683)
off=np.array([800,375])
def images():return np.load(P/'images.npy',mmap_mode='r')
def project(pt,i=0):return st.project(pt,i)*2.5-off
def world(pt,f):return c[f]+pt@r[f].T
def driver():
    src=next(st.root.glob('*.mp4'))
    v=cv.VideoCapture(str(src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert v.isOpened()
    v.set(cv.CAP_PROP_POS_FRAMES,int(frames[0]))
    arr=np.lib.format.open_memmap(P/'images.npy',mode='w+',dtype='uint8',shape=(len(frames),2,475,600))
    sheet=[]
    for i,f in enumerate(frames):
        ok,x=v.read()
        assert ok and x.shape[:2]==(1200,3840) and int(v.get(cv.CAP_PROP_POS_FRAMES))==f+1
        eyes=[x[375:850,2720:3320],x[375:850,800:1400]]
        arr[i]=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in eyes]
        if f%3==0:
            ref=cv.imread(str(root/f'frames/{f//3:04d}.jpg'),0)[150:340,1088:1328]
            err=cv.absdiff(ref,cv.resize(arr[i,0],(240,190),interpolation=cv.INTER_AREA))
            assert err.mean()<7, (f,err.mean())
        if i in np.linspace(0, len(frames) - 1, 15, dtype=int):
            a=arr[i].copy()
            for img in a:
                cv.putText(img,str(f),(5,30),0,.65,255,1,16)
                for j in range(0,600,50):
                    for k in range(0,475,50):
                        cv.circle(img,(j,k),1,180,-1)
                    cv.putText(img,str(j),(j,20),0,.4,165,1,16)
                for k in range(50,475,50):cv.putText(img,str(k),(3,k),0,.4,165,1,16)
            sheet.append(np.hstack(a))
    for j in range(3):cv.imwrite(str(P/f'inspect{j}.jpg'),np.vstack(sheet[j*5:(j+1)*5]))
    print(st.intr,st.base)
if __name__=='__main__':driver()
