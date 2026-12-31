"""Local registered crops of the upright adjacent to the glass, both stereo views."""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
P=Path(__file__).resolve().parent
root=P.parents[1]
sys.path.insert(0,str(root))
import stereo as st
with np.load(root/'tracking/pose-tracking-30hz.npz') as d:
    c,r=d['cam'],d['R']
    assert np.array_equal(d['index'],np.arange(len(c)))
frames=np.arange(3660,3745)
off=np.array([900,410])
def images():return np.load(P/'images.npy',mmap_mode='r')
def project(pt,i=0):return st.project(pt,i)*2.5-off
def world(pt,f):return c[f]+pt@r[f].T
def driver():
    src=next(st.root.glob('*.mp4'))
    v=cv.VideoCapture(str(src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert v.isOpened()
    v.set(cv.CAP_PROP_POS_FRAMES,int(frames[0]))
    arr=np.lib.format.open_memmap(P/'images.npy',mode='w+',dtype='uint8',shape=(len(frames),2,600,740))
    sheet=[]
    for i,f in enumerate(frames):
        ok,x=v.read()
        assert ok and x.shape[:2]==(1200,3840) and int(v.get(cv.CAP_PROP_POS_FRAMES))==f+1
        eyes=[x[410:1010,2820:3560],x[410:1010,900:1640]]
        arr[i]=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in eyes]
        if f%3==0:
            ref=cv.imread(str(root/f'frames/{f//3:04d}.jpg'),0)[164:404,1128:1424]
            err=cv.absdiff(ref,cv.resize(arr[i,0],(296,240),interpolation=cv.INTER_AREA))
            assert err.mean()<7, (f,err.mean())
        if i in np.linspace(0, len(frames) - 1, 12, dtype=int):
            a=arr[i].copy()
            if f>=3721:a=np.minimum(a.astype(float)*4,255).astype(np.uint8)
            for img in a:
                cv.putText(img,str(f),(7,30),0,.7,200,2,16)
                for j in range(0,740,50):
                    for k in range(0,600,50):
                        cv.circle(img,(j,k),1,160,-1)
                    cv.putText(img,str(j),(j,20),0,.4,165,1,16)
                for k in range(50,600,50):cv.putText(img,str(k),(3,k),0,.4,165,1,16)
            sheet.append(np.hstack(a))
    for j in range(4):cv.imwrite(str(P/f'inspect{j}.jpg'),np.vstack(sheet[j*3:(j+1)*3]))
    print(c[3700],r[3700])
if __name__=='__main__':driver()
