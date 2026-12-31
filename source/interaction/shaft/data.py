"""Isolated original stereo crops. Only poses read are the two camera calibration transforms."""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
cv.setNumThreads(1)
P=Path(__file__).resolve().parent
root=P.parents[1]
sys.path.insert(0,str(root))
import stereo as st
objects=np.load(root/'objects/stirrer/object.npz')
objects={k:objects[k][objects['frames']<=1395] for k in objects.files}
F=objects['frames']
assert np.array_equal(F,np.arange(1319,1396))
with np.load(root/'tracking/pose-tracking-30hz.npz') as v:
    C,R=v['cam'][F],v['R'][F]
n=len(F)
a0=((objects['a']-C)[:,None]@R)[:,0]
b0=((objects['b']-C)[:,None]@R)[:,0]
L=float(np.median(st.mag(b0-a0)))
rad=float(np.median(objects['radius']))
def uv(x):
    return np.stack([(st.project(x,e)+.5)*2.5-.5 for e in (0,1)],axis=1)
def world(x):
    return C+(x[:,None]@R.transpose(0,2,1))[:,0]
def unit(x):return st.unit(x)
def ray(uv,e):return st.ray((uv+.5)/2.5-.5,e)
def tri(u):return st.triangulate((u[:,0]+.5)/2.5-.5,(u[:,1]+.5)/2.5-.5)
def norm(x):return st.mag(x)
def dot(x,y):return st.dot(x,y)
O=np.rint(uv(a0)-[65,28]).astype(int)
def data():return np.load(P/'images.npy',mmap_mode='r')
def extract():
    src=next(st.root.glob('*.mp4'))
    cap=cv.VideoCapture(str(src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert cap.isOpened()
    cap.set(cv.CAP_PROP_POS_FRAMES,int(F[0]))
    arr=np.lib.format.open_memmap(P/'images.npy',mode='w+',dtype='uint8',shape=(n,2,160,130,3))
    for i,f in enumerate(F):
        ok,x=cap.read()
        assert ok and x.shape[:2]==(1200,3840) and int(cap.get(cv.CAP_PROP_POS_FRAMES))==f+1
        for e,(j,k) in enumerate(O[i]):
            j+=(1-e)*1920
            arr[i,e]=x[k:k+160,j:j+130]
    cap.release()
    rows=[]
    for i in range(0,n,3):
        s=np.hstack(arr[i])
        cv.putText(s,str(F[i]),(2,18),0,.45,(20,220,245),1,16)
        rows.append(s)
        print(F[i],a0[i].round(3),unit(b0[i]-a0[i]).round(3),'radial',round(dot(unit(b0[i]-a0[i]),unit(a0[i])),3))
    rows+=[np.zeros_like(s)]*2
    cv.imwrite(str(P/'inspect.jpg'),np.vstack([np.hstack(rows[i:i+4]) for i in range(0,len(rows),4)]),[cv.IMWRITE_JPEG_QUALITY,98])
if __name__=='__main__':extract()

