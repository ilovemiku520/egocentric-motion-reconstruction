from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HERE=Path.cwd()
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from stereo import project,ray,triangulate,unit,mag,base,intr
v=np.load(ROOT/'tracking/pose-tracking-30hz.npz',allow_pickle=False)
R,C=v['R'],v['cam']
start,stop=3750,3931
x0,y0=450,300
W,H=660,510
source=next(Path(os.environ['DATASET']).glob('*.mp4'))
if __name__=='__main__':
    print(intr,base)
    cap=cv.VideoCapture(str(source),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    if not cap.set(cv.CAP_PROP_POS_FRAMES,start):
        raise RuntimeError("Cannot seek to first handle frame")
    print(cap.get(cv.CAP_PROP_POS_FRAMES),cap.get(cv.CAP_PROP_FRAME_WIDTH))
    data=np.lib.format.open_memmap('images.npy',mode='w+',dtype='u1',shape=(stop-start,2,H,W,3))
    for j in range(stop-start):
        ok,img=cap.read()
        assert ok and round(cap.get(cv.CAP_PROP_POS_FRAMES))==start+j+1
        for eye in (0,1):
            x=x0+(1-eye)*1920
            data[j,eye]=img[y0:y0+H,x:x+W]
        if j in (15,78,150):
            ref=cv.imread(str(ROOT/'frames'/f'{(j+start)//3:04d}.jpg'))
            reduced=cv.resize(img,(1536,480),interpolation=cv.INTER_AREA)
            print(j+start,'resized intensity MAE',np.abs(ref.astype('f')-reduced).mean())
    cap.release()
    data.flush()
    shots=[]
    for j in range(0,180,9):
        im=data[j,0]
        px=cv.resize(im,(330,255))
        cv.putText(px,str(j+start),(8,24),0,.65,(0,255,255),1)
        shots.append(px)
    cv.imwrite('scout.jpg',np.vstack([np.hstack(shots[j:j+4]) for j in range(0,20,4)]))

