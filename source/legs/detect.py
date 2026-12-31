"""First-person toe patch localization. Templates are measured on this clip.
Run from legs/ with decoded frames in ../frames/. Requires numpy and opencv.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import cv2,numpy as np
cv2.setNumThreads(1)
from pathlib import Path
import time
base=Path(__file__).resolve().parent
def read(i):
    return cv2.imread(str(base.parent/'frames'/f'{i:04}.jpg'),0)
# Private template samples in the left view, measured at the toe center.
import sys
sys.path.insert(0, str(base.parent))
from clip_inputs import read_toes
pts = read_toes()
def norm(z):
    z=z.astype(np.float32)
    z-=z.mean(axis=1,keepdims=True)
    return z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-5)
def templates():
    out=[]
    for i,x,y in pts:
        t=read(i)[y-7:y+8,x+768-8:x+768+9]
        out.extend((t.ravel(),t[:,::-1].ravel()))
    return norm(np.stack(out)).T.copy()
def match(frame,ref):
    x0,y0=236,216
    im=frame[y0:470,x0:529]
    lev=cv2.blur(im,(6,4)).astype(np.float32)
    diff=0.46*np.roll(lev,7,axis=0)+0.54*np.roll(lev,-7,axis=0)-lev
    diff[lev>95]=0
    diff[:12]=diff[-12:]=diff[:,:12]=diff[:,-12:]=0
    y,x=np.where((diff>15)&(diff==cv2.dilate(diff,np.ones((9,9),np.uint8))))
    if len(x)==0:return []
    idx=np.argsort(diff[y,x])[::-1][:55]
    x,y=x[idx],y[idx]
    patches=np.lib.stride_tricks.sliding_window_view(im,(15,17))
    xx=(x[:,None]+np.tile([-2,-1,0,1,2],5)).ravel()
    yy=(y[:,None]+np.repeat([-2,-1,0,1,2],5)).ravel()
    p=patches[yy-7,xx-8].reshape(len(xx),-1)
    scores=(norm(p) @ ref).max(axis=1)
    b=cv2.blur(im,(5,3)).astype(np.float32)
    c=b[yy,xx]
    low=b[yy+7,xx]-c
    high=np.maximum(b[yy-5,xx],b[yy-7,xx])-c
    side=np.minimum(b[yy,xx+8],b[yy,xx-8])-c
    scores-=np.clip(32-high,0,100)*.004 + np.clip(70-low,0,100)*.0035 + np.clip(23-side,0,90)*.004 + np.clip(c-65,0,100)*.005
    best=scores.reshape(-1,25).argmax(axis=1)+np.arange(len(x))*25
    xx,yy=xx[best],yy[best]
    # Discount flat background and light spots
    s=scores[best]
    order=np.argsort(s)[::-1]
    keep=[]
    for j in order:
        u,v=xx[j]+x0, yy[j]+y0
        if s[j]<.5:break
        if all((u-a)**2+(v-b)**2>21**2 for a,b,_ in keep):keep.append((u,v,s[j]))
        if len(keep)>=8:break
    return keep
if __name__=='__main__':
    ref=templates()
    out=np.zeros((1503,2,8,3),np.float32)
    start=time.time()
    for i in range(len(out)):
        im=read(i)
        for view in (0,1):
            rows=match(im[:,(1-view)*768:(2-view)*768],ref)
            if rows: out[i,view,:len(rows)]=rows
        if i%300==0: print(i,round(time.time()-start,2),flush=True)
    np.save(base/'raw2.npy',out)
    print('elapsed',time.time()-start)

