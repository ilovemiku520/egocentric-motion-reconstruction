"""Native-rate bidirectional image measurements around each palms anchor. No scoring labels."""
import sys, cv2 as cv, numpy as np, time, subprocess, shutil
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parent; sys.path.insert(0,str(ROOT))
import stereo as st
cv.setNumThreads(1)
final='--anchors' in sys.argv
d=dict(np.load(P/'anchors.npz' if final else ROOT/'palms/pose-palms.npz')); j=d['J']; c=d['cam']; r=d['R']; n=len(j)
p=d['hands'].copy(); p[:,:,0]=j[:,[8,12]]
p=np.concatenate([p,j[:,[[7,17,16,9],[11,21,20,13]]]],2)
base=(p-c[:,None,None])@r[:,None]
uv=np.stack([st.project(base,e) for e in (0,1)],1)
def track(frames,init):
    points=init.reshape(-1,2).astype(np.float32).copy()
    hist=np.full((4,len(points),3),np.nan,np.float32)
    good=np.isfinite(points).all(1)&((points>[4,4])&(points<[764,476])).all(1)
    select=np.where(good)[0]
    hist[0,select,:2]=points[select];hist[0,select,2]=1.
    if not len(select):return hist.reshape(4,2,-1,3)
    x=points[select];q=np.ones(len(x));par=dict(winSize=(13,13),maxLevel=3,criteria=(3,14,.015),minEigThreshold=4e-5)
    for k,(a,b) in enumerate(zip(frames,frames[1:]),1):
        y,u,v=cv.calcOpticalFlowPyrLK(a,b,x,None,**par)
        z,m,bad=cv.calcOpticalFlowPyrLK(b,a,y,None,**par)
        ok=u[:,0]*m[:,0]*((y>[3,3])&(y<[765,477])).all(1)
        err=np.linalg.norm(x-z,axis=1)
        conf=ok*np.exp(-np.minimum(30.,(err/1.55)**2+(v[:,0]/26)**2))
        q=np.minimum(q,np.nan_to_num(conf)); hist[k,select,2]=q;hist[k,select,:2]=y
        x=y
    return hist.reshape(4,2,-1,3)
def run():
    src=next(st.root.glob('*.mp4'));cmd=[shutil.which('ffmpeg'),'-nostdin','-v','error','-threads','2','-protocol_whitelist','file','-i',str(src),'-an','-filter_threads','1','-vf','scale=1536:480:flags=area','-pix_fmt','gray','-threads','1','-f','rawvideo','pipe:1']
    assert np.array_equal(d['index'],np.arange(0,4509,3))
    start=time.time();F=np.full((n,2,4,2,p.shape[2],3),np.nan,np.float32);B=F.copy()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,bufsize=2**22) as proc:
        def read():
            x=proc.stdout.read(480*1536)
            return np.frombuffer(x,np.uint8).reshape(480,1536)
        last=read()
        for i in range(n):
            frames=[last,read(),read()]
            if i<n-1:last=read()
            frames.append(last if i<n-1 else frames[-1])
            for e in range(2):
                eye=[a[:,768*(1-e):768*(2-e)].copy() for a in frames]
                F[i,e]=track(eye,uv[i,e])
                if i<n-1:B[i,e]=track(eye[::-1],uv[i+1,e])[::-1]
            if i%200==0:print(i,round(time.time()-start,1))
        assert not proc.stdout.read(1); assert proc.wait()==0
    np.savez(P/('measured.npz' if final else 'tracks.npz'),f=F,b=B,seed=uv)
    print('done',n,'time',time.time()-start)
if __name__=='__main__':run()
