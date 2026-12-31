"""Hand landmarks on wrist-guided oriented crops of the two original stereo views.
Run from the project root. Only numeric TFLite buffers from a pinned Google bundle are used.
"""
import sys,os,subprocess as sp,shutil,zipfile,hashlib,time
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from stereo import *
v=np.load('body/pose-body.npz')
J=v['J'];R=v['R'];cam=v['cam'];n=len(J)
local=(J-cam[:,None])@R
uv=np.stack([project(local,eye) for eye in range(2)],1)
URL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
H='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'
class Model:
    def __init__(self,path):
        import tensorflow as tf
        if path.stat().st_size!=7819105 or hashlib.sha256(path.read_bytes()).hexdigest()!=H:
            raise ValueError('Unexpected hand model')
        with zipfile.ZipFile(path) as z:
            x=z.read('hand_landmarks_detector.tflite')
        assert hashlib.sha256(x).hexdigest()=='6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9'
        self.m=tf.lite.Interpreter(model_content=x,num_threads=1)
        self.m.allocate_tensors()
        self.inp=self.m.get_input_details()[0]['index']
        self.out=[o['index'] for o in self.m.get_output_details()]
        self.count=0
    def call(self,im,center,up,size):
        # The TFLite landmark graph expects fingers roughly upright and RGB samples in [0,1].
        scale=im.shape[1]/768.
        up=unit(up)
        A=np.stack(([-up[1],up[0]],-up),1)
        tr=A*size/224.
        o=center-tr@[111.5,111.5]
        image=cv.warpAffine(im,np.column_stack([tr,o])*scale,(224,224),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        self.m.set_tensor(self.inp,np.asarray(image[None,:,:,::-1],dtype=np.float32)/255.)
        self.m.invoke()
        self.count+=1
        raw,prob,cls,world=[self.m.get_tensor(i).ravel() for i in self.out]
        points=raw.reshape(21,3);coords=world.reshape(21,3)
        xy=points[:,:2]@tr.T+o
        coords[:,:2]=coords[:,:2]@A.T
        return xy,coords-coords[:1],float(prob[0]),float(cls[0])
def crop(i,eye,s):
    k=8+s*4
    w=uv[i,eye,k]; h=uv[i,eye,k+1]
    arm=uv[i,eye,k-1]
    D=mag(local[i,k])
    a=unit(.76*unit(h-w)+.24*unit(w-arm))
    size=float(np.clip(110./max(.2,D),82,246))
    return w,a,size
def proposal(i,eye,s,prev,other=None):
    w,a,size=crop(i,eye,s)
    if not (-15<w[0]<783 and -20<w[1]<524):return
    if other is not None:
        x=other[0]
        offset=uv[i,eye,8+4*s]-uv[i,1-eye,8+4*s]
        yield (x.min(0)+x.max(0))/2+offset,unit(x[[5,9,13]].mean(0)-x[0]),float(np.clip(1.85*np.ptp(x,axis=0).max(),.63*size,1.35*size))
    if prev is not None:
        x=prev[0]
        delta=uv[i,eye,8+4*s]-uv[max(i-1,0),eye,8+4*s]
        handwidth=mag(x[5]-x[17])
        f=unit(x[[5,9,13]].mean(0)-x[0])
        yield (x.min(0)+x.max(0))/2+.77*delta,f,float(np.clip(max(1.77*np.ptp(x,axis=0).max(),3.3*handwidth),.65*size,1.3*size))
    yield w+a*size*.212,a,size
    yield w+a*size*.133,unit(a+[0,-1.4]),size*1.17
def infer(model,i,eye,s,im,prev,other):
    w,a,size=crop(i,eye,s)
    best=None;top=.12
    for center,axis,width in proposal(i,eye,s,prev,other):
        xy,rel,q,h=model.call(im,center,axis,width)
        if q<.19:continue
        error=mag(xy[0]-w)/size
        # A crop can contain both hands. Prefer the anatomically corresponding wrist.
        peer=uv[i,eye,12-4*s]
        if error>.50 or mag(xy[0]-peer)+size*.08<mag(xy[0]-w):continue
        span=np.ptp(xy,axis=0).max()/size
        if not .105<span<1.13:continue
        score=q*np.exp(-2.7*error**2)
        if score>top:
            best=(xy,rel,q,h,score);top=score
        if score>.86:break
    return best
def frames():
    video=next(root.glob('*.mp4'))
    cmd=[shutil.which('ffmpeg'),'-loglevel','error','-nostdin','-threads','2','-f','mov','-protocol_whitelist','file','-i',str(video),'-an','-vf',r'select=not(mod(n\,3))','-fps_mode','passthrough','-filter_threads','1','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
    with sp.Popen(cmd,stdout=sp.PIPE,bufsize=2**24) as dec:
        for i in range(n):
            data=dec.stdout.read(1200*3840*3)
            assert len(data)==1200*3840*3
            yield i,np.frombuffer(data,np.uint8).reshape(1200,3840,3)
        assert not dec.stdout.read(1)
    assert dec.returncode==0
def run():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else P/'models/hand_landmarker.task'
    model=Model(path)
    points=np.zeros((n,2,2,21,2),np.float32)
    rel=np.zeros((n,2,2,21,3),np.float32)
    conf=np.zeros((n,2,2,3),np.float32)
    prev=[[None,None],[None,None]]
    start=time.time()
    for i,im in frames():
        for s in [0,1]:
            other=None
            for eye in [0,1]:
                a=infer(model,i,eye,s,im[:,(1-eye)*1920:(2-eye)*1920],prev[eye][s],other)
                prev[eye][s]=other=a if a is not None and a[-1]>.38 else None
                if a is not None:
                    points[i,eye,s],rel[i,eye,s]=a[:2];conf[i,eye,s]=a[2:]
        if i%100==0:
            print(i,model.count,'views >.5',np.sum(conf[:i+1,:,:,2]>.5,axis=0).tolist(),round(time.time()-start,1),flush=True)
    np.savez_compressed(P/'detections.npz',points=points,rel=rel,conf=conf)
    print('completed',n,model.count,round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
