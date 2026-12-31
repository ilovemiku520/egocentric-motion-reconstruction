"""Estimate independent contact cues from the measured acceleration and head track."""
import os, sys, csv, json
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt,find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent
src=Path(sys.argv[1])
imu=np.loadtxt(next(src.glob('*.imu.csv')),delimiter=',',skiprows=1)
cam=np.loadtxt(next(src.glob('*.cam_index.txt')))[::3]/1e6
cfg=json.loads(next(src.glob('*-calibration.json')).read_text(encoding='utf-8'))['value0']
tcam=cam+cfg['cam_time_offset_ns']*1e-9
sensor=imu[:,0]/1e6
assert np.all(np.diff(sensor)>0) and np.all(np.diff(tcam)>0)
fs=300
t=np.arange(tcam[0],tcam[-1],1/fs)
frame=np.interp(t,tcam,np.arange(len(tcam)))
motion=np.load(HERE.parents[1]/'motion'/'motion_graph.npz',allow_pickle=False)
P=motion['p']; R=motion['R']
assert len(cam)==len(P)
extr=cfg['T_imu_cam'][0]
Q=Rotation.from_quat([extr['q'+k] for k in 'xyzw']).as_matrix()
world=Slerp(tcam,Rotation.from_matrix(R@Q.T))(t)
A=np.column_stack([np.interp(t,sensor,x) for x in imu[:,1:4].T])
g=world.apply(A)
def band(x,l,h):
    return sosfiltfilt(butter(3,[l,h],fs=fs,btype='bandpass',output='sos'),x,axis=0)
def local(x):return np.interp(t,tcam,x)
V=gaussian_filter1d(P,2.6,axis=0,order=1)/np.median(np.diff(tcam))
speed=local(np.linalg.norm(V[:,:2],axis=1))
az=band(g[:,2],.75,7.5)
ac=band(g[:,2],.85,2.65)
# Low-frequency lateral displacement relative to the head's horizontal right axis.
right=world.as_matrix()[:,:,0]
right[:,2]=0
right/=np.maximum(np.linalg.norm(right,axis=1)[:,None],1e-8)
ml=(band(g,.48,1.14)*right).sum(1)
pp=np.column_stack([local(p) for p in P.T])
lat=(band(pp,.48,1.14)*right).sum(1)
turn=local(np.abs(gaussian_filter1d(np.unwrap(np.arctan2(R[:,1,0],R[:,0,0])),1.8,order=1)/np.median(np.diff(tcam))))
transport=gaussian_filter1d(speed,.38*fs)
def score01(x):
    return float(np.clip(x,0,1))
def choose(signal):
    peak,props=find_peaks(signal,height=.52,prominence=1.15,distance=round(.445*fs))
    detections=[]
    for k,i in enumerate(peak):
        if i<fs//2 or i+fs//2>=len(t):continue
        # Local periodicity of the cadence component, with nearby broad-band events.
        length=slice(max(0,i-450),min(len(t),i+450))
        z=ac[length]
        lags=np.arange(142,269,3)
        corrs=[np.dot(z[:-l],z[l:])/(np.linalg.norm(z[:-l])*np.linalg.norm(z[l:])+1e-8) for l in lags]
        m=int(np.argmax(corrs))
        period=lags[m]/fs
        coherence=score01((corrs[m]-.1)/.7)
        gaps=np.diff(peak[max(k-1,0):k+2])/fs
        spacing=sum(np.exp(-.5*((d-period)/.14)**2) for d in gaps)*.5
        amp=score01((props['prominences'][k]-1.1)/3.0)
        rhythm=score01((np.std(z)-.25)/.68)
        travel=score01((transport[i]-.13)/.65)
        if transport[i]<.215 or speed[i]<.115: continue
        if max(coherence,spacing)<.24: continue
        future=slice(i+int(.13*fs),i+int(.36*fs))
        offset=np.mean(lat[future])
        inward=np.mean(ml[future])
        score=(.21*amp+.2*rhythm+.25*travel+.22*coherence+.12*spacing)
        if score<.345: continue
        side=''
        if abs(offset)>.008 and abs(inward)>.17 and inward*offset<0 and turn[i]<.88 and speed[i]>.42 and score>.55:
            side='R' if offset>0 else 'L'
        detections.append(dict(frame=round(float(frame[i]),4),confidence=round(float(score),4),side=side,
            magnitude=round(float(signal[i]),4),prominence=round(float(props['prominences'][k]),4),
            speed=round(float(speed[i]),4),local_correlation=round(float(corrs[m]),4),period_s=round(float(period),4),
            lateral_displacement_m=round(float(offset),5),lateral_acceleration=round(float(inward),4),turn_rad_s=round(float(turn[i]),4)))
    # Isolated movements have no neighbouring cadence cue. Do not interpolate missing steps.
    times=np.array([d['frame'] for d in detections])
    return [row for row in detections if np.sum(abs(times-row['frame'])<9.6)>1]
def write(rows,name,header):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        stream=csv.DictWriter(f,fieldnames=header,extrasaction='ignore')
        stream.writeheader();stream.writerows(rows)
def run():
    rows=choose(az)
    write(rows,'events.csv',['frame','confidence','side'])
    write(rows,'diagnostics.csv',list(rows[0]))
    with (HERE/'events.csv').open() as f:
        check=list(csv.DictReader(f))
    peaks=np.array([float(row['frame']) for row in check])
    conf=np.array([float(row['confidence']) for row in check])
    assert np.all(np.diff(peaks)>0) and np.all((peaks>=0)&(peaks<=len(cam)-1)) and np.all((conf>=0)&(conf<=1))
    print('count',len(rows),'confidence >= .7',int((conf>=.7).sum()),'side labels',sum(bool(x['side']) for x in rows))
if __name__=='__main__':run()
