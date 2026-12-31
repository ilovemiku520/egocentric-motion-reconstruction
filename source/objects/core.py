"""Shared tracking calibration and fixed-length hand model."""
from pathlib import Path
import sys,os,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path[:0]=[str(ROOT),str(ROOT/'tracking')]
from kinematics import arm, Rot, parallel, st, mag, unit, dot, guard
from skeleton import fk
import cv2 as cv
from scipy.ndimage import gaussian_filter1d as gf
cv.setNumThreads(1)
v=dict(np.load(ROOT/'tracking/pose-tracking-30hz.npz'))
J,H,C,R=v['J'],v['hands'],v['cam'],v['R']
def camera(x,k):return (x-C[k])@R[k]
def uv(x,k,e=0):return st.project(camera(x,k),e)
def world(x,k):return C[k]+x@R[k].T
def read(start,end):
    src=cv.VideoCapture(str(next(st.root.glob('*.mp4'))),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert src.get(cv.CAP_PROP_FRAME_COUNT)==len(J) and src.get(cv.CAP_PROP_FPS)==30
    src.set(cv.CAP_PROP_POS_FRAMES,start)
    for k in range(start,end):
        assert int(src.get(cv.CAP_PROP_POS_FRAMES))==k
        ok,im=src.read();assert ok
        yield k,(im[:,1920:],im[:,:1920])
    src.release()
def sample(im,center,w,h):
    l,t=np.rint(np.array(center)*2.5-np.array([w,h])/2).astype(int)
    l=int(np.clip(l,0,1920-w));t=int(np.clip(t,0,1200-h))
    return im[t:t+h,l:l+w].copy(),np.array([l,t],float)
