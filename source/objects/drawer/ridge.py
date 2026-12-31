"""Localize both ends of the bright drawer trim and its intensity profile."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from init import *
from scipy.ndimage import gaussian_filter1d as gf
from scipy.interpolate import PchipInterpolator
def get(im,x,y):
    return cv.remap(im,x.astype(np.float32),y.astype(np.float32),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def detect(im,ab):
    # Coarse line predictions only. Include a margin to localize actual ends.
    X=np.arange(round(ab[0,0])-28,round(ab[1,0])+29,dtype=float)
    def rail(x):return np.polyval(coef,(x-X.mean())/150)
    coef=np.polyfit((ab[:,0]-X.mean())/150,ab[:,1],1)
    x0,x1=ab[:,0]
    t=(X-x0)/(x1-x0)
    mask=(t>.03)&(t<.97)&((t<.22)|(t>.55))
    img=cv.GaussianBlur(im.astype(np.float32),(9,3),1.5,sigmaY=.75)
    for rng,delta in [(32,1.),(4,.5),(2,.2)]:
        d=np.arange(-rng-6,rng+6.1,delta)
        q=round(5/delta)
        y=rail(X)
        g=get(img,np.broadcast_to(X,(len(d),len(X))),y[None]+d[:,None])
        resp=g[q:-q]-.5*(g[:-2*q]+g[2*q:])-.26*abs(g[:-2*q]-g[2*q:])
        resp*=((g[q:-q]>55)&(g[q:-q]<155))
        z=gf(np.clip(resp,0,55)*mask,4,axis=1)
        if rng==32:
            shift=d[q:-q][np.argmax(gf(z.sum(1),1.2))]
            z*=np.exp(-((d[q:-q,None]-shift)/8)**2)
        k=np.argmax(z,axis=0)
        value=z.max(axis=0)
        obs=y+d[q:-q][k]
        ok=mask&(value>max(4,.34*np.percentile(value[mask],65)))
        coef=np.polyfit((X[ok]-X.mean())/150,obs[ok],2,w=np.sqrt(value[ok]))
    d=np.arange(-18.,19.)
    g=get(im.astype(np.float32),np.broadcast_to(X,(len(d),len(X))),rail(X)[None]+d[:,None])
    # step in appearance at either trim end
    contrast=g[17:20].mean(0)-.5*(g[12:15].mean(0)+g[22:25].mean(0))
    ends=[]
    for s,anchor in [(1,x0),(-1,x1)]:
        idx=np.abs(X-anchor)<24
        ideal=contrast[((X-anchor)*s>12)&((X-anchor)*s<48)]
        med=np.median(ideal)
        z=gf(np.clip(contrast,0,med)/max(med,1),1.1)
        edge=s*(np.roll(z,-2)+np.roll(z,-5)-np.roll(z,2)-np.roll(z,5))
        edge-=.45*((X-anchor)/13)**2
        j=np.argmax(np.where(idx,edge,-100))
        fine=X[j]+.5*(edge[j-1]-edge[j+1])/(edge[j-1]+edge[j+1]-2*edge[j]-1e-7)
        ends.append([fine,rail(fine),edge[j]])
    return np.array(ends),np.median(g[:,ok],axis=1),coef,ok.sum()/mask.sum()
def run():
    prior=PchipInterpolator(seed[:,0],seed[:,1:],axis=0)(frames).reshape(-1,2,2,2)
    table=np.empty((len(frames),2,2,3))
    cols=np.empty((len(frames),2,37))
    curve=np.empty((len(frames),2,3))
    good=np.empty((len(frames),2))
    for i,im in enumerate(images()):
        for e in range(2):
            table[i,e],cols[i,e],curve[i,e],good[i,e]=detect(im[e],prior[i,e])
    np.savez(P/'ridge.npz',obs=table[...,:2],edge=table[...,2],profile=cols,curve=curve,good=good)
    summary(frames[::4],table[::4,:,:,:2])
    for i in range(0,len(frames),10):
        print(frames[i],table[i,:,:,2].round(1).ravel(),good[i].round(2),cols[i].mean(0).round().astype(int))
if __name__=='__main__': run()
