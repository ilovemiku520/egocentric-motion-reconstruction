"""Profile the top and front faces at physical offsets from the trim."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from solve import *
from ridge import get
def sample():
    fit=np.load(P/'fit.npz')
    ax,trim,width=(fit[key] for key in ('axes','trim','width'))
    im=images()
    def profile(axis,d):
        x=np.r_[np.linspace(-.41,-.29,25),np.linspace(.07,.39,57)]*width
        world=trim[:,None,None]+x[None,None,:,None]*ax[:,None,None,:,0]+d[None,:,None,None]*ax[:,None,None,:,axis]/1000
        proj=uv(world.reshape(len(frames),-1,3)).reshape(len(frames),2,len(d),len(x),2)
        pix=np.array([[get(im[i,e],a[:,:,0],a[:,:,1]) for e,a in enumerate(pair)]for i,pair in enumerate(proj)])
        return np.median(pix,axis=(1,3)),np.std(pix,axis=(1,3))
    a,ss=profile(1,np.arange(-6,26))
    b,sd=profile(2,-np.arange(0,286,5))
    for f in [577,588,597,609,614,628,644,652,668,680]:
        i=f-frames[0]
        print(f,'top -6:26mm',a[i].round().astype(int),'down 5mm steps',b[i].round().astype(int),'std',sd[i].round().astype(int))
    np.savez(P/'profiles.npz',top=a,down=b,top_sd=ss,down_sd=sd)
if __name__=='__main__':sample()
