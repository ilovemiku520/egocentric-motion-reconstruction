"""Use the low-support swing solution with the fitted clearance knee bend directions."""
from pathlib import Path
import numpy as np,sys
here=Path(__file__).resolve().parent
b=dict(np.load(sys.argv[1]));j=b['J'];orig=np.load(here.parent/'landmarks/pose-landmarks.npz')['J']
feet=np.load(sys.argv[2])['J']
stance=np.load(here.parent/'body/pose-body.npz')['stance']
vis=np.load(here.parent/'body/final_cues.npz')['score']
for s in (0,1):
 h=14+s*4
 edits=np.where(np.any(feet[:,h+2:h+4]!=orig[:,h+2:h+4],axis=(1,2)))[0]
 print('LR'[s],edits,vis[edits,:,s,1].max(initial=0))
 assert (stance[edits,s]<.5).all() and (vis[edits,:,s,1]==0).all()
 for i in edits:
    hip,knee,ankle,toe=j[i,h:h+4].copy()
    new=feet[i,h+2]
    if not np.array_equal(ankle,new):
        axis=new-hip;d=np.linalg.norm(axis);axis/=d
        assert d<.895
        pole=knee-hip-axis@ (knee-hip)*axis
        pole/=np.linalg.norm(pole)
        t=(.45**2-.445**2+d*d)/(2*d)
        j[i,h+1]=hip+t*axis+np.sqrt(.45**2-t*t)*pole
    j[i,h+2:h+4]=feet[i,h+2:h+4]
assert np.array_equal(j[:,[16,17,20,21]].reshape(len(j),2,2,3)[stance>=.5],orig[:,[16,17,20,21]].reshape(len(j),2,2,3)[stance>=.5])
np.savez_compressed(sys.argv[3],**b)
