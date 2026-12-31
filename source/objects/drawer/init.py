"""Coarse object-only initialization from image pairs with 50 px grid at native resolution."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
# frame, x0 y0 x1 y1 (left), x0 y0 x1 y1 (right). Bright metallic-looking line at outer lip.
from clip_inputs import read_annotations
seed = read_annotations("drawer.csv", 9)
def summary(F,obs):
    xyz,depth,err=st.triangulate((obs[:,0]+off)/2.5,(obs[:,1]+off)/2.5)
    w=c[F,None,:]+xyz@r[F].transpose(0,2,1)
    for f,point,pair,e in zip(F,w,obs,err):
        direction=point[1]-point[0]
        print(f,'mid',point.mean(0).round(3),'w',round(st.mag(direction),3),'dir',st.unit(direction).round(2),'epi',(e*2.5).round(2))
if __name__=='__main__':summary(seed[:,0].astype(int),seed[:,1:].reshape(-1,2,2,2))
