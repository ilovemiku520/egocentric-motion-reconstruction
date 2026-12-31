"""Reference object-only corners on switch housing, both native views."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import *
# four front corners near glass bottom, near glass top, near opening top, near opening bottom, rear top two.
from clip_inputs import read_annotations
seed = read_annotations("door.csv", 25, min_rows=4)
F=seed[:,0].astype(int)
obs=seed[:,1:].reshape(-1,2,6,2)
xyz,t,err=st.triangulate((obs[:,0]+off)/2.5,(obs[:,1]+off)/2.5)
w=c[F,None,:]+xyz@r[F].transpose(0,2,1)
if __name__=='__main__':
    for f,p,e in zip(F,w,err):
        print(f,'median',np.median(p[:4],0).round(3),'epi',(e*2.5).round(1),p.round(3))
    print(np.median(w[1:7],0))
