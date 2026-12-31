"""Use mesh witnesses to solve residual cross-hand contacts by rigid wrist corrections."""
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import numpy as np,sys,csv
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'landmarks/diagnosis'))
import surfaces as sf
d=dict(np.load(P/'with-rays.npz'))
sf.J=d['J'];sf.H=d['hands'];sf.yaw=d['yaw']
record=np.zeros(d['status'].shape+(3,))
for i in sorted({int(row['frame']) for row in csv.DictReader((P/'qa/rays-hits.csv').open())}):
    if not list(sf.hits(sf.get(i))):continue
    done=False
    for side in np.where(d['status'][i]>0)[0]:
        wrist=sf.H[i,side,0].copy()
        before=sf.H[i,side].copy()
        axes=d['axes'][i,side].T.copy()
        for theta in np.arange(.5,18.,.5):
            for axis in np.concatenate([axes,-axes]):
                change=R.from_rotvec(np.deg2rad(theta)*axis).as_matrix()
                after=(before-wrist)@change.T+wrist
                sf.H[i,side]=after
                if not list(sf.hits(sf.get(i))):
                    d['axes'][i,side]=change@axes.T
                    sf.J[i,9+4*side]=after[[5,9,13,17]].mean(0)
                    record[i,side]=axis*np.deg2rad(theta)
                    print('mesh correction',i,side,theta)
                    done=True
                    break
            if done:break
        if done:break
        sf.H[i,side]=before
    assert done
d['crosshand_rot']=record
np.savez_compressed(P/'pose-palms-final.npz',**d)
