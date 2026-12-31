"""Recompute the motion of a free shaft and check the exported trace, without camera input."""
from pathlib import Path
import argparse,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'interaction'))
import dynamic,gravity
import numpy as np
def load(name):
    with np.load(D.parent/'results'/name,allow_pickle=False) as f:return dict(f)
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stress',action='store_true',help='Repeat with lower Coulomb friction coefficients')
    args=cli.parse_args()
    pose=load('pose.npz')
    shaft=load('shaft.npz')
    ref=load('replay.npz')
    ids=shaft['frames']
    np.testing.assert_array_equal(np.flatnonzero(pose['pinch']),ids)
    np.testing.assert_allclose(pose['lengths_mm'],gravity.LENGTHS*1000,atol=1e-9,rtol=0.)
    hand=pose['hands'][ids,1]
    for mu in ([.8,.65,.45,.30] if args.stress else [.8]):
        d=dynamic.test(shaft,hand,friction=mu)
        print('friction',mu,'opposed samples',int(d['opposed'].sum()),'of',len(d['opposed']),
              'median / max centre drift in mm',np.median(d['center_error_mm']),np.max(d['center_error_mm']))
        if mu==.8:
            for k in ('time_s','a','b','center_error_mm','angle_error_deg','endpoint_error_mm','opposed'):
                np.testing.assert_allclose(d[k],ref[k],atol=1.e-6,rtol=1.e-6,err_msg=k)
            print('Nominal replay matches the saved observations.')
    static=gravity.test(shaft,hand,only_pair=True)
    print('retained in short stationary trials',int(static['retained'].sum()),'of',len(ids))
if __name__=='__main__':main()
