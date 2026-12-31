"""Audit every delivered frame including intermediate poses. Revert locally when infeasible."""
from kinematics import *
import csv,time,json
def solve(d):
    records=[]
    start=time.time()
    indexes=np.arange(len(d['J']))
    d['repair']=np.zeros(len(indexes),np.uint8)
    for subset in np.array_split(indexes,12):
        bad=guard(d,subset)
        for i,hits in bad:
            assert i%3,'anchors must already have passed'
            who={x[0] for x in hits};a=i-i%3;b=min(a+3,len(indexes)-3)
            left,right=(a,b) if i%3==1 else (b,a)
            method=0
            def attempt():
                # First try each immediately neighboring hand configuration around the interpolated wrist.
                for idx in (left,right):
                    for s in range(2):
                        if not d['status'][idx,s] or not d['status'][i,s]:continue
                        k=8+4*s
                        for inherit in (False,True):
                            prev=d['hands'][i,s].copy();palm=d['J'][i,k+1].copy()
                            old=d['axes'][i,s]
                            basis=d['axes'][idx,s] if inherit else old
                            shape=(d['hands'][idx,s]-d['hands'][idx,s,0])@d['axes'][idx,s]@basis.T
                            d['hands'][i,s]=d['J'][i,k]+shape
                            d['J'][i,k+1]=d['hands'][i,s,[5,9,13,17]].mean(0)
                            if not guard(d,[i]):
                                d['axes'][i,s]=basis
                                for key in ['angles','thumb_cmc','template']:d[key][i,s]=d[key][idx,s]
                                return 2 if inherit else 1
                            d['hands'][i,s]=prev;d['J'][i,k+1]=palm
                # A one-sample partial hold keeps all other joints on their measured trajectories.
                for idx in (left,right):
                    for s in range(2):
                        if d['status'][i,s] and not d['status'][idx,s]:continue
                        k=8+4*s
                        prev=d['hands'][i,s].copy();chain=d['J'][i,k-1:k+2].copy()
                        sh=d['J'][i,k-2]
                        off=sh-d['J'][idx,k-2]
                        d['J'][i,k-1:k+2]=d['J'][idx,k-1:k+2]+off
                        d['hands'][i,s]=d['hands'][idx,s]+off
                        if not guard(d,[i]):
                            for key in ['angles','thumb_cmc','template','method','quality','axes','wrist_method']:d[key][i,s]=d[key][idx,s]
                            d['status'][i,s]=min(1,d['status'][idx,s])
                            return 3
                        d['hands'][i,s]=prev;d['J'][i,k-1:k+2]=chain
                for key in ['J','hands','method','quality','axes','angles','thumb_cmc','template','wrist_method','yaw']:d[key][i]=d[key][left]
                d['status'][i]=np.minimum(1,d['status'][left])
                assert not guard(d,[i])
                return 4
            method=attempt()
            records.append((i,method,' '.join(sorted(who))))
            d['repair'][i]=method
        print(subset[-1],len(records),round(time.time()-start,1),flush=True)
    with open(P/'repairs.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame30','method','before']);w.writerows(records)
    return d
if __name__=='__main__':
    d=dict(np.load(P/'native-raw.npz'))
    solve(d)
    print('repairs',np.unique(d['repair'],return_counts=True))
    np.savez_compressed(P/'pose-tracking.npz',**d)
