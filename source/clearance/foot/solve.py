"""Resolve only supported small ankle swivels, with global support and image masks."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foot_scan import *
from scipy.optimize import lsq_linear
obs=np.load('body/final_cues.npz')['score'][:,:,:,1].max(axis=1)
N=len(J)
ank=J[:,[16,20]]
speed=np.linalg.norm(np.gradient(ank[:,:,:2],axis=0),axis=-1)
def heading(j):
    delta=j[:,[17,21]]-j[:,[16,20]]
    return np.degrees(np.unwrap(np.arctan2(delta[:,:,1],delta[:,:,0]),axis=0))
def travel(j):
    return (heading(j)-np.degrees(sf.yaw[:,None])+90)%360-180
def peak(x):return float(np.max(np.abs(x)))
def changes(y):
    out=J.copy()
    for i,s in zip(*np.nonzero(y)):
        k=17+4*s
        out[i,k]=rot(J[i,k],J[i,k-1],y[i,s])
    return out
def proposals():
    proposals={}
    for i in targets:
        for s in range(2):
            if stance[i,s]>=.5:continue
            valid=clear_angles(i,s,range(-45,46))
            safe=[x for x in valid if x-1 in valid and x+1 in valid]
            if not safe:continue
            target=min(safe,key=abs)
            proposals[i,s]=target
            print('sweep',i,'LR'[s],min(valid,key=abs),'robust',target,'swing',round(swing[i,s],3))
    return proposals
def smooth(proposals,allow_drift):
    # A low-support drifting ankle is optional. Never alter observed toes.
    mask=(stance<.5)&(obs==0)&((swing>.01)|(allow_drift&(speed>.02)))
    y=np.zeros((N,2))
    for s in range(2):
        central=[i for i,side in proposals if side==s and mask[i,s] and abs(proposals[i,s])<=18]
        active=mask[:,s]&np.isin(np.arange(N),[k for i in central for k in range(i-5,i+6)])
        tt=np.flatnonzero(active)
        if not len(tt):continue
        for t in np.split(tt,np.flatnonzero(np.diff(tt)>1)+1):
            if not any(k in central for k in t):continue
            # Zero extension beyond the eligible run preserves exact anchor frames.
            u=np.pad(np.eye(len(t)),((2,2),(0,0)))
            q=heading(J)[t[0]-2:t[-1]+3,s]
            d1=np.diff(u,axis=0);d2=np.diff(u,n=2,axis=0)
            A=np.vstack([u,d1*1.8,d2*3,d2*2])
            b=np.r_[np.zeros(len(u)+len(d1)+len(d2)),-np.diff(q,n=2)*2]
            low=np.full(len(t),-18.);high=np.full(len(t),18.)
            for n,k in enumerate(t):
                if k in central:
                    goal=proposals[k,s]
                    if goal>0:low[n]=goal
                    else:high[n]=goal
            # Avoid an empty bound when the robust solution lies exactly on the cap.
            fixed=low==high
            z=np.where(fixed,low,0.)
            if not fixed.all():
                fit=lsq_linear(A[:,~fixed],b-A@z,bounds=(low[~fixed],high[~fixed]),method='bvls')
                if not fit.success:raise RuntimeError(fit.message)
                z[~fixed]=fit.x
            if peak(np.diff(np.r_[0.,z,0.]))>9:continue
            y[t,s]=z
    return y
def validate(out,y,allow_drift):
    changed=np.flatnonzero(np.any(y!=0,axis=1))
    assert np.array_equal(np.delete(out,[17,21],1),np.delete(J,[17,21],1))
    assert np.array_equal(out[:,:,2],J[:,:,2])
    assert np.all(y[stance>=.5]==0) and np.all(y[obs>0]==0)
    if not allow_drift:assert np.all(y[~eligible]==0)
    length=lambda b:np.linalg.norm(b[:,[17,21]]-ank,axis=-1)
    err=peak(length(out)-length(J));assert err<1.e-12
    # Since only shoes and soles can change, compare exact triangle hits on every changed frame.
    check=sorted(set(changed.tolist())|set(targets))
    def examine(b):
        prev=sf.J;sf.J=b;hits=set();floors={}
        try:
            for i in check:
                parts=sf.get(i)
                hits.update((i,c,x,z) for c,x,z,*_ in sf.hits(parts))
                floors[i]=1000*min(p[:,2].min() for p,t in parts.values())
        finally:sf.J=prev
        return hits,floors
    products={}
    for name,path in [('landmarks','landmarks/pose-landmarks.npz'),('pass1','clearance/pass1.npz')]:
        if not Path(path).exists():continue
        model=np.load(path);b=model['J']
        assert np.array_equal(b[:,[16,17,20,21]],J[:,[16,17,20,21]])
        edited=b.copy();edited[:,[17,21]]=out[:,[17,21]]
        prev=sf.H,sf.yaw
        try:
            sf.H,sf.yaw=model['hands'],model['yaw']
            hits,ground=examine(b);after,floors=examine(edited)
        finally:sf.H,sf.yaw=prev
        new=after-hits
        assert not new,new
        assert min(floors.values())>0.
        before=sorted({i for i,c,x,z in hits if c=='cross_legs'})
        remaining=sorted({i for i,c,x,z in after if c=='cross_legs'})
        assert before==targets
        products[name]=dict(before=before,remaining=remaining,
            min_z_tested_mm=float(min(floors.values())),new_part_pairs=len(new),
            cleared_pairs=len(hits-after))
    idx=np.nonzero(y)
    rows=[]
    for i,s in zip(*idx):
        rows.append(dict(frame=int(i),side='LR'[s],stance=float(stance[i,s]),swing=float(swing[i,s]),
            cue=float(obs[i,s]),yaw_change_deg=float(y[i,s]),original_relative_deg=float(travel(J)[i,s]),
            candidate_relative_deg=float(travel(out)[i,s]),toe_move_mm=float(1000*np.linalg.norm(out[i,17+s*4]-J[i,17+s*4]))))
    return dict(checks=products,tested=check,changed=rows,anchors_preserved=True,
            max_length_change_mm=1000*err,max_added_step_deg=peak(np.diff(y,axis=0)),
            peak_delta_world_heading_deg=[peak(np.diff(heading(b),axis=0)[np.unique(np.r_[changed-1,changed])]) for b in (J,out)],
            peak_second_difference_deg=[peak(np.diff(heading(b),n=2,axis=0)[np.unique(np.r_[changed-2,changed-1,changed])]) for b in (J,out)])
if __name__=='__main__':
    goals=proposals()
    checks={'sweep':[{ 'frame':i, 'side':'LR'[s], 'clear_with_1deg_margin':a} for (i,s),a in goals.items()]}
    for name,drift in [('result',False),('low_support',True)]:
        y=smooth(goals,drift);out=changes(y)
        summary=validate(out,y,drift)
        checks[name]=summary;print(name,summary['checks'])
        for r in summary['changed']:print(r['frame'],r['side'],round(r['yaw_change_deg'],3),round(r['candidate_relative_deg'],2))
        print('peak step',summary['peak_delta_world_heading_deg'],'peak d2',summary['peak_second_difference_deg'])
        np.savez_compressed(P/(name+'.npz'),J=out)
    (P/'checks.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n',encoding='utf-8')


