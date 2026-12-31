"""Optional free ankle correction for otherwise unsolved low-observation swings."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from solve import *
def unit(d):return d/np.linalg.norm(d)
def edit(j,i,s,turn,shift,up):
    h=14+s*4
    H,K,A,T=j[i,h:h+4].copy()
    left=unit(np.cross([0.,0.,1.],T-A))
    change=(left*shift*(1-2*s)+np.array([0.,0.,up]))*.001
    a=A+change; length=np.linalg.norm(a-H)
    if length>.892:raise ValueError('ankle beyond reach')
    axis=unit(a-H);pole=K-H-axis@ (K-H)*axis
    t=(.45**2-.445**2+length**2)/(2*length)
    k=H+t*axis+np.sqrt(max(0,.45**2-t*t))*unit(pole)
    j[i,h+1:h+4]=[k,a,rot(T,A,turn*(1-2*s))+change]
def test(j,i):
    old=sf.J;sf.J=j
    try:
        parts=sf.get(i);hits={(c,x,z) for c,x,z,*_ in sf.hits(parts)}
        return hits,min(p[:,2].min() for p,t in parts.values())*1000
    finally:sf.J=old
base=np.load(P/'low_support.npz')['J']
out=base.copy();active=(stance<.5)&(swing>.01)&(obs==0)
sweeps=[];applied=[]
for i in targets:
    if not any(k[0]=='cross_legs' for k in test(base,i)[0]):continue
    for s in range(2):
        if not active[i,s]:continue
        options=[]
        for turn in [0,6,9,12,14,16]:
            for rise in [0,15,30]:
                for shift in [0,10,20,25,30,35,40,45]:
                    b=base.copy()
                    edit(b,i,s,max(turn-1,0),max(shift-2,0),rise)
                    if any(k[0]=='cross_legs' for k in test(b,i)[0]):continue
                    score=(shift/30.)**2+(rise/15.)**2+(turn/12.)**2
                    options.append((score,turn,shift,rise))
                    break
        print('feasible',sorted(options)[:8],flush=True)
        sweeps.append(dict(frame=i,side='LR'[s],options=sorted(options)))
        for score,turn,shift,rise in sorted(options):
            if shift>40 or rise>15 or turn>14:continue
            # Smooth offset with a fixed local peak. Preserve the first reliable samples on both sides.
            ts=np.flatnonzero(active[:,s]&(np.abs(np.arange(N)-i)<=3))
            t=next(z for z in np.split(ts,np.flatnonzero(np.diff(ts)>1)+1) if i in z)
            u=np.pad(np.eye(len(t)),((2,2),(0,0)))
            d=np.diff(u,n=2,axis=0)
            H=u.T@u+2*np.diff(u,axis=0).T@np.diff(u,axis=0)+10*d.T@d
            v=np.linalg.solve(H,(t==i).astype(float));v=v/v[t==i][0]
            # Avoid adding yaw at an already sharp landing. Fit angle separately from lateral offset.
            free=np.abs(np.diff(heading(base)[:,s])[t])<20.
            if not free[t==i].all():continue
            w=np.zeros_like(v)
            w[free]=np.linalg.solve(H[free][:,free],(t[free]==i).astype(float))
            w=w/w[t==i][0]
            b=out.copy()
            for q,r,a in zip(t,v,w):edit(b,q,s,turn*a,shift*r,rise*r)
            if any(test(b,k)[0]-test(base,k)[0] or test(b,k)[1]<0 for k in t):continue
            if any(k[0]=='cross_legs' for k in test(b,i)[0]):continue
            out=b;applied.append(dict(frame=i,side='LR'[s],shift_mm=shift,rise_mm=rise,turn_deg=turn))
            break
changed=np.flatnonzero(np.any(out!=base,axis=(1,2)))
report=dict(sweep=sweeps,applied=applied,changed=changed.tolist())
if len(changed):
    ring=np.unique(np.r_[changed-1,changed,changed+1])
    print('applied',applied,changed,'angles',travel(out)[changed])
    for s in (0,1):
        h=14+4*s
        assert np.array_equal(base[~active[:,s],h:h+4],out[~active[:,s],h:h+4])
        assert peak(np.linalg.norm(np.diff(base[:,h:h+4],axis=1),axis=-1)-np.linalg.norm(np.diff(out[:,h:h+4],axis=1),axis=-1))<1.e-8
    for name,path in [('landmarks','landmarks/pose-landmarks.npz'),('pass1','clearance/pass1.npz')]:
        model=np.load(path);b=model['J'];sf.H=model['hands'];sf.yaw=model['yaw']
        patched=b.copy()
        for n in [16,17,20,21]:
            changed_here=np.any(out[:,n]!=J[:,n],axis=1)
            assert np.array_equal(b[changed_here,n],J[changed_here,n])
            patched[changed_here,n]=out[changed_here,n]
        for side in [0,1]:
            h=14+4*side
            for i in np.flatnonzero(np.any(patched[:,h+2]!=b[:,h+2],axis=1)):
                H,K,A=patched[i,h:h+3]
                axis=unit(A-H);pole=K-H-axis@(K-H)*axis
                length=np.linalg.norm(A-H); t=(.45**2-.445**2+length**2)/(2*length)
                patched[i,h+1]=H+t*axis+np.sqrt(max(0,.45**2-t*t))*unit(pole)
        if name=='pass1':np.savez_compressed(P/'smooth_pass1.npz',J=patched)
        ids=sorted(set(targets)|set(np.flatnonzero(np.any(J!=out,axis=(1,2))).tolist()))
        results=[test(patched,k) for k in ids]
        new=[after-test(b,k)[0] for k,(after,floor) in zip(ids,results)]
        assert not any(new),new
        remaining=[i for i,(h,_) in zip(ids,results) if any(v[0]=='cross_legs' for v in h)]
        report[name]=dict(rechecked=ids,new_crossings=0,remaining=remaining,min_z_mm=float(min(g for h,g in results)))
    for name,k in [('knee',15),('ankle',16),('toe',17)]:
        q=[b[:,[k,k+4]] for b in [base,out]]
        report[name]=dict(peak_change_mm=1000*peak(np.linalg.norm(q[1]-q[0],axis=-1)),
            local_peak_d2_mm=[1000*peak(np.linalg.norm(np.diff(x,n=2,axis=0)[ring-1],axis=-1)) for x in q])
    report['peak_heading_step_deg']=[peak(np.diff(heading(b),axis=0)[ring]) for b in [base,out]]
    print(report['landmarks'],report['pass1'],report['ankle'],report['toe'],report['knee'],report['peak_heading_step_deg'])
    np.savez_compressed(P/'smooth_ik.npz',J=out)
(P/'smooth_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

