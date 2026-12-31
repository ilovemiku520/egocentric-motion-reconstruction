from object_fit import *
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def assemble():
    d={k:x.copy() for k,x in v.items()}
    d['object_id']=np.zeros(len(J),np.int8);d['contact_weight']=np.zeros(len(J))
    d['object_blend']=np.zeros(len(J))
    log={}
    for ii,scene in enumerate(scenes):
        o=load(scene);F=o['frames'];s=o['side'];j=6+s*4
        candidates=[]
        for num in range(3):
            z=dict(np.load(P/scene/f'seed{num}.npz'));out=construct(o,z['p'],z['alpha'])
            gap,kick,count=probe(o,out['hands'])
            err=np.maximum(0,-gap)
            assert np.allclose(z['gap'],gap)
            score=float(z['energy']+65*np.mean(np.sum(err**2,axis=(1,2)))+180*np.mean(kick**2))
            candidates.append(dict(seed=num,energy=float(z['energy']),score=score,overlap=int((err.max((1,2))>3).sum()),kick=float(kick.max())))
        info=min(candidates,key=lambda x:x['score']);kind=info['seed']
        z=dict(np.load(P/scene/f'seed{kind}.npz'));p=z['p'];alpha=z['alpha']
        d['contact_weight'][F]=z['active']
        # If we first see the object during a grip, blend the pose changes into the preceding motion.
        if alpha[0]>.9:
            extra=np.arange(F[0]-7,F[0]);assert np.all(v['status'][extra,s])
            a0=np.c_[v['angles'][extra,s].reshape(len(extra),25),v['thumb_cmc'][extra,s]]
            diff=p[0,6:]-np.r_[v['angles'][F[0],s].flatten(),v['thumb_cmc'][F[0],s]]
            a0=np.minimum(np.maximum(a0+diff,np.r_[lo.flatten(),np.radians([-23,-17])]),np.r_[hi.flatten(),np.radians([22,23])])
            p=np.vstack([np.c_[np.tile(p[0,:6],(len(extra),1)),a0],p])
            alpha=np.r_[.5-.5*np.cos(np.pi*np.arange(1,8)/8),alpha]
            F=np.r_[extra,F];o['frames']=F
        def apply():
            out=construct(o,p,alpha)
            update(d,o,out,np.ones(len(F),bool))
        apply()
        bad=guard(d,F)
        initial=bad.copy()
        for frac in [.83,.6,.4,.2,0]:
            if not bad:break
            mask=np.isin(F,[r[0] for r in bad])
            alpha[mask]=np.minimum(alpha[mask],frac)
            apply()
            bad=guard(d,F[mask])
        print(scene,kind,'mesh',len(initial),str(initial)[:140],'remain',len(bad))
        assert not bad
        # Keep unmodified timestamps byte-for-byte identical at the numerical array level.
        update(d,o,{k:(v[k][F,j:j+4] if k=='J' else v[k][F,s]) for k in ['J','hands','angles','thumb_cmc','axes']},alpha==0.)
        d['object_id'][F[alpha>0]]=ii+1;d['object_blend'][F]=alpha
        log[scene]=dict(seed=kind,candidates=candidates,initial_crossings=initial,active=int((alpha>0).sum()),object_sha256=digest(P/scene/'object.npz'))
    path=P/'pose-objects.npz'
    np.savez_compressed(path,**d)
    log['pose_sha256']=digest(path);log['baseline_sha256']=digest(ROOT/'tracking/pose-tracking-30hz.npz')
    log['algorithm']={f:digest(P/f) for f in ['core.py','physical.py','outlines.py','object_fit.py','assemble.py']}
    (P/'selection.json').write_text(json.dumps(log,indent=2))
    print(path,log['pose_sha256'],np.count_nonzero(d['object_id']))
if __name__=='__main__':assemble()
