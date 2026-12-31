from contact_scene import *
def run():
    data=dict(np.load(D/'pads.npz'));targets=[];weights=[];pics=[]
    for i,(k,ims) in enumerate(read(1319,1396)):
        q=[];wt=[];row=[]
        for e,im in enumerate(ims):
            wood=data['raw'][i,e]
            toward=unit(wood[2:4]-wood[:2])
            outer=np.array([toward[1],-toward[0]])
            scale=wood[4]
            center=(data['q'][i,e]+.5)*2.5-.5-toward*scale
            positions=np.arange(-1.7,1.85,.05)
            samples=center+scale*(outer*positions[:,None,None]+toward*np.linspace(-.85,.7,13)[None,:,None])
            patch=cv.remap(im,samples.astype(np.float32),None,cv.INTER_LINEAR).astype(float)
            b,g,r=np.moveaxis(patch,-1,0)
            skin=(r>g+11)&(r>b+8)&(r>50)&(g-b<17)
            supported=skin.mean(1)
            l=float(supported[positions<-.65].max());right=float(supported[positions>.7].max())
            # If there is no pink continuation left of the shaft, don't extend an inferred index into exposed background.
            absent=np.clip(1-l*1.6,0,1)
            conf=absent*np.clip((right-.32)/.4,0,1)
            # Interior finger centre on the side with connected skin. This is a silhouette bound, not a measured joint.
            target=center+outer*.70*scale
            q.append((target+.5)/2.5-.5);wt.append(conf)
            if i%7==0:
                cut,origin=sample(im,center/2.5,116,124)
                cv.circle(cut,tuple(np.rint(target-origin).astype(int)),5,(255,250,85) if conf>.5 else (140,140,140),1,16)
                row.append(cut)
        if row:pics.append(np.hstack(row))
        targets.append(q);weights.append(wt)
    pics.append(np.zeros_like(pics[0]))
    cv.imwrite(str(D/'visibility.jpg'),np.vstack([np.hstack(pics[j:j+4]) for j in range(0,len(pics),4)]))
    weights=gf(np.array(weights),1.45,axis=0)
    print(np.round(weights[::5],2).T)
    np.savez(D/'visibility.npz',q=np.array(targets),weight=weights)
if __name__=='__main__':run()
