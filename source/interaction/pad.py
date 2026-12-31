"""Track the junction of exposed wood and the pad from both perspectives."""
from contact_scene import *
from scipy.ndimage import median_filter
def process():
    raw=np.load(P/'stirrer/detections.npy')[F-1296]
    valid=np.isfinite(raw[:,0,0]);rows=[];allp=[];allw=[]
    for e in range(2):
        for j in range(5):raw[:,e,j]=np.interp(F,F[valid],raw[valid,e,j])
    for i,(k,ims) in enumerate(read(int(F[0]),int(F[-1])+1)):
        pair=[];coords=[];weights=[]
        for e,im in enumerate(ims):
            x=raw[i,e];a,b=(x[:4].reshape(2,2)+.5)*2.5-.5;l=mag(b-a);axis=unit(b-a)
            side=np.array([axis[1],-axis[0]]);w=x[4]
            # Search for the transition from yellow wood to pink skin, in the central shaft.
            step=np.arange(-16.,21.,.5)
            samples=b+axis*step[:,None,None]+side*np.linspace(-.27,.27,9)[None,:,None]*w
            patch=cv.remap(im,samples.astype(np.float32),None,cv.INTER_LINEAR).astype(float)
            B,G,Rd=gf(np.median(patch,axis=1),1.7,axis=0).T
            chroma=G-.5*(B+Rd)
            level=chroma+.2*G
            score=level[:-10]-level[10:]-.07*step[5:-5]**2
            j=5+score.argmax();offset=step[j]
            confidence=np.clip((level[j-5]-level[j+5])/35,.2,1.)*(1 if valid[i] else .18)
            # Place the joint within the pad, just inside its leading contour.
            pt=b+axis*(offset+.56*w)+.08*w*side
            coords.append(pt);weights.append(confidence)
            if i%6==0:
                crop,origin=sample(im,(a+b)/5,138,148);crop=cv.resize(crop,(207,222),interpolation=cv.INTER_CUBIC)
                def uvv(p):return tuple(np.rint((p-origin+.5)*1.5-.5).astype(int))
                cv.circle(crop,uvv(pt),5,(134,255,252),1,16)
                cv.line(crop,uvv(b+axis*offset-side*w*.5),uvv(b+axis*offset+side*w*.5),(255,244,55),1,16)
                cv.putText(crop,str(k),(4,17),0,.46,(194,240,255),1,16);pair.append(crop)
        if pair:rows.append(np.hstack(pair))
        allp.append(coords);allw.append(weights)
    rows.append(rows[-1])
    cv.imwrite(str(D/'pads.jpg'),np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)]))
    allp=np.stack(allp);allw=np.stack(allw)
    q=(allp+.5)/2.5-.5
    xyz,z,resid=st.triangulate(q[:,0],q[:,1])
    print('epipolar',np.percentile(resid,[25,50,90]),'range',np.percentile(z,[0,50,100]),'confidence',allw.mean())
    np.savez(D/'pads.npz',q=q,wt=allw,raw=raw,stereo=xyz)
if __name__=='__main__':process()
