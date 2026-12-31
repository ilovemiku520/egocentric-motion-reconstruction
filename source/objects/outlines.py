"""Extract upward-facing finger contours in native source images of the flat reach and lever."""
from physical import *
def outlines(o):
    F=o['frames'];s=o['side'];scene=o['scene'];allp=[];sheet=[]
    for i,(k,ims) in enumerate(read(int(F[0]),int(F[-1])+1)):
        pair=[]
        for e,im in enumerate(ims):
            tip=uv(H[k,s,4::4],k,e)*2.5
            crop,origin=sample(im,tip[2]/2.5,176,158)
            bg,gn,rd=cv.split(crop.astype(np.int16))
            mask=(rd-gn>6)&(rd-bg>8)&(rd>49)
            if scene=='drawer':mask=(rd-gn>11)&(rd-bg>8)&(rd>106)&(bg>72)&(gn-bg<21)
            mask=cv.morphologyEx(mask.astype('uint8'),cv.MORPH_OPEN,np.ones((4,4),np.uint8))
            result=[]
            for j in [1,2,3]:
                x,y=np.rint(tip[j]-origin).astype(int)
                top=max(y-50,1);bottom=min(157,y+39)
                cols=np.arange(max(1,x-9),min(175,x+10))
                band=mask[top:bottom,cols]
                valid=(band.max(0)>0)&(band[0]==0)&(band.sum(0)>10)
                if valid.sum()<5:result.append([0.,0.,0.]);continue
                limits=top+band.argmax(0)[valid]
                last=np.quantile(limits,.25)
                good=limits<=last+5
                a=cols[valid][good].mean();b=last+5
                result.append([a+origin[0],b+origin[1],min(1.,valid.sum()/14)])
                cv.circle(crop,(round(a),round(b)),3,[(0,242,255),(255,255,0),(0,125,255)][j-1],-1,cv.LINE_AA)
            pair.append(result)
            if i%10==5 and e==0:
                cv.putText(crop,str(k),(3,16),0,.5,(255,230,22),1,16);sheet.append(crop)
        allp.append(pair)
    cv.imwrite(str(P/scene/'contours.jpg'),np.hstack(sheet))
    data=np.array(allp);q=data[...,:2]/2.5;conf=data[...,2]
    np.savez(P/scene/'contours.npz',q=q,w=conf)
if __name__=='__main__':
    for scene in ('drawer','door','handle'):outlines(load(scene))
