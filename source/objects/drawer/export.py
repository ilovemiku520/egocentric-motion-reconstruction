"""Fit panel thickness and height from robust radiance boundaries, export physical proxies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from solve import *
from ridge import get
from scipy.ndimage import gaussian_filter1d
import json
d=np.load(P/'fit.npz')
trim,ax,width,pred=(d[key] for key in ('trim','axes','width','pred'))
profile=np.load(P/'profiles.npz')
U,V,Z=ax.transpose(2,0,1)
origin=np.median(trim[:20],0)
extension=st.dot(origin-trim,np.median(V,axis=0))
# Sample diffuse outer and inner boundaries when the drawer is broadly open.
isopen=extension>.16
top=profile['top'][isopen]
outer=np.argmax(np.diff(top[:,:7],axis=1),axis=1)-5.5
inner=np.argmax(np.diff(top[:,12:22],axis=1),axis=1)+6.5
outermm=np.round(np.median(outer))
innermm=np.round(np.median(inner))
thickness=(innermm-outermm)/1000
print('outer, inner offsets mm',np.percentile(outer,[10,50,90]),np.percentile(inner,[10,50,90]),'thickness',thickness)
assert .010<thickness<.020
mid=trim+(innermm+outermm)/2000*V
front=mid-thickness/2*V
# Sample downward from the outer top corner for the low-texture panel-to-carpet transition.
def height_estimate():
    h=np.arange(170,282,2)
    x=np.r_[np.linspace(-.41,-.29,25),np.linspace(.07,.39,57)]*width
    world=front[:,None,None]+x[None,None,:,None]*U[:,None,None]-h[None,:,None,None]*Z[:,None,None]/1000
    proj=uv(world.reshape(len(frames),-1,3)).reshape(len(frames),2,len(h),len(x),2)
    pix=np.array([[get(im[e],a[:,:,0],a[:,:,1]) for e,a in enumerate(pair)] for im,pair in zip(images(),proj)])
    var=np.std(pix,axis=3).mean(1)
    mask=(extension<.04)&(var[:,-1]>var[:,0]+6)
    # First stable carpet texture increase relative to the flat face.
    y=gaussian_filter1d(var[mask],1.,axis=1)
    scores=(y-y[:,0:1])/(y[:,-1:]-y[:,0:1])
    heights=h[np.argmax(scores>.5,axis=1)]
    return heights
heights=height_estimate()
height=round(np.median(heights)/5)*.005
print('height',np.percentile(heights,[10,50,90]),height,len(heights))
rd=thickness/2
center=mid-height/2*Z
a=mid-rd*Z-(width/2-rd)*U
b=mid-rd*Z+(width/2-rd)*U
err=st.mag(pred-obs)
_,_,epi=st.triangulate((obs[:,0]+off)/2.5,(obs[:,1]+off)/2.5)
epi*=2.5
edge=np.clip(D['edge'].mean((1,2))/1.5,0,1)
confidence=.90*D['good'].mean(1)*(.65+.35*edge)*np.exp(-np.mean(np.minimum(err,4)**2,(1,2))/16-np.mean(epi**2,1)/6)
halfsize=np.tile([width/2,thickness/2,height/2],(len(frames),1))
assert np.min(center[:,2]-height/2)>0
assert np.allclose(np.linalg.det(ax),1)
assert np.allclose(st.mag(b-a),width-thickness)
assert np.allclose(.5*(a+b)+rd*Z,center+height/2*Z)
assert np.all(np.isfinite(confidence)) and confidence.max()<=1.
np.savez_compressed(P/'object.npz',frames=frames,a=a,b=b,radius=np.full(len(frames),rd),confidence=confidence,center=center,axes=ax,halfsize=halfsize)
stats={'frames':[int(frames[0]),int(frames[-1])],'n':len(frames),'dimensions_mm_xyz':(2000*halfsize[0]).tolist(),
       'top_outer_inner_mm':[float(outermm),float(innermm)],'height_mm_p10_p50_p90':np.percentile(heights,[10,50,90]).tolist(),
       'height_samples':len(heights),'thickness_samples':int(isopen.sum()),
       'max_open_frame':int(frames[extension.argmax()]),'max_open_m':float(extension.max()),
       'closed_median_shift_mm':((np.median(mid[-18:],0)-np.median(mid[:30],0))*1000).tolist(),
       'endpoint_error_px_p50_p95_max':np.percentile(err,[50,95,100]).tolist(),
       'right_epipolar_px_p50_p95_max':np.percentile(epi,[50,95,100]).tolist(),
       'confidence_min_med_max':np.percentile(confidence,[0,50,100]).tolist(),
       'floor_min_mm':float(np.min(center[:,2]-height/2)*1000)}
print(stats)
(P/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
np.savetxt(P/'measurements.csv',np.c_[frames,extension,mid,confidence,err.reshape(len(frames),4),epi],
           header='source_frame,extension_m,top_x_m,top_y_m,top_z_m,confidence,L_a_px,L_b_px,R_a_px,R_b_px,epi_a_px,epi_b_px',comments='',fmt=['%d']+['%.6f']*11,delimiter=',')
