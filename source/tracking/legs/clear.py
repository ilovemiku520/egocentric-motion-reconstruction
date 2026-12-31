"""Fit a continuous bend plane along the IK circle with fixed upper body and collision penalties."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import *
sys.path.insert(0,str(ROOT/'clearance'))
import clearance as shell
from scipy.optimize import minimize
def model(nodes,s):
    info,pairs,groups=shell.layout()
    active=set(groups['t',s]+groups['l',s]+groups['shoe',s])
    subset=np.array([r for r in pairs if int(r[0]) in active or int(r[1]) in active])
    hands=v['hands'][nodes].copy();valid=v['status'][nodes]>0
    j=J[nodes];neutral=unit(j[:,[9,13]]-j[:,[8,12]])
    wrists=j[:,[8,12]]
    point=wrists+.6*(hands[:,:,[5,9,13,17]].mean(2)-wrists)
    hands[~valid]=wrists[~valid,None]+neutral[~valid,None]*np.linspace(.012,.084,21)[None,:,None]
    point[~valid]=wrists[~valid]+.045*neutral[~valid]
    allpoints=np.concatenate((hands,point[:,:,None]),2).reshape(len(nodes),44,3)
    axis=np.stack((np.cos(v['yaw'][nodes]),np.sin(v['yaw'][nodes]),np.zeros(len(nodes))),axis=1)
    template=np.concatenate((j,allpoints,j[:,[0,2]]-.071*axis[:,None],j[:,[0,2]]+.071*axis[:,None]),1)
    return template,info,subset,axis
def adapted(t,s,target,debug=False):
    k=14+4*s
    src=J[t,k:k+4];p=ik(src,target)
    template,info,pairs,axis=model(t,s)
    template[:,k:k+4]=p
    a=np.arange(-51.,52.,1.5)*np.pi/180
    knees=shell.rotate_joint(template,a,k+1)
    change=knees-src[:,None,1]
    inner=np.sum((knees-src[:,None,0])*axis[:,None],-1)*(2*s-1)
    center=abs(t-(t[0]+t[-1])*.5)
    edge=np.maximum(0.,(center-(len(t)/2-6))/6.)**2
    cost=(mag(change)/.10)**2+(a/.50)**2+(np.clip(.025-inner,0,None)/.020)**2
    pen=[]
    for m in range(len(a)):
        template[:,k+1]=knees[:,m];pen.append(shell.framecost(template,info,pairs))
    pen=np.array(pen).T
    cost+=pen/.002**2
    cost+=edge[:,None]*(a/.025)**2
    path=shell.dp(cost,np.zeros_like(knees),change,np.zeros(len(a)),a)
    u=a[path]
    if debug:
        for m,i in enumerate(t):
            if m%5 and pen[m,path[m]]<.00002:continue
            allowed=np.rad2deg(a[pen[m]<1.e-8])
            print(i,'angle',round(np.rad2deg(u[m]),1),'joint',round(mag(change[m,path[m]])*1000,1),'pen mm',round(np.sqrt(pen[m,path[m]])*1000,1),'acceptable',np.round(allowed[[0,-1]],1) if len(allowed) else 'none')
    return ik(src,target,u),u
if __name__=='__main__':
    out=J.copy()
    for s,t,g,c in anchors(np.load(P/'candidates.npy')):
        k=14+s*4
        out[t,k:k+4],u=adapted(t,s,targets(s,t,g,c),True)
    np.savez_compressed(P/'dp.npz',J=out)

