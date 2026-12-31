"""Orthographic software renderer for the measured joint sequence. Original parametric meshes.

Adapted from this project's body/world_studio.py. landmarks adds articulated hands.
The renderer uses only locally constructed meshes and no external model assets.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
import numpy as np
import cv2 as cv
from numba import njit
cv.setNumThreads(1)
@njit(cache=True)
def faces(screen,zbuf,verts,norm,tri,col):
    H,W=zbuf.shape
    for f in tri:
        i,j,k=f
        x,y,z=verts[i]
        dx,dy=verts[j,0]-x,verts[j,1]-y
        ex,ey=verts[k,0]-x,verts[k,1]-y
        d=dx*ey-dy*ex
        if d>=-.00001:continue
        xmin=max(0,int(min(x,verts[j,0],verts[k,0])))
        xmax=min(W-1,int(max(x,verts[j,0],verts[k,0])))
        ymin=max(0,int(min(y,verts[j,1],verts[k,1])))
        ymax=min(H-1,int(max(y,verts[j,1],verts[k,1])))
        for row in range(ymin,ymax+1):
            for p in range(xmin,xmax+1):
                b=((p+.5-x)*ey-(row+.5-y)*ex)/d
                c=(dx*(row+.5-y)-dy*(p+.5-x))/d
                a=1-b-c
                if min(a,b,c)<-0.000001:continue
                dep=a*z+b*verts[j,2]+c*verts[k,2]
                if dep<zbuf[row,p]:continue
                zbuf[row,p]=dep
                nx=a*norm[i,0]+b*norm[j,0]+c*norm[k,0]
                ny=a*norm[i,1]+b*norm[j,1]+c*norm[k,1]
                nz=a*norm[i,2]+b*norm[j,2]+c*norm[k,2]
                ao=a*norm[i,3]+b*norm[j,3]+c*norm[k,3]
                diff=max(0.,-.48*nx-.69*ny+.53*nz)
                edge=max(0.,.85*nx-.40*ny-.34*nz)
                spec=max(0.,-.28*nx-.39*ny+.876*nz)**22
                intensity=(.53+.52*diff+.32*edge-.085*ny)*ao
                highlight=23*spec+29*edge*edge+7*(1-nz)**3
                for channel in range(3):
                    screen[row,p,channel]=min(255,max(0,col[channel]*intensity+highlight))
def norm(x):return x/np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1e-8)
def cross(a,b):return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])
def hexcol(s):return np.array([int(s[i:i+2],16) for i in (4,2,0)],float)
white=hexcol('e9eff0'); joints=hexcol('28394c'); dark=hexcol('32455b'); vest=hexcol('597390'); light=hexcol('bbcbd6')
teal=hexcol('11bcaf');orange=hexcol('ff8751')
cache={}
def mesh(profile):
    key=id(profile)
    if key not in cache:
        pr=np.array(profile)
        n=18
        t=np.arange(n)*2*np.pi/n
        c,s=np.cos(t)[None,:],np.sin(t)[None,:]
        z=pr[:,0:1]
        rx,ry=pr[:,1:2],pr[:,2:3]
        array=np.stack([c*rx,s*ry,z+c*0],axis=-1)
        ns=np.cross(np.roll(array,-1,axis=1)-np.roll(array,1,axis=1),np.gradient(array,axis=0))
        nn=norm(ns)
        w=np.concatenate([nn,np.broadcast_to(pr[:,3:4,None],nn.shape[:2]+(1,))],axis=-1)
        tr=[]
        for j in range(len(z)-1):
            for k in range(n):
                a=j*n+k;b=j*n+(k+1)%n
                tr.append((a,b,b+n));tr.append((a,b+n,a+n))
        cache[key]=(array.reshape(-1,3),w.reshape(-1,4),np.array(tr))
    return cache[key]
def ballp():
    a=np.linspace(-1.549,1.549,14)
    return [(np.sin(t),np.cos(t),np.cos(t),1.) for t in a]
ball=ballp()
band=[(-1,.002,.002,.77),(-.98,.92,.92,.82),(-.8,1,1,1),(.8,1,1,1),(.98,.92,.92,.82),(1,.002,.002,.77)]
trunk=[(-.19,.10,.09,.67),(-.07,.135,.097,.88),(.05,.137,.093,.93),(.25,.13,.092,.94),(.45,.138,.10,1),(.60,.151,.113,1),(.76,.17,.116,1),(.86,.179,.111,1),(.94,.184,.099,.97),(1.02,.168,.089,.9),(1.095,.087,.070,.73),(1.12,.02,.02,.64)]
pelvis=[(-.58,.02,.03,.6),(-.45,.134,.096,.78),(-.31,.159,.107,.89),(.12,.167,.114,1.),(.40,.153,.103,1.),(.55,.143,.094,.82),(.58,.012,.012,.75)]
upper=[(-.13,.009,.009,.6),(-.085,.053,.052,.9),(.005,.066,.065,1),(.14,.067,.064,1),(.26,.058,.057,1),(.49,.052,.056,1),(.78,.045,.044,.96),(.897,.041,.042,.83),(.907,.01,.01,.65)]
lower=[(.08,.015,.015,.65),(.105,.043,.044,.81),(.25,.05,.049,1),(.42,.045,.044,1),(.71,.033,.034,1),(.86,.03,.03,.95),(.93,.028,.028,.8),(.95,.006,.006,.71)]
thigh=[(-.05,.021,.021,.62),(.035,.073,.079,.78),(.18,.083,.086,.94),(.36,.079,.081,1),(.69,.059,.063,1),(.85,.052,.055,.95),(.91,.052,.053,.75),(.927,.015,.013,.7)]
shin=[(.065,.019,.019,.72),(.10,.049,.047,.80),(.23,.056,.058,.95),(.40,.054,.063,1),(.55,.044,.052,1),(.79,.032,.037,1),(.938,.031,.033,.8),(.954,.013,.013,.76)]
skull=[(-1,.014,.032,.73),(-.86,.059,.07,.9),(-.51,.082,.094,1),(-.1,.091,.098,1),(.35,.093,.095,1),(.65,.08,.086,1),(.85,.059,.064,1),(.97,.032,.036,1),(1,.003,.003,1)]
visor=[(-1,.02,.03,.7),(-.88,.087,.101,.82),(-.58,.098,.108,1),(.64,.098,.109,1),(.89,.093,.105,1),(1,.016,.02,.71)]
shoe=[(-.38,.006,.006,.67),(-.33,.043,.043,.85),(-.08,.053,.066,1),(.22,.051,.058,.96),(.61,.054,.037,1),(.95,.056,.032,1),(1.16,.042,.027,1),(1.27,.005,.005,.97)]

# Hand radii describe the robot's casing in metres. Every joint centre is
# supplied by the caller, including all four joints along each finger.
segment = [(0.,.01,.01,.66),(.03,.82,.82,.81),(.12,1.,1.,1.),
           (.32,1.,1.,1.),(.86,.91,.91,.98),(.97,.79,.79,.86),(1.,.01,.01,.68)]
fingertip = [(0.,.01,.01,.7),(.025,.82,.82,.84),(.13,.98,.98,1.),
             (.48,.94,.94,1.),(.68,.86,.86,1.),(.87,.67,.67,.98),
             (.964,.38,.38,.96),(1.,.005,.005,.92)]
hand_ball = [(np.sin(t),np.cos(t),np.cos(t),1.) for t in np.linspace(-1.564,1.564,9)]
# Rows of the palm are interpolated from a rounded wrist to the knuckle line.
# Depth, width and occlusion vary along the shell, avoiding four loose rods.
_palm_rows = np.array([
    # Progress to knuckles, additional half-width, thickness, light factor
    (.01,.008,.005,.63),(.13,.020,.014,.76),(.30,.022,.018,.96),
    (.54,.018,.017,1.),(.76,.013,.014,1.),(.88,.011,.012,.98),
    (.95,.009,.010,.91),(.98,.007,.006,.81),(.99,.003,.0001,.70)
],float)
_palm_n = 24
_theta = np.arange(_palm_n)*2*np.pi/_palm_n
_tx = np.cos(_theta)
_ty = np.sin(_theta)
# Rounded rectangular cross section, with flatter broad faces.
_tx = np.sign(_tx)*np.abs(_tx)**.71
_ty = np.sign(_ty)*np.abs(_ty)**.71
_u = (_tx+1.)*1.5
_ix = np.clip(_u.astype(int),0,2)
_frac = (_u-_ix)[:,None]
_palm_tri = np.array([
    tri for j in range(len(_palm_rows)-1) for k in range(_palm_n)
    for a,b in [(j*_palm_n+k,j*_palm_n+(k+1)%_palm_n)]
    for tri in [(a,b,b+_palm_n),(a,b+_palm_n,a+_palm_n)]
])
_palm_ao = np.repeat(_palm_rows[:,3],_palm_n)
_axes = np.eye(3)

def _orthogonal(v):
    return _axes[np.argmin(np.abs(v))]

def _hand_basis(p):
    if p is None or not np.isfinite(p).all():
        return None
    tall = (p[5]+p[9]+p[13]+p[17])*.25-p[0]
    length = float(np.linalg.norm(tall))
    if length < .012:
        return None
    up = tall/length
    across = p[5]-p[17]
    across -= up*(up@across)
    width = float(np.linalg.norm(across))
    # A nearly axial knuckle line occurs in some foreshortened grasps.
    # Stabilize the palm frame from the measured thumb base in those views.
    # The joint positions themselves are never moved.
    if width < .012:
        thumb = p[1]-p[0]
        thumb -= up*(up@thumb)
        across += (.012-width)*norm(thumb)
    if across@across < 1e-10:
        return None
    radial = norm(across)
    # This adjusts casing thickness only. Never stretch a measured chain.
    gauge = float(np.clip(.62*length/.085+.38*width/.055,.65,1.18))
    return radial, up, gauge

def _paint(scene, mat, uv, scl):
    """Share the depth buffer between the body, palms and every finger."""
    zbuf = np.full(scene.shape[:2],-1.e5,dtype='float32')
    def place(shape,o,z,x,dim,color):
        ax = norm(z)
        if ax@ax<.5:
            return
        ay = cross(ax,x)
        if ay@ay<1e-8:
            ay = cross(ax,_orthogonal(ax))
        ay = norm(ay)
        xx = cross(ay,ax)
        r = mat@np.stack((xx,ay,ax),axis=1)
        pos,local,tri = mesh(shape)
        V = (pos*dim)@r.T*scl+uv(o)
        nm = np.empty_like(local)
        nm[:,:3] = norm(local[:,:3]/dim)@r.T
        nm[:,3] = local[:,3]
        faces(scene,zbuf,V,nm,tri,color)

    def palm(p, radial, up, gauge):
        # Keep the curvature across the measured metacarpal heads.
        knuckles = p[[17,13,9,5]]
        edge = (1.-_frac)*knuckles[_ix]+_frac*knuckles[_ix+1]
        t,width,depth = _palm_rows[:,:3].T[:,:,None,None]
        # radial x thickness points from the wrist towards the fingers.
        thick = cross(up,radial)
        vertices = (p[0]+t*(edge-p[0])+
                    gauge*(width*_tx[:,None]*radial+depth*_ty[:,None]*thick))
        around = np.roll(vertices,-1,axis=1)-np.roll(vertices,1,axis=1)
        along = np.gradient(vertices,axis=0)
        normals = norm(np.cross(around,along)).reshape(-1,3)@mat.T
        V = uv(vertices.reshape(-1,3))
        faces(scene,zbuf,V,np.column_stack((normals,_palm_ao)),_palm_tri,white)
    return place,palm

def _articulate(p, basis, color, place, palm):
    radial, up, gauge = basis
    palm(p,radial,up,gauge)
    # Start at the thumb base and at the MCP joints for fingers 2 through 5.
    # The palm has already covered the four metacarpals from the wrist.
    base = p[1]-p[0]
    length = float(np.linalg.norm(base))
    if length>.001:
        place(segment,p[0],base,up,(.014*gauge,.014*gauge,length),light)
    for first,radius in ((1,.0106),(5,.0089),(9,.0092),(13,.0086),(17,.0074)):
        for j in range(3):
            a,b = p[first+j:first+j+2]
            axis = b-a
            distance = float(np.linalg.norm(axis))
            r = radius*gauge*(1.,.88,.79)[j]
            place(hand_ball,a,up,radial,r*.99,joints)
            if distance<.0005:
                continue
            # Expose a narrow dark bearing at each joint. The distal profile
            # closes at the measured tip rather than projecting beyond it.
            gap = min(.53*r,.21*distance)
            start = a+axis*(gap/distance)
            if j==2:
                place(fingertip,start,axis,radial,(r,r,distance-gap),color)
            else:
                place(segment,start,axis,radial,(r,r,distance-1.85*gap),
                      light if j==0 else white)

def _background(w,h):
    y,x = np.ogrid[:h,:w]
    v = .69*((x-w*.52)/w)**2+((y-h*.32)/h)**2
    return np.clip(np.array([250.,249.,246.])[None,None]-
                   np.minimum(v,.73)[:,:,None]*18,0,255).astype(np.uint8)

def _downsample(image,w,h,ss):
    if ss==1:
        return image
    return cv.resize(image,(w,h),interpolation=cv.INTER_AREA)

def render_hand(points, side, w, h, angle=26, tilt=16, ss=1):
    """Render an approximate 3D palm view. The calling film supplies captions.

    points is one (21,3) hand in metres, in MediaPipe order. Use 0 or 'L'
    for the wearer's left and 1 or 'R' for the right. The camera follows the
    palm, with positive angle in degrees toward the thumb and tilt toward
    the fingertips. A missing hand gives a blank panel. Output is uint8 BGR.
    """
    if side in (0,'L','left'):
        sign,color = -1,teal
    elif side in (1,'R','right'):
        sign,color = 1,orange
    else:
        raise ValueError("side must be 0/1 or 'L'/'R'")
    if ss not in (1,2,3,4):
        raise ValueError("ss must be an integer from 1 to 4")
    W,H = int(w*ss),int(h*ss)
    scene = _background(W,H)
    p = None if points is None else np.asarray(points,dtype=float)
    if p is not None and p.shape!=(21,3):
        raise ValueError("points must have shape (21,3)")
    basis = _hand_basis(p)
    if basis is None:
        return _downsample(scene,w,h,ss)
    radial,up,gauge = basis
    q,a = np.radians([tilt,angle])
    front = sign*cross(radial,up)
    direction = front*np.cos(a)+radial*np.sin(a)
    eye = direction*np.cos(q)+up*np.sin(q)
    ex = cross(up,direction)
    ey = cross(ex,eye)
    mat = np.stack((ex,ey,eye))
    wrist = p[0]
    coords = (p-wrist)@mat.T
    # Frame by a mostly fixed metric extent. Enlarge the field of view
    # for a spread hand. Keep a margin around the wrist and every tip.
    lo = np.minimum(coords.min(axis=0)-.014,-.024)
    hi = np.maximum(coords.max(axis=0)+.014,.024)
    mid = .5*(lo+hi)
    span = hi-lo
    scl = min(W/max(.169,span[0]),H/max(.213,span[1]))*.935
    origin = np.array([W*.5,H*.5,0.])-mid*scl
    def uv(x):
        return (x-wrist)@mat.T*scl+origin
    place,palm = _paint(scene,mat,uv,scl)
    place(hand_ball,wrist,up,radial,(.023,.016,.016),joints)
    _articulate(p,basis,color,place,palm)
    return _downsample(scene,w,h,ss)

class Studio:
    def __init__(self,w=704,h=652):
        self.w,self.h=w,h
        self.bg=_background(w,h)

    def render(self,J,yaw,angle=49,tilt=12,ss=1,roll=True,hands=None):
        """One body-style frame plus optional (2,21,3) world-space hands in metres.

        Hands are anatomically left then right. Nonfinite or absent landmarks
        select an unarticulated neutral palm on the corresponding wrist.
        """
        if hands is not None:
            hands=np.asarray(hands,dtype=float)
            if hands.shape!=(2,21,3):
                raise ValueError("hands must have shape (2,21,3)")
        if ss not in (1,2,3,4):
            raise ValueError("ss must be an integer from 1 to 4")
        w,h=int(self.w*ss),int(self.h*ss)
        scene=self.bg.copy() if ss==1 else _background(w,h)
        F=np.array([-np.sin(yaw),np.cos(yaw),0.])
        U=np.array([0.,0.,1.]);X=cross(F,U)
        a=np.radians(angle);q=np.radians(tilt)
        eye=(np.cos(a)*F+np.sin(a)*X)*np.cos(q)+U*np.sin(q)
        ex=norm(cross(U,eye))
        ey=cross(ex,eye)
        mat=np.stack([ex,ey,eye])
        elev=float(np.clip((1.62-J[4,2])*.52,0,.43))
        scl=h*.49*(1+elev*.48)
        center=J[0]*[1,1,0]+U*(.887-elev*.72)+F*(.052+.49*elev)
        orig=np.array([w*.5,h*(.50+.065*elev),0.])
        def uv(x):return (x-center)@mat.T*scl+orig
        base=center*[1,1,0]
        # World-aligned 25 cm tiles follow camera translation only in integer steps.
        tile=np.round(base*4)*.25
        east=np.array([1.,0.,0.]); north=np.array([0.,1.,0.])
        for axis,other in [(east,north),(north,east)]:
            for j in range(-8,9):
                o=tile+axis*(j*.25)
                m=uv(o-1.95*other);n=uv(o+1.95*other)
                cv.line(scene,tuple(m[:2].astype(int)),tuple(n[:2].astype(int)),(221,220,214),1,cv.LINE_AA)
        shadow=np.zeros((h,w),np.uint8)
        for c,ax,ay,d in [(base,.495,.078,18), (J[16]*[1,1,0]+.043*F,.16,.036,45),(J[20]*[1,1,0]+.043*F,.16,.036,45)]:
            v=uv(c)
            cv.ellipse(shadow,tuple(v[:2].astype(int)),(int(ax*scl),int(ay*scl)),0,0,360,d,-1,cv.LINE_AA)
        shadezone=int(.60*h)
        shadow[shadezone:]=cv.GaussianBlur(shadow[shadezone:],(41,41),9)
        cv.subtract(scene,cv.cvtColor(shadow,cv.COLOR_GRAY2BGR),dst=scene)
        place,palm=_paint(scene,mat,uv,scl)
        def blob(o,r,c,axis=U,x=X):place(ball,o,axis,x,r,c)
        def link(profile,a,b,c,x=X):
            z=b-a
            place(profile,a,z,x,(1.,1.,max(.025,float(np.sqrt(z@z)))),c)
        def cuff(a,b,f,r,l,c):
            z=b-a
            place(band,a+z*f,z,X,(r,r,l),c)
        P,sp,C,N,H,T=J[:6]
        f=norm(T-H); Hx=norm(cross(f,U)); Hu=cross(Hx,f)
        link(trunk,P,C,vest)
        place(pelvis,P,.66*U+.34*norm(C-P),X,(1,1,.21),dark)
        # Torso and pelvis are independently oriented.
        # Collar, sensor visor, and chin
        blob(.52*N+.48*H,(.059,.059,.091),joints,H-N)
        place(skull,H,Hu,Hx,(1,1,.127),white)
        place(visor,H+.012*Hu+.005*f,Hu,Hx,(1,1,.038),joints)
        for sign,color,k,l in [(-1,teal,6,14),(1,orange,10,18)]:
            S,E,W,M=J[k:k+4];hip,K,A,foot=J[l:l+4]
            blob(H+.097*sign*Hx+.008*Hu,(.026,.026,.012),dark,Hx,Hu)
            blob(H+.109*sign*Hx+.008*Hu,(.017,.017,.004),color,Hx,Hu)
            blob(H+.103*f+.006*Hu+.028*sign*Hx,(.017,.017,.011),light,f,Hx)
            blob(H+.113*f+.006*Hu+.028*sign*Hx,(.011,.011,.007),dark,f,Hx)
            blob(S,(.069,.071,.067),joints)
            link(upper,S,E,color)
            blob(E,(.045,.044,.046),joints)
            link(lower,E,W,color)
            cuff(E,W,.871,.0325,.012,joints)
            blob(W,.026,joints)
            points=None if hands is None else hands[0 if sign<0 else 1]
            basis=_hand_basis(points)
            if basis is not None:
                _articulate(points,basis,color,place,palm)
            else:
                d=M-W if np.isfinite(M).all() else W-E
                d=norm(d if d@d>1.e-9 else W-E)
                blob(W+.041*d,(.035,.021,.053),light,d,X)
            blob(hip,.067,joints);link(thigh,hip,K,color)
            cuff(hip,K,.165,.086,.020,dark)
            blob(K,.055,joints);link(shin,K,A,color)
            cuff(K,A,.86,.036,.013,dark)
            blob(A,.038,joints)
            # Foot axis follows toe, raised and rolled in swing.
            footaxis=norm((foot-A)*[1,1,0]+U*max(0.,(A[2]-.085)*.26))
            if roll:
                along=(foot-A)*[1,1,0]
                tilt_angle=np.clip(np.arctan2(A[2]-foot[2],np.linalg.norm(along))-np.arctan2(.046,.159),-.14,.5)
                footaxis=norm(along)*np.cos(tilt_angle)-U*np.sin(tilt_angle)
            link(shoe,A-.016*U,A-.016*U+.161*footaxis,dark,cross(footaxis,U))
            sole_up=norm(cross(cross(footaxis,U),footaxis))
            blob(A+.073*footaxis-.055*sole_up,(.056,.125,.024),joints,sole_up,cross(footaxis,U))
        return _downsample(scene,self.w,self.h,ss)

