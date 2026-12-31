"""Rebuild the silent demo from the recording, or draw a 3D pose without the recording."""
import os,sys,subprocess,shutil,math,argparse,time,csv
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d as smooth
from PIL import Image, ImageDraw, ImageFont
from body import Studio
from surface import P, Q, render, frames, skin
cv.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
with np.load(RES/'replay.npz',allow_pickle=False) as f: sim=dict(f)
pads=np.loadtxt(RES/'pads.csv',delimiter=',',skiprows=1)
J=P['J'];hands=P['hands']
W,T=1600,900
BG='#0c141e';INK='#f7f9fb';DIM='#b3c3cf';SLATE='#8399a9';LINE='#324351'
TEAL='#64e4c6';GOLD='#ffb47a';ICE='#55dfe9'
studio=Studio(676,694)
stage=[
(1159,1240,1, '双手握杯','双目相机给出手的位置，手腕带动肘和肩。',28,12),
(425,530,1,'行走与摆臂','结合头部起伏和脚尖观测推断落脚点。彩线记录双脚的移动。',56,15),
(560,675,1,'俯身拉开抽屉','腕部向前移动时，躯干随之降低，膝关节弯曲。',40,10),
(1850,1950,1,'整理袋口','把双手轨迹放回身体坐标系，观察两侧前臂如何配合。',-36,10),
(2770,2880,1,'下蹲取物','腿部离开视野后，利用头和双腕的运动估计下肢姿态。',50,10),
(3110,3190,1,'拉动座椅','保持手臂长度，随手腕位置调整肩部和肘部。',-28,13),
(1214,1274,2,'左手跟踪中断','左手轨迹短暂丢失时，用前后的手形和手臂位置补全关节。',0,0),
(1319,1396,2,'两指捏住木棒','按左右眼图像拟合木棒，再让拇指和食指从两侧靠近棒面。',0,0),
(1361,1362,132,'绕指尖观察','固定同一时刻的手形，转动视角，检查两指与棒面的间隙。',0,0),
(1319,1396,2,'指腹贴合','色块表示距棒面 0.20 mm 以内的皮肤。面积仅描述几何关系。',0,0),
(1319,1396,2,'重力下的夹持','只在开始时放置木棒。手指、摩擦和重力决定之后的运动。',0,0)]
def group(ch):return 0 if ch<6 else 1 if ch<8 else 2 if ch<10 else 3
def count(ch):return (stage[ch][1]-stage[ch][0])*stage[ch][2]
lengths=[sum(count(ch) for ch in range(len(stage)) if group(ch)==q) for q in range(4)]
chapters=['全身姿态','手部轨迹','指腹接触','物理回放']
@lru_cache(None)
def face(n,b):
    name='POSE_FONT_BOLD' if b else 'POSE_FONT'
    default=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/('msyhbd.ttc' if b else 'msyh.ttc')
    return ImageFont.truetype(os.environ.get(name,str(default)),n)
def text(x,y,s,n=23,color=INK,bold=False,align='lm'):
    d.text((x,y),s,font=face(n,bold),fill=color,anchor=align)
def paste(x,y,tile):
    page.paste(Image.fromarray(cv.cvtColor(tile,cv.COLOR_BGR2RGB)),(x,y))
def rule(x,y,u,v,color=LINE,size=1):
    d.line((x,y,u,v),fill=color,width=size)
def mark(x,y,col):
    d.ellipse((x-6,y-6,x+6,y+6),fill=col)
def chip(x,y,msg,c):
    width=int(face(19,True).getlength(msg))+32
    d.rounded_rectangle((x,y,x+width,y+38),radius=7,fill=BG)
    text(x+16,y+18,msg,19,c,True)
def header(ch,k,n):
    global page,d
    page=Image.new('RGB',(W,T),BG);d=ImageDraw.Draw(page)
    # Aligned chapter navigation, each segment has a local playhead.
    for j,t in enumerate([27,15,22]):
        d.rounded_rectangle((54+j*10,51-t/2,59+j*10,51+t/2),radius=2,fill=TEAL)
    text(95,50,'第一视角运动重建',27,INK,True)
    rule(351,39,351,65)
    text(376,51,'柴君亚',21,DIM)
    g=group(ch)
    for j,title in enumerate(chapters):
        x=914+j*168
        text(x+64,50,title,21,TEAL if j==g else SLATE,j==g,'mm')
    rule(54,94,1546,94)
    start=sum(lengths[:g]);span=lengths[g]
    rule(914+g*168,93,1042+g*168,93,LINE,3)
    rule(914+g*168,93,914+g*168+round(128*(n+1-start)/span),93,TEAL,3)
def ease(t):return .5-.5*np.cos(np.pi*t)
def crop(raw,k,ch):
    # Source-camera coordinates stay in their original resolution.
    if ch<6:
        center=np.array([960,620]);width=1800
    elif ch==6:
        center=left[k];width=458
    else:
        center=focus[k];width=317 if ch in [7,10] else 156
    target=np.array([820,512])
    delta=np.array([width,round(width*512/820)])
    pt=np.rint(np.clip(center-.5*delta,0,[1920,1200]-delta)).astype('int32')
    u,v=pt
    cut=raw[v:v+delta[1],u:u+delta[0]]
    pic=cv.resize(cut,tuple(target),interpolation=cv.INTER_AREA if ch<6 else cv.INTER_CUBIC)
    return pic,lambda p:(p+.5-pt)*target/delta-.5
def dots(tile,p):
    for j in range(5):
        chain=p[[0,*range(1+4*j,5+4*j)]].round().astype(np.int32)
        color=[(104,178,255),(230,217,83),(195,233,154),(247,176,194),(215,149,241)][j]
        cv.polylines(tile,[chain],False,(38,26,15),5,cv.LINE_AA)
        cv.polylines(tile,[chain],False,color,2,cv.LINE_AA)
        for point in chain[1:]:
            cv.circle(tile,point,5,(38,26,15),-1,cv.LINE_AA)
            cv.circle(tile,point,3,color,-1,cv.LINE_AA)
def label(k,ch,name,note):
    text(54,146,name,36,INK,True)
    text(874,150,'原片   '+f'{k//1800:02d}:{(k/30)%60:05.2f}',21,DIM,False,'rm')
    text(54,768,note,23,INK)
    rule(54,814,1546,814)
    text(54,851,('左目回投' if ch==6 else '左目原片') if ch!=9 else '右手整体',20,DIM)
    rate='原速回放' if ch<6 else ('定格环视' if ch==8 else '半速回放')
    text(180,851,rate,20,TEAL,True)
    if ch<6:
        text(1546,851,'跟随视角',20,DIM,False,'rm')
        for x,c,s in [(992,TEAL,'左侧肢体'),(1160,GOLD,'右侧肢体')]:
            mark(x,851,c);text(x+20,851,s,20,INK)
    else:
        note=['彩线为左手关节回投，整手缺失时由模型补全。','三维手形与木棒使用同一时刻的估计位置。','木棒按圆柱近似，皮肤和指甲为示意。','上下两排从相反方向观察。面积单位为平方毫米。','实心为双目拟合，虚线为仿真棒轴。'][ch-6]
        text(1546,851,note,20,DIM,False,'rm')
def card(raw,k,ch,s,n):
    start,end,repeat,name,note,angle,tilt=stage[ch]
    i=k-frames[0]
    header(ch,k,n)
    if ch!=9:tile,xy=crop(raw,k,ch)
    if ch<6:
        angle+=16*(ease(s)-.5)
        path=J[max(start,k-38):k+1,[17,21]] if ch==1 else None
        model=studio.render(J[k],P['yaw'][k],angle=angle,tilt=tilt,hands=hands[k],trail=path)
        paste(920,108,model)
    elif ch==6:
        dots(tile,xy(proj[k,0]))
        model=render(0,648,622,yaw=-.55+.8*ease(s),angle=.24,size=.223,side=0,frame=k)
        paste(914,143,model)
        title='整手补全估计' if P['inferred_whole'][k,0] else '左手姿态估计'
        text(1238,769,title,23,GOLD if P['inferred_whole'][k,0] else TEAL,True,'mm')
    elif ch==7:
        model=render(i,650,634,yaw=1.23-.39*ease(s),angle=.12,size=.224)
        paste(909,132,model)
        text(1234,769,'右手与木棒',23,TEAL,True,'mm')
    elif ch==8:
        a=ease(s)
        model=render(i,626,572,view='tip',yaw=-1.12+2.32*a,angle=.13+.15*np.sin(np.pi*a),size=.102-.028*np.sin(np.pi*a),cached=fixed)
        paste(920,166,model)
        text(1233,770,'拇指与食指',23,TEAL,True,'mm')
    elif ch==9:
        verts=skin.mesh(P,k,1,skin.rod_at(k))
        tile=render(i,820,512,yaw=1.06,angle=.09,size=.216,cached=verts)
        for digit,offset,yaw,tilt,sz,col in [(1,137,-1.14,-.33,.038,GOLD),(2,465,1.02,.08,.043,ICE)]:
            side=render(i,622,306,yaw=yaw,angle=tilt,size=sz,view='tip',digit=digit,highlight=True,alpha=.17,cached=verts)
            paste(924,offset,side)
            chip(937,offset+10,('拇指' if digit==1 else '食指')+f'   {pads[i,2+digit]:.1f} mm²',col)
        rule(924,454,1546,454)
    else:
        j=np.argmin(np.abs(sim['time_s']-i/30))
        rod=np.stack([sim['a'][j],sim['b'][j]])
        model=render(i,632,506,yaw=.87,angle=.09,size=.223,sim=rod)
        paste(922,123,model)
        text(932,658,'棒心偏移',20,DIM,True)
        text(1536,658,f'{sim["center_error_mm"][j]:.2f} mm',23,ICE,True,'rm')
        rule(932,742,1536,742)
        y=sim['center_error_mm']
        ids=np.arange(0,j+1,5)
        xy=np.c_[932+604*ids/(len(y)-1),742-55*y[ids]/y.max()]
        if len(ids)>1:d.line([tuple(p) for p in xy],fill=ICE,width=3)
        mark(*xy[-1],ICE)
        text(932,776,'仿真假设    5 克木棒，摩擦系数 0.8',19,DIM)
    paste(54,196,tile)
    label(k,ch,name,note)
    return page
def still(k):
    a=Studio(560,664).render(J[k],P['yaw'][k],angle=39,hands=hands[k])
    if k in frames:
        i=k-frames[0]
        return np.hstack([a,render(i,540,664,yaw=1.12),render(i,540,664,yaw=-.25,view='tip',size=.074)])
    return np.hstack([a,*[render(0,509,664,yaw=.46,angle=.10,size=.22,side=j,frame=k) for j in [0,1]]])
def schedule():
    for ch,(start,end,repeat,*_) in enumerate(stage):
        for k in range(start,end):
            if ch==8:
                for j in range(repeat):yield ch,k,j/(repeat-1),1
            else:yield ch,k,(k-start)/(end-start-1),repeat
def movie(path,dest,test):
    global proj,left,focus,fixed
    os.environ['DATASET']=str(path.resolve())
    sys.path.insert(0,str(ROOT/'source'))
    import stereo as st
    proj=np.stack([(st.project((hands[:,j]-P['cam'][:,None])@P['R'])+.5)*2.5-.5 for j in [0,1]],1)
    left=smooth(proj[:,0].mean(1),2.,axis=0)
    focus=smooth(proj[:,1][:,[4,8]].mean(1),1.25,axis=0)+[14,9]
    fixed=skin.mesh(P,1361,1,skin.rod_at(1361))
    cap=cv.VideoCapture(str(next(path.glob('*.mp4'))),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and int(cap.get(cv.CAP_PROP_FRAME_COUNT))==len(J) and cap.get(cv.CAP_PROP_FPS)==30
    if not test:
        pipe=subprocess.Popen([shutil.which('ffmpeg'),'-nostdin','-loglevel','error','-n','-f','rawvideo',
            '-s',f'{W}x{T}','-pix_fmt','rgb24','-r','30','-i','pipe:0','-an','-c:v','libx264',
            '-preset','veryfast','-crf','20','-threads','2','-filter_threads','1','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    last=-1;n=0;start=time.time()
    for ch,k,t,rep in schedule():
        if test and (k!=[1210,480,625,1907,2826,3154,1247,1355,1361,1355,1393][ch] or (ch==8 and abs(t-.48)>.0039)):
            n+=rep
            continue
        if last!=k:
            if last+1!=k:assert cap.set(cv.CAP_PROP_POS_FRAMES,int(k))
            ok,raw=cap.read()
            assert ok and raw.shape==(1200,3840,3) and int(cap.get(cv.CAP_PROP_POS_FRAMES))==int(k)+1
            if last+1!=k:print('shot',ch,'output',n,'source',k,round(time.time()-start,1),flush=True)
            last=k
        frame=card(raw[:,1920:],k,ch,t,n)
        if test:
            frame.resize((960,540),Image.Resampling.LANCZOS).save(dest/f'shot-{ch}.jpg',quality=95)
        else:
            rgb=frame.tobytes()
            for _ in range(rep):pipe.stdin.write(rgb)
        n+=rep
    cap.release()
    if not test:
        pipe.stdin.close()
        assert pipe.wait()==0 and n==sum(lengths)
        print('frames',n)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--recording',type=Path)
    ap.add_argument('--proof',action='store_true')
    ap.add_argument('--frame',type=int,default=1355)
    a=ap.parse_args()
    if a.recording is None:
        if not 0<=a.frame<len(hands) or a.output.suffix.lower()!='.png' or a.output.exists():ap.error('choose a valid --frame and an unused .png name')
        a.output.write_bytes(cv.imencode('.png',still(a.frame))[1].tobytes())
    else:
        if a.proof and not a.output.is_dir():ap.error('--proof needs an output directory')
        movie(a.recording,a.output,a.proof)
