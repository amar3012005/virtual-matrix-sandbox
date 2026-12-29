import sys,os
sys.path.insert(0,"code/pick_ball")
import numpy as np, warnings; warnings.filterwarnings("ignore")
import perception as pc
from scipy.optimize import least_squares
d,ref,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); K=[[432.9715,0,320.],[0,432.9715,240.],[0,0,1]]
def ob(n): b=f"{d}/frame_{n:05d}"; return dict(rgb_npy=b+"_rgb.npy",depth_npy=b+"_depth.npy",camera_intrinsics=K,camera_pose_pelvis=np.eye(4),level_from_pelvis=np.eye(3))
o=ob(ref); dd,P,_,_=pc.cloud(o); ch=pc.chroma(np.load(o["rgb_npy"]))
u,v=int(sys.argv[4]),int(sys.argv[5]); col=np.median(ch[v-5:v+5,u-5:u+5],axis=(0,1))
def fit(n,pred):
    o=ob(n); dd,P,_,_=pc.cloud(o); ch=pc.chroma(np.load(o["rgb_npy"]))
    m=(np.linalg.norm(ch-col,axis=-1)<.05)&(np.linalg.norm(P-pred,axis=-1)<.08)&(dd>.1); q=P[m]
    if len(q)<100: return None,len(q)
    m0=q.mean(0); c=m0+m0/np.linalg.norm(m0)*.02
    for _ in range(3):
        c=least_squares(lambda x:np.linalg.norm(q-x,axis=1)-.033,c,loss="soft_l1",f_scale=.002).x; q=q[abs(np.linalg.norm(q-c,axis=1)-.033)<.004]
        if len(q)<50: return None,len(q)
    return c,len(q)
c0,n0=fit(ref,P[v,u]); print("ref",c0.round(3),n0); R=pc.snapshot(ob(ref)); pred=c0
for n in range(ref+1,hi+1,2):
    m=pc.scene_motion(R,ob(n)); 
    if m is None: print(n,"none"); continue
    pred=m[0]@c0+m[1]; c,k=fit(n,pred); print(n,"inliers",m[2],"n",k,"seen-anchor mm (cam x right,y down,z)",None if c is None else (1000*(c-pred)).round(1), "cam moved", (1000*(pred-c0)).round(0))
