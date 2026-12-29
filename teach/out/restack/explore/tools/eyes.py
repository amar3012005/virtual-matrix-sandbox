import sys, os, glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from gripbench import *
def circ(q,R,near,cap=.012):
    q=q[::max(1,len(q)//400)]; c=np.array(near,float); best=9
    for half,step in ((.07,.006),(.008,.001)):
        a=np.arange(-half,half+1e-6,step); X,Y=np.meshgrid(c[0]+a,c[1]+a,indexing="ij"); d=np.abs(np.hypot(q[:,0,None,None]-X,q[:,1,None,None]-Y)-R); m=np.mean(np.minimum(d,cap),0); i=np.unravel_index(np.argmin(m),m.shape); c=np.array([X[i],Y[i]]); best=float(m[i])
    return c,best
def one(f):
    sys.path.insert(0,AG); import grasp as G, see
    s=pickle.load(open(f,"rb")); w=H(); w.reset(s["seed"],"x",publish=False); b=B.Bot(w,"E"); b.memory=B.restore(w,copy.deepcopy(s)); quiet(b); n=s["part"]; d=b.memory["parts"][n]; P=w.d.xpos[w.pid[N.index(n)]].copy(); foot=np.array(b.memory["foot"]); e=lambda p:"%+4.0f %+4.0f"%tuple(1000*(np.array(p[:2])-P[:2])) if p is not None else "  none"
    g=G.look_again(b,n,d,foot); out=[os.path.basename(f)[:-4],"close",e(foot),"again",e(g)]; hand=np.array(b.sense()["hand"])
    for cam in("down","front"):
        sh=b.capture(cam,"eye_"+cam); Q,C=see.cloud(b,sh,(0,480),(0,640),2); r,g_,bl=C.T; wood=(r>.3)&(bl>.42*r)&(bl<.85*r)&(g_>.68*r)&(g_<.97*r); top=foot[2]
        k=(np.abs(Q[:,0]-see.COLS[d["column"]])<.13)&(Q[:,0]<hand[0]-.03)&(np.hypot(Q[:,0]-foot[0],Q[:,1]-foot[1])<.11)&(Q[:,2]>top+.02)&(Q[:,2]<top+.10)&~wood
        q=Q[k]; 
        if len(q)<40: out+=[cam,len(q),"few"]; continue
        lo,hi=np.percentile(q[:,0],[5,95]); c,m=circ(q[:,:2],.037,foot[:2]); red=(C[k][:,0]>1.8*C[k][:,1]); out+=[cam,len(q),"x range %+.0f..%+.0f"%(1000*(lo-P[0]),1000*(hi-P[0])),"red %.2f"%red.mean(),"circle",e(c),"miss %.1f"%(1000*m)]
        if red.sum()>60: c,m=circ(q[red][:,:2],.037,foot[:2]); out+=["| red circle",e(c),"%.1f"%(1000*m)]
    return " ".join(map(str,out))
if __name__=="__main__":
    with Pool(5) as P:
        for r in P.imap(one,sorted(glob.glob(os.path.join(D,sys.argv[1]+"_*.pkl")))): print(r,flush=True)
