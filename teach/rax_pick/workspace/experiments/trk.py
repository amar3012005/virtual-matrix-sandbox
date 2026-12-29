import warnings; warnings.filterwarnings("ignore")
# offline check of the tracker needs obs records
from look import *
from motion import *
P0,YA,RO,DX,DY,DZ=[float(x) for x in sys.argv[1:7]]; CL=float(sys.argv[7]) if len(sys.argv)>7 else 1.
with Context() as ctx:
    call(ctx,"start_episode"); r=Robot(ctx,"right"); r.observe(); T=BallTracker(); T.acquire(r.obs)
    side="left" if T.c[1]>0 else "right"; r=Robot(ctx,side); r.observe(); s=1 if side=="left" else -1
    print(side,T.c.round(3),"r",T.r,"table",T.table["z"],T.table["x_near"],"col",T.col.round(2),T.spread,T.bg)
    f,p=orient(side,P0,YA,RO); last=[-1]
    def off(dx,dy,dz):
        def t(r):
            if last[0]!=r.obs["rgb_png"]: T.update(r.obs); last[0]=r.obs["rgb_png"]
            return T.c+np.array([dx,-s*dy,dz]),f,p
        return t
    def show(tag):
        c=T.update(r.obs); print(tag,r.obs["rgb_png"][-9:],"ball",c is not None and (c.round(3),T.n),"rel",(r.pos-T.c).round(3),"fq",r.fq.round(2),"tq",r.ft.round(2),"waist",r.cmd[WAIST].round(2),r.q[WAIST].round(2))
    zt=T.table["z"]
    up=np.array([.22,s*.27,zt+.18]); f1,p1=orient(side,20,0,0); V=True
    W=off(DX,DY,DZ)
    r.servo(lambda r:(up,f1,p1),1.2,hand=0,max_extra=0); show("up")
    r.servo(off(DX,DY,DZ+.11),1.4,waist=W,tol=(.02,8)); show("above")
    PRE=float(sys.argv[8]) if len(sys.argv)>8 else 0.
    r.servo(off(DX,DY,DZ+.10),.4,tol=(.006,4),settle=2,max_extra=2,hand=PRE); show("above2")
    r.servo(off(DX,DY,DZ+.01),1.0,max_extra=0,gain=.3)
    print(r.servo(off(DX,DY,DZ),.4,tol=(.005,3),settle=3,max_extra=3,gain=.12)); show("around")
    f0=r.fk(r.cmd)
    for k in range(10):
        r.send(r.cmd,min(CL,PRE+(k+1)*(CL-PRE)/5),5); r.observe(); T.update(r.obs)
        L=r.pos-T.c; print("  c",round(r.hand[0 if side=="left" else 1],2),"rel mm x %.0f in %.0f z %.0f"%(1000*L[0],-s*1000*L[1],1000*L[2]),"n",T.n,"tq",r.ft.round(2),"q",r.fq.round(2))
    show("closed")
    hold=r.pos.copy()
    r.servo(lambda r:(hold+[0,0,.17],f,p),2,verbose=V); show("lift")
    r.servo(lambda r:(hold+[0,0,.17],f,p),2.5,verbose=False); show("hold")
    print(call(ctx,"evaluate"))
