import warnings; warnings.filterwarnings("ignore")
from look import *
from motion import *
with Context() as ctx:
    call(ctx,"start_episode"); r=Robot(ctx,"right"); r.observe(); T=BallTracker(); T.acquire(r.obs)
    side="left" if T.c[1]>0 else "right"; r=Robot(ctx,side); r.observe(); s=1 if side=="left" else -1
    f,p=orient(side,45,0,90)
    def off(dz):
        def t(r): T.update(r.obs); return T.c+np.array([0,0,dz]),f,p
        return t
    up=np.array([.22,s*.27,T.table["z"]+.18]); f1,p1=orient(side,20,0,0)
    r.servo(lambda r:(up,f1,p1),1.2,max_extra=0)
    r.servo(off(.11),1.4,waist=off(0),tol=(.02,8)); r.servo(off(.10),1,max_extra=.6); print(T.c.round(3),r.cmd[WAIST],r.q[WAIST])
    for name,g,tk in [("frozen",0,5),("g.4 t10",.4,10),("g.2 t10",.2,10),("g.1 t10",.1,10),("g.15 t5",.15,5),("g.05 t5",.05,5),("frozen",0,5)]:
        E=[];B=[]
        if name=="frozen":
            for _ in range(40):
                r.send(r.cmd,0,5); r.observe(); T.update(r.obs); E.append(r.pos-T.c-[0,0,.1]); B.append(T.c)
        else:
            def st(r): E.append(r.pos-T.c-[0,0,.1]); B.append(T.c); return False
            r.servo(off(.10),4,max_extra=0,ticks=tk,gain=g,stop=st)
        E=np.array(E)*1000;B=np.array(B)*1000; n=len(E)//2; print(name,"mean",E[n:].mean(0).round(1),"std",E[n:].std(0).round(1),"ball std",B[n:].std(0).round(1), "max",abs(E[n:]).max(0).round(1))
        if name=="frozen": print(E[::4].round(0).tolist())
