from look import *
from motion import *
import time
with Context() as ctx:
    call(ctx,"start_episode"); r=Robot(ctx,"right"); r.observe()
    t=time.time(); [call(ctx,"g1_fk",joints=r.cmd.tolist()) for _ in range(100)]; print("fk ms",10*(time.time()-t))
    print(call(ctx,"g1_fk",joints=r.cmd.tolist()))
    def rep(tag):
        r.observe(); b=find_ball(r.obs); T=find_table(*cloud(r.obs)[:2])
        print(tag,r.step,"hand",r.pos.round(3),"err",(r.cmd-r.q)[r.active].round(2),"ball",b and b["center"].round(3),"rpy-leg",(r.cmd-r.q)[:12].round(2)[[0,3,4]], "tab", T and (T['z'],T['x_near']))
    rep("init")
    f,p=orient("right",30)
    for pos in [(.2,-.28,.12),(.35,-.25,.12),(.35,-.15,.12)]:
        q=r.ik(np.array(pos),f,p); g=STAND.copy(); g[r.active]=np.array(q["joints"])[r.active]; print("GOAL",pos,q["pos_err_m"],g[r.active].round(2))
        r.send(g,0,50)
        for k in range(8): rep(" "); r.send(g,0,15)
