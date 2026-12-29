"""Run the live controller; compare the anchored prediction (reference held for many frames) with the seen ball."""
import warnings; warnings.filterwarnings("ignore")
from look import *
import perception, controller
O=perception.BallTracker.update; R0={}
D=[]
def up(self,obs):
    if obs["rgb_npy"]==R0.get("last"): return O(self,obs)
    R0["last"]=obs["rgb_npy"]; c=O(self,obs)
    if c is not None:
        if "ref" not in R0: R0.update(ref=perception.snapshot(obs),c=c.copy(),n=0)
        else:
            m=perception.scene_motion(R0["ref"],obs); R0["n"]+=1
            if m: D.append([R0["n"],*(1000*(m[0]@R0["c"]+m[1]-c)),*(1000*(R0["c"]-c)),m[2]])
            else: print("no anchor")
            if R0["n"]>=12: del R0["ref"]
    return c
perception.BallTracker.update=up; controller.BallTracker.update=up
import time
with Context() as ctx:
    call(ctx,"start_episode"); t=time.time(); G=controller.held; print(controller.main(ctx)); print("wall",time.time()-t); print(call(ctx,"evaluate"))
D=np.array(D); np.set_printoptions(suppress=True,linewidth=150); print(D[:40].round(0)); print("anchor err med/max",np.median(abs(D[:,1:4]),0),abs(D[:35,1:4]).max(0),"stale",np.median(abs(D[:,4:7]),0),abs(D[:35,4:7]).max(0))
