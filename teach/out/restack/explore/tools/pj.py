import sys, os, numpy as np
from multiprocessing import Pool
from teach.restack.explore.body import *
from teach.restack.arms import Hands, RIGHT
class H(Hands):
    rec=None
    def tick(self):
        super().tick()
        if self.rec is not None and self.steps%10==0:
            h=self.hand_now()[0]; c=self.up_goal[10:]; q=self.encoders()[RIGHT]; i=self.P; p=self.d.xpos[i]
            self.rec.append("  hand %s lean %4.1f push %5.1f part y%+4.0f z%+4.0f | room lo %s hi %s | cmd-q %s pelvis y %.3f"%(np.round(h,3).tolist(),self.lean_hand(),self.arm_push(),1000*(p[1]+self.yy),1000*(p[2]-self.zz),np.round(c-self.lo[RIGHT],2).tolist(),np.round(self.hi[RIGHT]-c,2).tolist(),np.round(c-q,2).tolist(),self.d.qpos[1]))
    def press(self,*a,**k):
        self.rec=["press at %s"%k.get("at")]; r=super().press(*a,**k); self.log.append(self.rec); self.rec=None; return r
def one(f):
    w=H(); w.log=[]; bot,mem,s=begin(w,f,os.path.join(OUT,"diag"),False,150); w.P=w.pid[N.index(s["part"])]; _,w.yy,w.zz=R.place(s["slot"]); k=Skill(sys.argv[1],mem)
    try: k.do("import setdown\nout = setdown.main(bot)",bot,[])
    finally: k.close()
    return os.path.basename(f),verdict(w,s)["why"],w.log[0]
if __name__=="__main__":
    with Pool(4) as P:
        for n,v,L in P.imap(one,[os.path.join(OUT,x+".pkl") for x in sys.argv[2:]]): print("\n==",n,v); print("\n".join(L))
