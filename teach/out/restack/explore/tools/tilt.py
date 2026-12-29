import sys, os, numpy as np
from multiprocessing import Pool
from teach.restack.explore.body import *
from teach.restack.arms import Hands
class H(Hands):
    log=None
    def ax(self,t):
        i=self.P; p=self.d.xmat[i].reshape(3,3)[:,2]; c,f,n=self.hand_now(); h=np.cross(f,n); h=h*np.sign(h[2]) if abs(h[2])>.3 else h
        d=lambda v: "(%+3.0f %+3.0f)"%(np.degrees(np.arcsin(v[0])),np.degrees(np.arcsin(v[1])))
        self.log.append("%-9s part lean %s  hand lean %s"%(t,d(p),d(h/np.linalg.norm(h))))
    def slide(self,*a,**k):
        if k.get("fingers") is not None: self.ax("opening")
        return super().slide(*a,**k)
    def press(self,*a,**k): self.ax("before"); r=super().press(*a,**k); self.ax("touch %s"%r[0]); return r
def one(f):
    w=H(); w.log=[]; bot,mem,s=begin(w,f,os.path.join(OUT,"diag"),False,150); w.P=w.pid[N.index(s["part"])]; k=Skill(sys.argv[1],mem)
    try: k.do("import setdown\nout = setdown.main(bot)",bot,[])
    finally: k.close()
    return os.path.basename(f),verdict(w,s)["why"],w.log
if __name__=="__main__":
    import glob
    F=[f for d in ("learn_low","learn_top") for n in N for f in sorted(glob.glob(os.path.join(OUT,d,n+"_*.pkl")))[:2]]+[os.path.join(OUT,x+".pkl") for x in ("gate/shock_55001","gate/shock_55002","gate/shock_55003","gate_low/shock_65000","gate_low/shock_65010")]
    with Pool(5) as P:
        for n,v,L in P.imap(one,F,1): print("%-20s %-8s"%(n[:-4],v)," | ".join(L))
