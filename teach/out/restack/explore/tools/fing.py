import sys, os, numpy as np, mujoco
from multiprocessing import Pool
from teach.restack.explore.body import *
from teach.restack.arms import Hands
class H(Hands):
    on=False; out=None
    def slide(self,*a,**k):
        self.on=k.get("fingers") is not None; self.out=[] if self.on else self.out
        try: return super().slide(*a,**k)
        finally: self.on=False
    def tick(self):
        super().tick()
        if self.on and self.steps%5==0:
            i=self.P; m,d=self.m,self.d; F={}
            for j in range(d.ncon):
                c=d.contact[j]; b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
                if i in (b1,b2):
                    f=np.zeros(6); mujoco.mj_contactForce(m,d,j,f); w=c.frame.reshape(3,3).T@f[:3]; w=w if b2==i else -w; o=m.body(b1 if b2==i else b2).name; e=F.setdefault(o,[np.zeros(3),[]]); e[0]+=w; e[1].append(c.pos[2]-d.xpos[i][2])
            u=d.xmat[i].reshape(3,3)[:,2]; self.out.append("  grip %.2f/%.2f hand(true-part) %s up %s | %s"%(self.h_goal[1],self.h[1],np.round(1000*(d.xpos[self.wr["right"]]-d.xpos[i])).astype(int).tolist(),np.round(u,2).tolist(),"; ".join("%s %s N at z%.0f"%(o.replace("right_hand_","")[:14],np.round(v[0],1).tolist(),1000*np.mean(v[1])) for o,v in F.items())))
def one(f):
    w=H(); bot,mem,s=begin(w,f,os.path.join(OUT,"diag"),False,150); w.P=w.pid[N.index(s["part"])]; k=Skill(sys.argv[1],mem)
    try: k.do("import setdown\nout = setdown.main(bot)",bot,[])
    finally: k.close()
    return os.path.basename(f),verdict(w,s)["why"],w.out
if __name__=="__main__":
    with Pool(4) as P:
        for n,v,L in P.imap(one,[os.path.join(OUT,x+".pkl") for x in sys.argv[2:]]): print("\n==",n,v); print("\n".join(L or []))
