"""slip.py SKILL room... : where the part sits in the hand, second by second (true physics), and which links press on it"""
import sys, os, json, numpy as np, mujoco
from multiprocessing import Pool
from teach.restack.explore.body import *
from teach.restack.arms import Hands
class H(Hands):
    P=None; log=None
    def tick(self):
        super().tick()
        if self.P is None or self.steps%getattr(self,'every',25): return
        m,d,i=self.m,self.d,self.P; k=self.d; c,f,n=self.hand("right",d); u=d.xmat[i].reshape(3,3)[:,2]; o=d.xpos[i]+.055*u-c; F={}
        for j in range(d.ncon):
            q=d.contact[j]; a,b=m.geom_bodyid[q.geom1],m.geom_bodyid[q.geom2]
            if i in (a,b):
                g=np.zeros(6); mujoco.mj_contactForce(m,d,j,g); w=m.body(a if b==i else b).name.replace("right_hand_","").replace("_link",""); e=F.setdefault(w,[0,0.,[]]); e[0]+=1; e[1]+=g[0]; e[2].append(float((q.pos-d.xpos[i])@u))
        self.log.append(dict(hx=(1000*c).round().tolist(),px=(1000*d.xpos[i]).round().tolist(),t=self.steps*B.DT,ax=1000*float(o@u),fw=1000*float(o@f),pa=1000*float(o@n),up=float(u[2]),tilt=float(np.degrees(np.arccos(np.clip(abs(u@np.cross(f,n)),0,1)))),F={k:(v[0],round(v[1],1),round(1000*np.mean(v[2]))) for k,v in F.items()}))
def one(a):
    f,skill=a; w=H(); bot,mem,s=begin(w,f,os.path.join(OUT,"diag","slip"),False,150); w.P=w.pid[N.index(s["part"])]; w.log=[]; k=Skill(skill,mem)
    try: r=k.do("import setdown\nout = setdown.main(bot)",bot,[])
    finally: k.close()
    P=w.P; w.P=None; L=w.log; v=verdict(w,s); return os.path.basename(f)[:-4],mem["held"],v["why"],L
if __name__=="__main__":
    with Pool(5) as P: A=P.map(one,[(os.path.join(OUT,x+".pkl"),os.path.abspath(sys.argv[1])) for x in sys.argv[2:]],1)
    json.dump(A,open(os.path.join(OUT,"diag","slip.json"),"w"))
    fm=lambda e:"%5.0f %4.0f %4.0f tilt%3.0f"%(e["ax"],e["fw"],e["pa"],e["tilt"])
    for n,h,v,L in sorted(A,key=lambda a:a[2]):
        t0=L[0]["t"]; hold=[e for e in L if len(e["F"]) and not set(e["F"])<={"world"}]; U=[e for e in hold if e["up"]>.9]; q=U[0] if U else hold[-1]
        print("%-14s %-8s start %s %s | upright at %4.1f s %s | last %s"%(n,v,fm(L[0]),L[0]["F"],q["t"]-t0,fm(q),fm(hold[-1])))
