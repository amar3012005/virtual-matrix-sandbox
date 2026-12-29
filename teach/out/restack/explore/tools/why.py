import sys, os
from multiprocessing import Pool
from teach.restack.explore.body import *
from teach.restack.arms import Hands
def one(a):
    f,skill,home=a; w=Hands(); os.makedirs(home,exist_ok=True); bot,mem,s=begin(w,f,home,False,150); T=[]; k=Skill(skill,mem); i=w.pid[N.index(s["part"])]; x,y,z=R.place(s["slot"])
    class L(list):
        def append(self,t):
            q=w.d.xpos[i]; u=w.d.xmat[i][8]; super().append("%s   || TRUE part x%+.0f y%+.0f z%+.0f up%.2f"%(t[:230],1000*(q[0]-x),1000*(q[1]+y),1000*(q[2]-z),u))
    T=L()
    try: r=k.do("import setdown\nout = setdown.main(bot)",bot,T)
    finally: k.close()
    return os.path.basename(f),mem["held"],verdict(w,s),r["out"],[str(t) for t in T]
if __name__=="__main__":
    J=[(os.path.join(OUT,x+".pkl"),os.path.abspath(sys.argv[1]),os.path.join(OUT,"diag",sys.argv[2],os.path.basename(x))) for x in sys.argv[3:]]
    with Pool(5) as P:
        for n,m,v,o,T in P.imap(one,J):
            print("\n==",n,v["why"],v["x"],v["y"],o[-330:])
            i=[k for k,t in enumerate(T) if "press(" in t]
            for t in T[(i[-1] if i else -12):]:
                if "sense()" not in t and "capture(" not in t and "I see" not in t: print("  ",t[:150],t[t.index("||"):] if "||" in t else "")
