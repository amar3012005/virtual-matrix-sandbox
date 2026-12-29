"""pickslip.py SKILLDIR PART seed... : the whole pick-up and walk to the numbered rack, with the true place of the part in the hand after every move"""
import sys, os, copy, numpy as np
SK=os.path.abspath(sys.argv[1]); sys.path.insert(0,SK)
from multiprocessing import Pool
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__))))
from slip import H
from teach.restack import robot as B, room as R
from teach.restack.explore.moments import N
AG=os.path.join(os.path.dirname(os.path.abspath(B.__file__)),"agent","skill")
def one(a):
    seed,n=a; sys.path.append(AG); import find_all, grasp, putdown, see
    w=H(); w.reset(seed,"x",publish=False); b=B.Bot(w,"M"); T=[]; b.bookmark=lambda *a,**k:None
    b.recall=lambda *a,**k:[]; b.remember=lambda *a,**k:None; b.note=lambda t:T.append("   -- "+str(t))
    try: b.tuck(); find_all.survey(b)
    except Exception as x: return seed,"survey "+repr(x)[:80],T
    slot=w.L["want"].index(N.index(n)); h=slot//3; w.P=w.pid[N.index(n)]; w.log=[]
    def wrap(f):
        g=getattr(b,f)
        def r(*a,**k):
            o=g(*a,**k); e=w.log[-1] if w.log else None; T.append("%6.1f %-9s %-46s"%(w.steps*B.DT,f,str([np.round(x,2).tolist() if hasattr(x,'__len__') and not isinstance(x,str) else x for x in a])[:46])+("" if e is None else "ax%4.0f fw%4.0f pa%4.0f tilt%3.0f up%5.2f %s"%(e["ax"],e["fw"],e["pa"],e["tilt"],e["up"],{k:v[1] for k,v in e["F"].items()} if set(e["F"]) else ""))); return o
        return r
    for f in ("reach","tuck","close_at","wait","go","swing","grip"): setattr(b,f,wrap(f))
    w.limit=w.steps+9000
    try:
        ok=grasp.pick(b,n,tries=4); T.append("PICK %s %s"%(ok[0],ok[1]))
        if ok[0]:
            for _ in range(3):
                off,_w=grasp.walk_up(b,[see.COLS[slot%3],putdown.DEEP[h] if hasattr(putdown,"DEEP") else putdown.AIM_Y[h],see.TOP[h]],h,putdown.RIGHT,-1)
                if off<.11: break
    except RuntimeError as x: T.append(str(x))
    e=w.log[-1]; return seed,"end ax%.0f load %.1f %s"%(e["ax"],grasp.held(b),"" if ok[0] else "NO"),T
if __name__=="__main__":
    v="-v" in sys.argv; S=[int(x) for x in sys.argv[3:] if x!="-v"]
    with Pool(5) as P:
        for s,r,T in P.imap(one,[(x,sys.argv[2]) for x in S],1): print("\n==",s,r); print("\n".join(T) if v else "",flush=True)
