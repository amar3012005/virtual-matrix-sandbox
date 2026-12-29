"""walkslip.py SKILLDIR PART seed...: slide of the part in the hand against its true slope, second by second, from chest to the numbered rack"""
import sys, os, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickslip as K
from pickslip import *
def two(a):
    seed,n=a; sys.path.append(K.AG); import find_all, grasp, putdown, see
    w=H(); w.reset(seed,"x",publish=False); b=B.Bot(w,"M"); b.bookmark=b.note=b.remember=lambda *a,**k:None; b.recall=lambda *a,**k:[]
    b.tuck(); find_all.survey(b); slot=w.L["want"].index(N.index(n)); h=slot//3; w.P=w.pid[N.index(n)]; w.log=[]; w.limit=w.steps+9000; S=[]
    try:
        if not grasp.pick(b,n,tries=4)[0]: return seed,h,None
        i=len(w.log); t=type(w).tick
        def tk():
            t(w)
            if w.steps%25==0: S.append((w.slope(),float(np.hypot(*w.d.qvel[:2]))))
        w.tick=tk; grasp.walk_up(b,[see.COLS[slot%3],(putdown.DEEP if hasattr(putdown,"DEEP") else putdown.AIM_Y)[h],see.TOP[h]],h,putdown.RIGHT,-1)
    except RuntimeError as x: return seed,h,str(x)
    L=w.log[i:]; return seed,h,[(e["t"]-L[0]["t"],e["ax"],np.degrees(np.arcsin(e["up"])),s[0],s[1],e["tilt"]) for e,s in zip(L,S)]
if __name__=="__main__":
    with Pool(5) as P:
        for s,h,L in P.imap(two,[(int(x),sys.argv[2]) for x in sys.argv[3:]],1):
            if not L or isinstance(L,str): print(s,h,L); continue
            A=np.array(L); r=np.diff(A[:,1]); print("\n%d shelf %d  %.0f s  ax %.0f -> %.0f | mean true slope %.1f felt %.1f | slide/s %.2f  corr(slide, slope) %.2f"%(s,h,A[-1,0],A[0,1],A[-1,1],A[:,2].mean(),A[:,3].mean(),2*r.mean(),np.corrcoef(r,A[1:,2])[0,1]))
            print("  "+"  ".join("%.0fs:%.0f/%.0f/%.0f/%.1f"%tuple(e[[0,1,2,3,4]]) for e in A[::6]),flush=True)
