"""exam.py LABEL SKILL SKILL2 : both versions alone in the 60 exam rooms (never used before)"""
import sys, os, json, glob, math, collections
from multiprocessing import Pool
from teach.restack.explore.gate import one, N
from teach.restack.explore.body import *
if __name__=="__main__":
    J=[(h,f,s) for h in (0,1) for f in sorted(glob.glob(os.path.join(OUT,"exam_shelf%d"%h,"*.pkl"))) for s in sys.argv[2:]]
    with Pool(5) as P: A=P.map(one,[(f,os.path.abspath(s)) for h,f,s in J],1)
    json.dump([dict(shelf=h,skill=s,part=a[1],file=os.path.basename(f),**a[2]) for (h,f,s),a in zip(J,A)],open(os.path.join(OUT,"exam","%s.json"%sys.argv[1]),"w"),indent=1)
    for s in sys.argv[2:]:
        for h in (0,1):
            B=[(a[1],a[2]) for (hh,f,t),a in zip(J,A) if hh==h and t==s]; print(s[-10:],"low" if h==0 else "top",sum(v["right"] for _,v in B),"/",len(B),{n:"%d/%d"%(sum(v["right"] for m,v in B if m==n),sum(m==n for m,_ in B)) for n in N},[(m,v["why"],v["room"]) for m,v in B if not v["right"]])
