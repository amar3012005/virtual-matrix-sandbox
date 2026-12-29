import sys,os
from multiprocessing import Pool
from teach.restack.explore.gate import one, N
from teach.restack.explore.body import *
if __name__=="__main__":
    F=[os.path.join(OUT,x+".pkl") for x in sys.argv[2:]]
    with Pool(5) as P:
        for v in sys.argv[1].split(","):
            A=P.map(one,[(f,os.path.abspath(v)) for f in F],1); print(v[-22:],sum(a[2]["right"] for a in A),"/",len(A),[(os.path.basename(f)[:-4],a[2]["why"],a[2]["error"][-60:]) for f,a in zip(F,A) if not a[2]["right"]])
