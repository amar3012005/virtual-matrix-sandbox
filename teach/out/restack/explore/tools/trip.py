"""trip.py PART FIRSTSEED LABEL GRASP.py,GRASP2.py : from 'hand beside the part' to the finished set-down (installed putdown), each grip in the same rooms; judged by true physics"""
import json
from gripbench import *
from teach.restack.explore.body import verdict
BEST=os.path.join(os.path.dirname(os.path.abspath(B.__file__)),"explore","best_skill")
def trip(a):
    f,g=a; sys.path.insert(0,BEST); sp=importlib.util.spec_from_file_location("grasp",g); G=importlib.util.module_from_spec(sp); sys.modules["grasp"]=G; sp.loader.exec_module(G); sys.modules.pop("putdown",None); import see, putdown
    s=pickle.load(open(f,"rb")); w=H(); w.reset(s["seed"],"x",publish=False); b=B.Bot(w,"T"); b.memory=B.restore(w,copy.deepcopy(s)); quiet(b); w.limit=w.steps+15000; n,sl=s["part"],s["slot"]; h=sl//3; w.P=w.pid[N.index(n)]; w.log=[]; o=dict(room=s["seed"],shelf=h,pick=False,ax=None,story="")
    try:
        r=G.pick(b,n,tries=4,start=True); o["pick"]=bool(r[0]); o["story"]=str(r[1])[:120]
        if r[0]:
            for _ in range(3):
                off,_w=G.walk_up(b,[see.COLS[sl%3],putdown.AIM_Y[h],see.TOP[h]],h,putdown.RIGHT,-1)
                if off<.11: break
            o["ax"]=round(w.log[-1]["ax"]); r=putdown.put(b,n,sl); o["story"]=str(r[1])[-160:]
    except Exception as x: o["story"]="%s"%x
    w.P=None; v=verdict(w,s) if o["pick"] else dict(right=False,why="not picked up"); return {**o,**v}
if __name__=="__main__":
    F=[os.path.join(D,"%s_%d.pkl"%(sys.argv[1],int(sys.argv[2])+i)) for i in range(60)]; F=[f for f in F if os.path.exists(f)]; V=[os.path.abspath(v) for v in sys.argv[4].split(",")]
    with Pool(5) as P: A=P.map(trip,[(f,v) for f in F for v in V],1)
    json.dump({v:A[i::len(V)] for i,v in enumerate(V)},open(os.path.join(OUT,"exam","trip_%s.json"%sys.argv[3]),"w"),indent=1)
    for i,v in enumerate(V):
        C=A[i::len(V)]; print("\n%s: right %d of %d | low %s top %s | picked up %d"%(v[-32:],sum(c["right"] for c in C),len(C),*["%d/%d"%(sum(c["right"] for c in C if c["shelf"]==h),sum(c["shelf"]==h for c in C)) for h in(0,1)],sum(c["pick"] for c in C)))
        for c in C:
            if not c["right"]: print("   ",c["room"],"low" if c["shelf"]==0 else "top",c["why"],"| ax at rack",c["ax"],"|",c["story"])
