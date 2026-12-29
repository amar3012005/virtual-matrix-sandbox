"""gripbench.py make PART FIRSTSEED COUNT          save the moment 'hand beside the part' in new rooms (out/restack/explore/beside)
   gripbench.py run PART GRASP.py[,GRASP2.py] [-v]  pick up from there with each version; then carry.  Shows how the part sits in the hand (true physics)"""
import sys, os, copy, pickle, glob, importlib.util, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from slip import H
from teach.restack import robot as B, room as R
from teach.restack.explore.moments import N, snap, OUT
AG=os.path.join(os.path.dirname(os.path.abspath(B.__file__)),"agent","skill"); D=os.path.join(OUT,"beside")
class Stop(Exception): pass
def quiet(b): b.note=b.bookmark=b.remember=lambda *a,**k:None
def make(a):
    seed,n=a; sys.path.insert(0,AG); import find_all, grasp
    w=H(); w.reset(seed,"x",publish=False); b=B.Bot(w,"M"); quiet(b)
    def bm(name):
        if name=="beside_"+n: raise Stop
    b.bookmark=bm
    try: b.tuck(); find_all.survey(b); w.limit=w.steps+9000; grasp.pick(b,n,tries=1); return seed,"no"
    except Stop:
        s=snap(w,b.memory); s.update(seed=seed,part=n,slot=w.L["want"].index(N.index(n))); pickle.dump(s,open(os.path.join(D,"%s_%d.pkl"%(n,seed)),"wb")); return seed,"ok"
    except Exception as x: return seed,repr(x)[:90]
def run(a):
    f,g=a; sys.path.insert(0,AG); sp=importlib.util.spec_from_file_location("grasp",g); G=importlib.util.module_from_spec(sp); sys.modules["grasp"]=G; sp.loader.exec_module(G); import see, putdown
    s=pickle.load(open(f,"rb")); w=H(); w.reset(s["seed"],"x",publish=False); b=B.Bot(w,"G"); b.memory=B.restore(w,copy.deepcopy(s)); quiet(b); T=[]; b.note=lambda t:T.append(str(t)); w.limit=w.steps+9000; n=s["part"]; w.P=w.pid[N.index(n)]; w.log=[]; t0=w.steps; w.every=int(os.environ.get("EVERY",25))
    G.probe=lambda tag:T.append("   %-8s ax%4.0f fw%4.0f pa%4.0f up%5.2f load %s ang %s | %s"%(tag,*[w.log[-1][k] for k in("ax","fw","pa","up")],np.abs(w.fingers()[1][7:]).round(1).tolist(),w.fingers()[0][7:].round(2).tolist(),{k:v[1] for k,v in w.log[-1]["F"].items()}))
    old=b.close_at
    def ca(*a,**k): r=old(*a,**k); G.probe("close%.1f"%a[0]); return r
    b.close_at=ca; o2=b.squeeze; o3=b.nudge
    def sq(*a,**k): r=o2(*a,**k); G.probe("squeez%.1f"%a[0]); return r
    def nu(*a,**k): r=o3(*a,**k); P=w.d.xpos[w.P]; ft=list(b.memory.get("foot",[0,0,0])); hn=np.mean([w.hand_now()[0] for _ in range(5)],0); ht=w.hand("right",w.d)[0]; P0=np.array(ft[:3])*1000; T.append("   path (hand x,y,z | part x,y, against the seen foot): "+"  ".join("%+.0f %+.0f %+.0f|%+.0f %+.0f"%(*(np.array(e["hx"])-P0),*(np.array(e["px"])-P0)[:2]) for e in w.log[-int(1.8/B.DT/w.every):])) if getattr(w,"every",25)<25 else None; T.append("   nudge error %.0f mm | seen foot - true: x%+.0f y%+.0f | felt hand - true: x%+.0f y%+.0f z%+.0f | true part from true hand x%+.0f y%+.0f"%(1000*r["error"],*(1000*(np.array(ft[:2])-P[:2])),*(1000*(hn-ht)),*(1000*(P[:2]-ht[:2])))); return r
    b.squeeze=sq; b.nudge=nu
    try:
        r=G.pick(b,n,tries=4,start=True); e=w.log[-1]; o=dict(ok=bool(r[0]),how=str(r[1]),ax=e["ax"],pa=e["pa"],t=(w.steps-t0)*B.DT); 
        if r[0]:
            G.probe("chest"); h=s["slot"]//3; G.walk_up(b,[see.COLS[s["slot"]%3],putdown.DEEP[h] if hasattr(putdown,"DEEP") else putdown.AIM_Y[h],see.TOP[h]],h,-np.pi/2,-1); G.probe("rack"); e=w.log[-1]; o.update(ax2=e["ax"],load=G.held(b))
    except Exception as x: o=dict(ok=False,how=repr(x)[:80])
    return os.path.basename(f)[:-4],o,T
if __name__=="__main__":
    with Pool(5) as P:
        if sys.argv[1]=="make":
            for r in P.imap_unordered(make,[(int(sys.argv[3])+i,sys.argv[2]) for i in range(int(sys.argv[4]))],1): print(*r,flush=True)
        else:
            F=[f for f in sorted(glob.glob(os.path.join(D,sys.argv[2]+"_*.pkl"))) if not os.environ.get("ONLY") or any(x in f for x in os.environ["ONLY"].split(","))]; V=[os.path.abspath(v) for v in sys.argv[3].split(",")]; A=P.map(run,[(f,v) for v in V for f in F],1)
            for i,v in enumerate(V):
                C=A[i*len(F):(i+1)*len(F)]; good=[c for c in C if c[1]["ok"] and abs(c[1]["ax2"])<30 and c[1]["load"]>.9]
                print("\n#### %s: picked %d, first try %d, sits well at the rack %d of %d"%(v[-40:],sum(c[1]["ok"] for c in C),sum(c[1]["how"].startswith("try 1") for c in C),len(good),len(C)))
                for n,o,T in C:
                    print(" ",n,"ok " if o["ok"] else "NO ",o["how"][:90],"| chest ax %.0f pa %.0f -> rack ax %.0f load %.1f"%(o["ax"],o["pa"],o["ax2"],o["load"]) if "ax2" in o else "")
                    if "-v" in sys.argv: print("\n".join("      "+t[:230] for t in T))
