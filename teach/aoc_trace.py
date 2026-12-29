"""Why does the AOC clip fall under a 500 N push through the sensed stack?  One factor changed at a time, same seeds in every row.
    PYTHONPATH=. .venv/bin/python teach/aoc_trace.py      -> teach/out/aoc_trace.log, teach/out/aoc_trace.pkl"""
import os, pickle, time, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DT
from teach.robust_sonic import RobustSonic
from teach.sonic_smpl_bench import ROOT

CACHE = os.path.join(ROOT, "teach", "out", "sonic_video_cache"); CLIP = "yt_AOC_wlHjWcM"
# name -> (constructor kwargs, class attributes, reference: exact|dump, push start in video s, push vector)
X = (500.0, 0.0, 0.0)
V = {"baseline": ({}, {}, "exact", 6.0, X),
     "no push": ({}, {}, "exact", 6.0, None),
     "exact state": (dict(mode="oracle"), {}, "exact", 6.0, X),
     "exact attitude": (dict(cheat=("att",)), {}, "exact", 6.0, X),
     "exact tilt": (dict(cheat=("att_tilt",)), {}, "exact", 6.0, X),
     "exact yaw": (dict(cheat=("att_yaw",)), {}, "exact", 6.0, X),
     "exact gyro": (dict(cheat=("gyro",)), {}, "exact", 6.0, X),
     "exact joint vel": (dict(cheat=("dq",)), {}, "exact", 6.0, X),
     "exact joint pos": (dict(cheat=("q",)), {}, "exact", 6.0, X),
     "no latency": (dict(latency=0), {}, "exact", 6.0, X),
     "no joint-vel filter": (dict(dq_alpha=0.0), {}, "exact", 6.0, X),
     "arm blend 0": ({}, dict(arm_blend=0.0), "exact", 6.0, X),
     "arm blend 0, kp x1": ({}, dict(arm_blend=0.0, arm_kp=1.0), "exact", 6.0, X),
     "original arm ref": ({}, {}, "dump", 6.0, X),
     "push at 4 s": ({}, {}, "exact", 4.0, X), "push at 5 s": ({}, {}, "exact", 5.0, X), "push at 5.5 s": ({}, {}, "exact", 5.5, X), "push at 6.5 s": ({}, {}, "exact", 6.5, X),
     "push at 7 s": ({}, {}, "exact", 7.0, X), "push at 8 s": ({}, {}, "exact", 8.0, X), "push at 10 s": ({}, {}, "exact", 10.0, X),
     "push -x": ({}, {}, "exact", 6.0, (-500.0, 0, 0)), "push +y": ({}, {}, "exact", 6.0, (0, 500.0, 0)), "push -y": ({}, {}, "exact", 6.0, (0, -500.0, 0))}
SEEDS = range(2000, 2012)


def reference(kind, clip=CLIP):
    n = int(15 / DT) + 75
    return pickle.load(open(os.path.join(CACHE, clip + ".pkl"), "rb"))["ref"][:n] if kind == "exact" else np.load(os.path.join(ROOT, "teach", "out", "dumps", clip + ".npy"))[:n]


def run(a):
    name, seed = a; kw, attrs, kind, t0, F = V[name]; kw = {"mode": "inekf", "dq_alpha": 0.4, "predict": None, **kw}   # 0.4 = the setting under investigation; RobustSonic now defaults to 0
    ref = reference(kind)
    t = RobustSonic(seed=seed, **kw)
    for k, v in attrs.items(): setattr(t, k, v)
    H = []
    def hook(k, tt, m, d):
        R = d.xmat[t.pelvis].reshape(3, 3); H.append((tt, np.degrees(np.arctan2(R[1, 0], R[0, 0])), np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), d.xpos[t.pelvis][2], *d.xpos[t.pelvis][:2], *t._contact(), *d.subtree_com[0][:2],
                  *[x for b in t.ank for x in d.xpos[b][:3]], *d.qpos[7:]))
    r = t.episode(ref, push=None if F is None else (t0 + 1.5, 0.1, np.array(F, float)), hook=hook)
    L = r["log"]; return a, r["fell"], np.array(H), np.array(L["att_err"]), np.array(L["yaw_err"])


if __name__ == "__main__":
    s = time.time(); pool = Pool(8); R = {a: x for a, *x in pool.imap_unordered(run, [(n, sd) for n in V for sd in (SEEDS if V[n][0].get("mode") != "oracle" else [0])])}
    out = ["%-22s falls  fall times (sim s; push = video s + 1.5)" % "variant"]
    for n in V:
        rs = [R[a][0] for a in R if a[0] == n]; f = sorted(x for x in rs if x is not None); out.append("%-22s %2d/%-2d  %s" % (n, len(f), len(rs), f))
    txt = "\n".join(out) + "\n%.0f s" % (time.time() - s); print(txt)
    open(os.path.join(ROOT, "teach", "out", "aoc_trace.log"), "w").write(txt); pickle.dump(R, open(os.path.join(ROOT, "teach", "out", "aoc_trace.pkl"), "wb"))
