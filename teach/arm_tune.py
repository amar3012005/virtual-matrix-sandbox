"""Which arm settings keep the aggressive exact-arm reference from toppling the kata?   PYTHONPATH=. .venv/bin/python teach/arm_tune.py"""
import os, sys, numpy as np
from multiprocessing import Pool
from teach.sonic import Sonic
from teach.sonic_smpl_bench import CLIPS, g1_dirs_t, human_dirs_t, score, ROOT, DT


def job(a):
    name, blend, akp, smooth = a; from teach import imitate as I; from teach.arm_dirs import exact_arms
    P = I.extract_pose(CLIPS[name], 15.0, None); kp = [None if k is None else np.asarray(k) for k in P["kpw"]]; fps = P["fps"]
    dump = exact_arms(np.load(os.path.join(ROOT, "teach", "out", "dumps", name + ".npy"))[:int(20 / DT)], kp, fps, smooth=smooth)
    t = Sonic(); t.arm_blend, t.arm_kp = blend, akp; D = []; r = t.run(dump, hook=lambda k, tt, m, d: D.append(g1_dirs_t(m, d)))
    return a, r["fell"], score(D, [(k - 75) / 50.0 for k in range(len(D))], kp, fps, 0.0, human_fn=human_dirs_t, keys=("arm_up", "arm_fore"))


if __name__ == "__main__":
    J = [("karate_hean_shodan", b, k, sm) for b, k, sm in ((1.0, 2.5, 0), (1.0, 2.5, 9), (1.0, 2.5, 17), (1.0, 1.0, 9), (0.5, 2.5, 9), (0.5, 1.0, 0), (0.5, 2.5, 0), (1.0, 1.5, 9))]
    for a, f, e in Pool(4).map(job, J): print("blend %.1f kp x%.1f smooth %-2d fell=%-5s %s" % (a[1], a[2], a[3], f, e))
