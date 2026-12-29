"""Arm fidelity on video clips, torso frame, vs the SAME front-end skeleton the retarget came from (lite, no lift): executed G1 arm bone directions vs the human's.
    PYTHONPATH=. .venv/bin/python teach/sonic_video_arms.py [clip ...]"""
import os, sys, numpy as np
from multiprocessing import Pool
from teach.sonic import Sonic
from teach.sonic_smpl_bench import CLIPS, g1_dirs_t, human_dirs_t, score, ROOT, DT


def job(a):
    name, blend, akp, exact = a; from teach import imitate as I
    P = I.extract_pose(CLIPS[name], 15.0, None); kp = [None if k is None else np.asarray(k) for k in P["kpw"]]; fps = P["fps"]
    dump = np.load(os.path.join(ROOT, "teach", "out", "dumps", name + ".npy"))[:int(20 / DT)]
    if a[3]:
        from teach.arm_dirs import exact_arms; dump = exact_arms(dump, kp, fps)
    t = Sonic(); t.arm_blend, t.arm_kp = blend, akp; D = []; r = t.run(dump, hook=lambda k, tt, m, d: D.append(g1_dirs_t(m, d)))
    return a, r["fell"], score(D, [(k - 75) / 50.0 for k in range(len(D))], kp, fps, 0.0, human_fn=human_dirs_t, keys=("arm_up", "arm_fore"))


if __name__ == "__main__":
    clips = sys.argv[1:] or ["karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo"]
    res = Pool(4).map(job, [(c, b, k, ex) for c in clips for b, k, ex in ((0.0, 1.0, False), (1.0, 2.5, False), (1.0, 2.5, True))])
    print("torso-frame arm bone-direction error vs the human (deg): upper arm / forearm")
    for (c, b, k, ex), f, e in res: print("%-22s %-34s fell=%-5s %s" % (c[:22], "policy arms" if b == 0 else "blend+kp, dump arms" if not ex else "blend+kp, EXACT arms from skeleton", f, e))
