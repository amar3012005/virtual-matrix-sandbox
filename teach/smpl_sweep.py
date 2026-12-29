"""Self-test sweep: what input changes close the SMPL-mode gap on a noise-free skeleton?   PYTHONPATH=. .venv/bin/python teach/smpl_sweep.py"""
import sys, numpy as np
from multiprocessing import Pool
from teach.sonic import Sonic, load_example
from teach.smpl_selftest import fake_kpw
from teach.smpl_adapter import smpl_sequence
from teach.sonic_smpl_bench import g1_dirs, score


def run(a):
    name, sc, fn = a
    jp, jv, bq = load_example(); t = Sonic(); kp = fake_kpw(t.m, jp)
    local, quat, tt = smpl_sequence(kp, 50.0, smooth_s=0.0); local = local * sc
    if fn == 'identroot': quat = np.tile([1.0, 0, 0, 0], (len(quat), 1))
    D = []; r = t.run_smpl(local, quat, hook=lambda k, tt_, m, d: D.append(g1_dirs(m, d))); tv = [(k - r["lead"]) / 50.0 for k in range(len(D))]
    return name, r["fell"], score(D, tv, kp, 50.0, 0.0, tmin=0.5)


if __name__ == "__main__":
    ident = np.tile([1.0, 0, 0, 0], (1, 1))
    jobs = [("scale %.2f" % s, s, None) for s in (0.9, 1.0, 1.15, 1.3, 1.45)]
    jobs.append(("scale 1.3 + identity root", 1.3, "identroot"))
    for n, f, s in Pool(3).map(run, jobs): print("%-28s fell=%-5s %s" % (n, f, s)); sys.stdout.flush()
