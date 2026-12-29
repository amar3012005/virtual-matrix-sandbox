"""General tracker comparison on OUR video-derived references (exact state, no sensor noise): ProtoMotions (PM) vs NVIDIA GEAR-SONIC.

    PYTHONPATH=. .venv/bin/python teach/sonic_bench.py
Per clip: full length (cap 20 s), no push and a 500 N / 0.1 s push at 6 s (+x), falls / mean joint error / pelvis-height wobble.
No training anywhere: both are frozen published policies.  Seeds only matter for the push phase here (none), so one run per cell.
"""
import os, sys, time, pickle
import numpy as np
from multiprocessing import Pool
from teach.pm_tracker import PMTracker, DT
from teach.sonic import Sonic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMPS = os.path.join(ROOT, "teach", "out", "dumps")
CLIPS = ["karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_cfYTnmJTx2Y", "yt_pDTvqS2GMVo", "yt_AOC_wlHjWcM", "yt_UOF1G6eNx5w", "synthetic_kata_plus_noisy_punch"]


def job(a):
    who, clip, mag = a
    ref = np.load(os.path.join(DUMPS, clip + ".npy"))[:int(20 / DT)]
    t = PMTracker() if who == "pm" else Sonic()
    hook = None
    if mag:
        F = np.array([mag, 0.0, 0.0])
        def hook(k, tt, m, d): d.xfrc_applied[t.pelvis, :3] = F if 6.0 <= tt < 6.1 else 0
    r = t.run(ref, hook=hook); n = len(r["actual"])
    err = float(np.degrees(np.abs(r["actual"] - ref[:n]).mean()))
    return a, r["fell"], err, float(r["pelvis"][:, 2].std() * 1000), len(ref) * DT


if __name__ == "__main__":
    t0 = time.time(); clips = [c for c in CLIPS if os.path.exists(os.path.join(DUMPS, c + ".npy"))]
    jobs = [(w, c, mg) for w in ("pm", "sonic") for c in clips for mg in (0, 500)]
    res = Pool(8).map(job, jobs, chunksize=1)
    out = {a: (f, e, z, L) for a, f, e, z, L in res}
    print("%-34s %-26s %-26s" % ("clip (len s)", "ProtoMotions", "GEAR-SONIC"))
    for c in clips:
        row = "%-34s" % ("%s (%.0f)" % (c[:28], out[("pm", c, 0)][3]))
        for w in ("pm", "sonic"):
            cell = []
            for mg in (0, 500):
                f, e, z, L = out[(w, c, mg)]
                cell.append("%s %.1f°" % ("FELL@%.1f" % f if f is not None else "ok", e))
            row += "%-26s" % (" | ".join(cell))
        print(row)
    print("(cells: no push | 500 N push at 6 s; ok/FELL@t and mean joint error)  %.0f s" % (time.time() - t0))
    pickle.dump(out, open(os.path.join(ROOT, "teach", "out", "sonic_bench.pkl"), "wb"))
