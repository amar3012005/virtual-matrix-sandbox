"""Delay compensation benchmark.   PYTHONPATH=. .venv/bin/python teach/delay_bench.py <part> [workers] [seed offset]    -> teach/out/delay_<part>.log
Falls per cell; plus state error of the delayed vs predicted state for the predictor rows."""
import os, sys, time, numpy as np, pickle
from multiprocessing import Pool
from teach.pm_tracker import DEFAULT
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT
SonicPolicy.ort_threads = 1
X = (500.0, 0, 0); STILL = {"heian_godan", "karate_hean_shodan", "walk_side_5632039", "yt_pDTvqS2GMVo", "yt_UOF1G6eNx5w"}


def perturb(t, seed, amt):
    """make the plant differ from the nominal model: per-body mass, inertia, friction, joint damping/armature, per-joint motor gain, trunk payload"""
    r = np.random.default_rng(90000 + seed); m = t.m; f = lambda n: r.uniform(1 - amt, 1 + amt, n)
    s = f(m.nbody); m.body_mass[:] *= s; m.body_inertia[:] *= s[:, None]; m.geom_friction[:, 0] *= r.uniform(1 - 2 * amt, 1.0); m.dof_damping[6:] *= f(m.nv - 6); m.dof_armature[6:] *= f(m.nv - 6)
    m.dof_frictionloss[6:] += r.uniform(0, 4 * amt, m.nv - 6); t.plant_gain = f(29); m.body_mass[t.torso] += r.uniform(0, 10 * amt)
    import mujoco; mujoco.mj_setConst(m, t.d)


def job(a):
    what, F, t0, kw, amt, seed = a; t = RobustSonic("inekf", seed=seed, **dict(kw))
    if amt: perturb(t, seed, amt)
    ref = np.tile(DEFAULT, (600, 1)) if what == "stand" else np.tile(DEFAULT, (2000, 1)) if what == "quiet" else reference("exact", what)
    r = t.episode(ref, push=None if F is None else (t0, 0.1, np.array(F, float)), secs=10 if what == "stand" else None)
    return a, r["fell"], (np.mean(t.perr, 0) if t.perr else None)


def jobs(part):
    P = lambda p, lat, **k: tuple(sorted(dict(predict=p, latency=lat, **k).items())); A = "yt_AOC_wlHjWcM"
    if part == "tune": return [(A, X, 7.5, P(p, l), 0, s) for l in (2, 4, 6, 8) for p in (None, "kin", "model") for s in range(5000, 5006)]
    if part == "wrong": return [(A, X, 7.5, P(p, 4, **k), a, s) for p in (None, "model") for k, a in (({}, 0), ({}, .1), ({}, .2), ({}, .3), (dict(scale=2.0), 0)) + (((dict(tau_err=-.01), 0), (dict(tau_err=-.005), 0), (dict(tau_err=.005), 0), (dict(tau_err=.01), 0), (dict(tau_err=-.005), .2), (dict(tau_err=.005), .2)) if p else ()) for s in range(5100, 5108)]
    if part == "clips": return [(c, F, 7.5, P(p, 4), .1, s) for c in sorted(STILL | {A}) for F in (None, X) for p in (None, BEST) for s in range(6000, 6004)]
    if part == "stand": return [("stand", tuple(np.round(mg * np.array([np.cos(np.pi * d / 4), np.sin(np.pi * d / 4), 0]), 3)), 3.0 + .013 * (s % 1000), P(p, 4), .1, s) for mg in (500, 600, 700) for d in range(8) for p in (None, BEST) for s in (6100, 6101)]
    if part == "limit": return [(A, X, 7.5, P(BEST, l), .1, s) for l in (6, 8, 10, 12) for s in range(6400, 6412)]
    if part == "quiet": return [("quiet", None, 0, P(p, l, scale=sc), .1, s) for p in (None, BEST) for l, sc in ((2, 1.0), (4, 1.0), (4, 2.0)) for s in range(6300, 6312)]
    if part == "five": return [(A, X, 6.5 + round(np.random.default_rng(s).uniform(-.15, .15), 4), P(p, 2), .1, s) for p in (None, BEST) for s in range(6200, 6240)]
BEST = "model"


if __name__ == "__main__":
    part = sys.argv[1]; T = time.time(); OFF = int(sys.argv[3]) if len(sys.argv) > 3 else 0; J = [(*j[:-1], j[-1] + OFF) for j in jobs(part)]   # OFF: shift every seed
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 14) as p: R = list(p.imap_unordered(job, J))
    rows = {}
    for (what, F, t0, kw, amt, s), f, e in R: rows.setdefault((what[:16], "push %d" % round(np.linalg.norm(F)) if F else "no push", dict(kw)["latency"] * 5, " ".join("%s=%s" % x for x in kw if x[0] not in ("latency", "predict")) + (" mismatch=%s" % amt if amt else ""), str(dict(kw)["predict"])), []).append((f, e))
    L = ["clip | push | delay ms | extra | predictor : falls   [state error delayed -> predicted: joint deg, joint rad/s, attitude deg, gyro rad/s]"]
    for k, v in sorted(rows.items()):
        E = [e for f, e in v if e is not None]; x = "" if not E else "   " + ", ".join("%.2f->%.2f" % (np.mean(E, 0)[i], np.mean(E, 0)[i + 4]) for i in range(4))
        L.append("%-16s %-8s %3d %-26s %-5s : %d/%d%s" % (*k, sum(f is not None for f, _ in v), len(v), x))
    txt = "\n".join(L) + "\n%.0f s, %d runs" % (time.time() - T, len(J)); print(txt); open(os.path.join(ROOT, "teach", "out", "delay_%s.log" % part), "w").write(txt)
