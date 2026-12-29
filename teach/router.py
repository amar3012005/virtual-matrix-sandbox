"""Skill router: which specialist policy (if any) should perform this stretch of a video-derived joint reference?

Library = KungfuBot motions that have a pretrained per-motion policy (horse_stance_pose, horse_stance_punch).  The video reference (29-DoF rows at 50 Hz, the
same array imitate.py feeds the tracker, PM_DUMP) is scanned with a sliding window at several time scales; each window is resampled to the library motion's
length and compared on leg + arm joints (mean absolute angle difference, rad; arms weighted 0.5).  A match under THRESH goes to the specialist (it performs
the library motion, run from standing, phase clock from the segment start); everything else stays with the general tracker.
Run: .venv/bin/python -m teach.router DUMP.npy [--run]     Calibration/self-test: .venv/bin/python -m teach.router --selftest"""
import os, sys
import numpy as np
from teach.pbhc_test import load_motion

LEGJ, ARMJ = [0, 1, 3, 6, 7, 9], [15, 16, 18, 22, 23, 25]
W = np.array([1.0] * 6 + [0.5] * 6)
SCALES = (0.8, 0.9, 1.0, 1.1, 1.25)
LIB = {"Horse-stance_pose": "horse_stance_pose", "Horse-stance_punch": "horse_stance_punch"}
THRESH = 0.25     # rad: noisy true positives (up to ~14 deg error) score <=0.26, real non-matching clips >=0.31 (see --selftest)


def feats(d29): return d29[:, LEGJ + ARMJ]


def library():
    out = {}
    for name in LIB:
        d, _, _ = load_motion(name); out[name] = feats(d)
    return out


def resample(x, n):
    t = np.linspace(0, len(x) - 1, n); return np.stack([np.interp(t, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], 1)


def scan(video29, lib=None, stride=10):
    """best window per library motion: dict name -> (dist, t0_s, t1_s, scale)."""
    lib = lib or library(); V = feats(video29); res = {}
    for name, M in lib.items():
        best = (9.0, 0, 0, 1.0); L = len(M)
        for s in SCALES:
            Wn = int(round(L * s))
            for a in range(0, len(V) - Wn + 1, stride):
                dd = float((np.abs(resample(V[a:a + Wn], L) - M) * W).mean() / W.mean())
                if dd < best[0]: best = (dd, a / 50, (a + Wn) / 50, s)
        res[name] = best
    return res


def stance_holds(d29, secs=2.0, knee=0.8, roll=0.22, lead=1.5):
    """sustained horse stance: both knees bent > knee rad AND both hips abducted > roll rad for >= secs (90% of the window). Returns [(t0, t1)] in video seconds.
    Found on real clips: kiba-dachi tutorial 39-46 s, Heian Godan 8-11 s, Heian Nidan 97-100 s; none on the moonwalk, Smooth Criminal, Shodan or walking clips."""
    n = int(secs * 50); k = np.minimum(d29[:, 3], d29[:, 9]); r = np.minimum(np.abs(d29[:, 1]), np.abs(d29[:, 7])); ok = ((k > knee) & (r > roll)).astype(float)
    if len(ok) < n: return []
    idx = np.where(np.convolve(ok, np.ones(n) / n, "valid") > 0.9)[0]
    if not len(idx): return []
    segs = []; a = p = idx[0]
    for i in idx[1:]:
        if i > p + 25: segs.append((a / 50 - lead, (p + n) / 50 - lead)); a = i
        p = i
    segs.append((a / 50 - lead, (p + n) / 50 - lead)); return segs


def route(video29, thresh=THRESH, lib=None):
    r = scan(video29, lib); name = min(r, key=lambda k: r[k][0]); d, t0, t1, s = r[name]
    return dict(skill=name if d < thresh else None, policy=LIB[name] if d < thresh else None, dist=d, t0=t0, t1=t1, scale=s, all=r)


def selftest(trials=12, seed=0):
    rng = np.random.default_rng(seed); lib = library(); dumps = {n: np.load(f"teach/out/dumps/{n}.npy") for n in ("heian_godan", "karate_hean_shodan", "walk_side_5632039")}
    print("NEGATIVES (real video references, no horse stance expected): best distance per library motion")
    neg = []
    for n, v in dumps.items():
        r = scan(v, lib); neg.append(min(x[0] for x in r.values())); print("  %-20s %s" % (n, "  ".join("%s %.3f (%.0f-%.0fs)" % (k[13:], x[0], x[1], x[2]) for k, x in r.items())))
    print("POSITIVES: PBHC motion + estimator-like error (smooth random walk of sigma rad on every joint) inserted into 12 s of real kata, 12 trials each")
    filler = dumps["heian_godan"][400:1000]; pos = {}
    for sig in (0.05, 0.10, 0.15, 0.25):
        ok = 0; ds = []; terr = []
        for i in range(trials):
            name = list(lib)[i % 2]; d, _, _ = load_motion(name); L = len(d)
            noise = np.cumsum(rng.normal(0, 1, d.shape), 0); noise = noise - np.linspace(noise[0], noise[-1], L); noise = noise / (noise.std() + 1e-9) * sig
            ins = np.concatenate([filler[:int(rng.integers(100, 300))], d + noise, filler[-200:]]); t_true = None
            n0 = len(ins) - L - 200 - 0; r = route(ins, thresh=9.0, lib=lib); ok += int(r["skill"] == name); ds.append(r["dist"]); terr.append(abs(r["t0"] - n0 / 50))
        pos[sig] = np.mean(ds); print("  noise %.2f rad (%.0f deg): correct label %d/%d | match distance mean %.3f max %.3f | start-time error %.1f s" % (sig, np.degrees(sig), ok, trials, np.mean(ds), np.max(ds), np.mean(terr)))
    return neg, pos


def main(argv):
    if "--selftest" in argv: selftest(); return
    v = np.load(argv[0]); hs = stance_holds(v)
    print("horse-stance holds (sustained deep knees + wide hips):", [(round(a, 1), round(b, 1)) for a, b in hs] or "none")
    if hs and "--run" in argv:
        from teach import pbhc_policy as PP
        print("-> horse stance found: handing it to the specialist (horse_stance_pose, runs the library stance from standing)"); PP.main(["--motion", "Horse-stance_pose", "--policy", "horse_stance_pose"])
    r = route(v); print("route:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "all"})
    for k, x in r["all"].items(): print("   %-20s dist %.3f at %.1f-%.1f s (time scale %.2f)" % (k, *x))
    if r["skill"] and "--run" in argv and not hs:
        from teach import pbhc_policy as PP
        PP.main(["--motion", r["skill"], "--policy", r["policy"]])
    elif not r["skill"]: print("-> no specialist matches (distance %.3f >= %.2f): general tracker handles the whole clip" % (r["dist"], THRESH))


if __name__ == "__main__": main(sys.argv[1:])
