"""Run variants: nominal + 20 random trials exactly as whole_body.main(). Usage: python -m teach.experiments.wb_variants [names...]"""
import sys, os, time, json, copy
from multiprocessing import Pool
from teach.experiments.wb_lib import *

mot0, win, dur = base_reference(); RA = ref_arrays(mot0, win, dur)
ROWS = np.round(np.arange(1, int(dur / 0.02) + 1) * 0.02 * 50).astype(int) - 1


def smooth(e, k=9):
    ker = np.ones(k) / k; return np.stack([np.convolve(np.pad(e[:, j], (k // 2, k // 2), mode="edge"), ker, mode="valid") for j in range(e.shape[1])], 1)


def ilc(opts, iters, gain=0.8, arm=True, waist=False, root=False):
    """Iterative correction of the REFERENCE from the nominal run (same idea as --correct, extended)."""
    mot = copy.deepcopy(mot0); orig = RA["dof"]
    for it in range(iters):
        r = rollout(mot, dur, win, **opts); n = len(r["ts"])
        for on, idx in ((arm, ARM), (waist, WAIST)):
            if on:
                err = smooth(r["q"][:, idx] - orig[:n, idx]); mot["dof_pos"][ROWS[:n], idx[0]:idx[-1] + 1] -= gain * err
        if root:
            e = smooth(r["rpy"][:, :2]); rr = R.from_quat(mot["root_rot"][ROWS[:n]]).as_euler("xyz"); rr[:, :2] -= gain * e
            mot["root_rot"][ROWS[:n]] = R.from_euler("xyz", rr).as_quat()
    return mot


def trial(args):
    mot, opts, i = args
    r = np.random.default_rng(100 + i)
    kw = dict(push_n=60.0 * r.uniform(0.3, 1.0), push_t=r.uniform(0.5, dur - 1.0), payload=3.0 * r.uniform(0, 1), fric=r.uniform(0.6, 1.2),
              delay=int(r.integers(0, 2)), seed=100 + i, jitter=0.02); kw.update(opts)
    return metrics(rollout(mot, dur, win, **kw), RA)


def evaluate(name, mot, opts, pool, note=""):
    r = rollout(mot, dur, win, **opts); nom = metrics(r, RA); dec = decompose(r, RA)
    rs = pool.map(trial, [(mot, opts, i) for i in range(20)])
    ok = [x for x in rs if not x["fell"]]
    p95 = float(np.percentile([x["p95"] for x in ok], 95)) if ok else 9.9
    p95t = float(np.percentile([x["p95_torso"] for x in ok], 95)) if ok else 9.9
    row = dict(name=name, nom_p95=round(nom["p95"], 4), nom_torso=round(nom["p95_torso"], 4), rand_p95=round(p95, 4), rand_torso=round(p95t, 4),
               survive=f"{len(ok)}/20", tilt_nom=round(nom["tilt"], 1), tilt_max=round(max(x["tilt"] for x in rs), 1),
               reach=round(float(np.median([x["reach"] for x in ok])), 2) if ok else 0, dec_waist=round(dec["waist_only"], 4), dec_arm=round(dec["arm_only"], 4),
               dec_pitch=round(dec["pitch"], 4), waist_dev=[round(v, 1) for v in dec["waist_dev_deg"]], arm_dev=round(dec["arm_dev_deg"], 1), note=note)
    print(json.dumps(row), flush=True); return row


def with_root(mot, pitch=0.0, roll=0.0, dz=0.0, k_ext=None):
    m = copy.deepcopy(mot); n = len(m["dof_pos"])
    if k_ext is not None:   # open-loop counter-lean proportional to the arm's forward extension profile
        ext = np.clip(RA["ref_p"][:, 0] - RA["ref_p"][0, 0], 0, None); e = np.zeros(n); e[ROWS[:len(ext)]] = ext
        p = k_ext * e / max(e.max(), 1e-6); z = np.zeros(n)
    else: p = np.full(n, pitch); z = np.full(n, dz)
    m["root_rot"] = R.from_euler("xyz", np.stack([np.full(n, roll), p, np.zeros(n)], 1)).as_quat(); m["root_pos"] = m["root_pos"].copy(); m["root_pos"][:, 2] += z
    return m


def variants():
    G = dict(gravcomp=True)
    V = {}
    V["v0 baseline gravcomp, no correct"] = lambda: (mot0, G, "as shipped minus ILC")
    V["v1 arm ILC x2 (current best)"] = lambda: (ilc(G, 2), G, "legit")
    V["v1b arm ILC x4"] = lambda: (ilc(G, 4), G, "legit")
    V["b1 arm+waist ILC x2"] = lambda: (ilc(G, 2, waist=True), G, "legit: reference waist")
    V["b2 arm+waist ILC x4"] = lambda: (ilc(G, 4, waist=True), G, "legit")
    V["c1 arm+waist+root-rp ILC x4"] = lambda: (ilc(G, 4, waist=True, root=True), G, "legit: root rp ref")
    V["c2 arm+root-rp ILC x4"] = lambda: (ilc(G, 4, root=True), G, "legit")
    for k in (-0.08, -0.04, 0.04, 0.08):
        V[f"d counter-lean pitch {k:+.2f} (open-loop) + arm ILC x2"] = (lambda k=k: (lambda m: (ilc_on(m, G, 2), G, "legit"))(with_root(mot0, k_ext=k)))
    for dz in (-0.03, 0.03):
        V[f"d2 root height {dz:+.2f}m + arm ILC x2"] = (lambda dz=dz: (lambda m: (ilc_on(m, G, 2), G, "legit"))(with_root(mot0, dz=dz)))
    for s in (1.5, 2.0):
        V[f"e arm kp x{s} + arm ILC x2"] = (lambda s=s: (ilc(dict(G, arm_kp=s, arm_kd=s ** 0.5), 2), dict(G, arm_kp=s, arm_kd=s ** 0.5), "NOT deployed config (kp 40)"))
    V["g waist gravity ff + arm ILC x2"] = lambda: (ilc(dict(G, waist_ff=True), 2), dict(G, waist_ff=True), "legit (PD target offset)")
    V["g2 waist ff + arm+waist ILC x4"] = lambda: (ilc(dict(G, waist_ff=True), 4, waist=True), dict(G, waist_ff=True), "legit")
    return V


def ilc_on(mot, opts, iters, gain=0.8):
    mot = copy.deepcopy(mot); orig = RA["dof"]
    for it in range(iters):
        r = rollout(mot, dur, win, **opts); n = len(r["ts"]); err = smooth(r["q"][:, ARM] - orig[:n, ARM]); mot["dof_pos"][ROWS[:n], ARM[0]:ARM[-1] + 1] -= gain * err
    return mot


if __name__ == "__main__":
    V = variants(); names = sys.argv[1:] or list(V)
    with Pool(16) as pool:
        for nm in names:
            if not any(nm == k or k.startswith(nm) for k in V): continue
            for k, f in V.items():
                if k == nm or k.startswith(nm):
                    t0 = time.time(); mot, opts, note = f(); evaluate(k, mot, opts, pool, note)
