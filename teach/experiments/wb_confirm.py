"""Hold-out confirmation of the waist-ILC patch: 60 unseen random trials (seeds 1000+), ILC iters 2/3/4/6, size of the reference waist offset, controls."""
import sys
from teach.experiments.wb_variants import *
import teach.experiments.wb_variants as V

def trial2(a):
    mot, opts, i = a; r = np.random.default_rng(1000 + i)
    kw = dict(push_n=60.0 * r.uniform(0.3, 1.0), push_t=r.uniform(0.5, dur - 1.0), payload=3.0 * r.uniform(0, 1), fric=r.uniform(0.6, 1.2), delay=int(r.integers(0, 2)), seed=1000 + i, jitter=0.02); kw.update(opts)
    return metrics(rollout(mot, dur, win, **kw), RA)

if __name__ == "__main__":
    G = dict(gravcomp=True)
    with Pool(16) as pool:
        for it in (2, 3, 4, 6):
            mot = ilc(G, it, waist=True)
            off = np.degrees(np.abs(mot["dof_pos"][:, WAIST] - mot0["dof_pos"][:, WAIST]).max(0))
            rs = pool.map(trial2, [(mot, G, i) for i in range(60)]); ok = [x for x in rs if not x["fell"]]
            nom = metrics(rollout(mot, dur, win, **G), RA)
            print(f"iters {it}: ref waist offset max deg {off.round(1)}  nominal {nom['p95']:.4f}  60 holdout: survive {len(ok)}/60  err p95-of-trials {np.percentile([x['p95'] for x in ok],95):.4f}  max {max(x['p95'] for x in ok):.4f}  median reach {np.median([x['reach'] for x in ok]):.2f}  tilt max {max(x['tilt'] for x in rs):.1f}", flush=True)
        # standing-only waist offset: does the policy lean at plain stand?
        stand = copy.deepcopy(mot0); r = rollout(stand, dur, win, **G); n = len(r["ts"])
        print("pre-punch (t<1.4s) waist pitch dev deg:", np.degrees(np.abs(r["q"][:70, 14] - RA["dof"][:70, 14]).max()).round(2))
        # controls with the patched reference
        mot = ilc(G, 4, waist=True)
        stand = copy.deepcopy(mot); stand["dof_pos"] = np.tile(mot0["dof_pos"][0], (len(mot["dof_pos"]), 1))
        m = metrics(rollout(stand, dur, win, **G), RA); print("stand-only control: reach %.2f err p95 %.3f fell %s" % (m["reach"], m["p95"], m["fell"]))
