"""Why does the hand settle centimetres away from its target?  Soft arm PD + no gravity feed-forward + half-weight arm targets.  No training: only the unused torque term.
Four variants, same poses, same noise: base | gravity (feed-forward from the robot's OWN model, encoders and IMU) | direct (arm targets = our reference, not half SONIC) | both.
    python -m teach.arm_gravity <workers> <poses> <seed0>"""
import sys, time, json, os, numpy as np, mujoco
from multiprocessing import Pool
from teach.pm_tracker import ROOT
VAR = dict(base=(0, .5), gravity=(1, .5), direct=(0, 1.), both=(1, 1.), both_80=(.8, 1.), both_60=(.6, 1.)); ARMS = np.arange(15, 29)


def add_gravity(e, on=True):
    """arm targets shifted by g(q)/kp, so the motor's PD carries the arm's weight at zero error.  Uses measured joints + IMU attitude; an unknown load in the hand is not compensated."""
    act = e._sonic_act
    def f(P, V, rq, k, q, qd, gyro, pq, *a, **kw):
        tgt, kp, kd = act(P, V, rq, k, q, qd, gyro, pq, *a, **kw)
        if on:
            s = e.s; s.qpos[:] = 0; s.qpos[3:7] = pq; s.qpos[e.qa] = q; s.qpos[e.bq + 3] = 1; s.qvel[:] = 0; mujoco.mj_fwdPosition(e.m, s); mujoco.mj_fwdVelocity(e.m, s); tgt = np.array(tgt, float); tgt[ARMS] += on * s.qfrc_bias[e.va[ARMS]] / np.asarray(kp)[ARMS]
        return tgt, kp, kd
    e._sonic_act = f


def job(a):
    name, seed = a; import teach.rax_pick.env as E
    E.Live = lambda *a, **k: None; ff, blend = VAR[name]; e = E.PickEnv(); e.arm_blend = blend; add_gravity(e, ff); e.reset(seed); r = np.random.default_rng([seed, 7]); m = e.m; m.body_pos[e.tab] = [5, 0, .7]      # table out of the way
    q = e.q_cmd.copy(); goal = q.copy()
    for s, sg in (("left", 1), ("right", -1)):
        i = E.ARM[s]; goal[i[0]] = r.uniform(-1.3, .1); goal[i[1]] = sg * r.uniform(.05, .8); goal[i[2]] = sg * r.uniform(-.4, .4); goal[i[3]] = r.uniform(-.2, 1.2); goal[i[4]:i[6] + 1] = r.uniform(-.4, .4, 3)
    n = 75; F = np.hstack([E.minjerk(q, goal, n), np.zeros((n, 2))]); H = {s: [] for s in E.ARM}; tm = 0
    def hand(qq): return {s: e.hand(s, e._fk(qq))[0].copy() for s in E.ARM}
    mov = []
    for k in range(n):
        _, tl = e._run(F[k:k + 1]); tm = max(tm, tl); a_, b_ = hand(F[k, :29]), hand(e.d.qpos[e.qa]); mov += [np.linalg.norm(a_[s] - b_[s]) for s in a_]
    tm = max(tm, e._run(np.tile(F[-1], (100, 1)))[1]); want = hand(goal); st = []; je = []; p = []
    for _ in range(50):
        e._run(F[-1:]); g = hand(e.d.qpos[e.qa]); st += [np.linalg.norm(want[s] - g[s]) for s in g]; je.append(np.abs(goal - e.d.qpos[e.qa])[ARMS]); p.append(e.d.xpos[e.pel].copy())
    lim = np.abs(e.d.actuator_force[e.act][ARMS]) / np.array([25] * 5 + [5] * 2 + [25] * 5 + [5] * 2)
    return dict(var=name, seed=seed, still_cm=100 * np.mean(st), move_cm=100 * np.mean(mov), joint_deg=float(np.degrees(np.mean(je))), worst_deg=float(np.degrees(np.mean(je, 0).max())), tilt=tm, sway_mm=1000 * float(np.std(p, 0)[:2].max()), fell=e.fell, limit=float(lim.max()))


if __name__ == "__main__":
    w, n, s0 = (int(x) for x in sys.argv[1:4]); t = time.time()
    with Pool(w) as p: R = p.map(job, [(v, s0 + i) for i in range(n) for v in (sys.argv[4].split(',') if len(sys.argv) > 4 else VAR)], chunksize=1)
    json.dump(R, open(os.path.join(ROOT, "teach/out/arm_gravity_%d.json" % s0), "w"), default=float); print("%d poses, both hands, %.0f s\n%-9s %12s %12s %11s %12s %9s %9s %6s %10s" % (n, time.time() - t, "variant", "still cm", "moving cm", "joint deg", "worst joint", "tilt deg", "sway mm", "falls", "max torque"))
    for v in VAR:
        q = [r for r in R if r["var"] == v]
        if not q: continue
        f = lambda k: np.mean([r[k] for r in q]); print("%-9s %5.1f (%4.1f) %12.1f %11.1f %12.1f %9.1f %9.1f %6d %9.0f%%" % (v, f("still_cm"), max(r["still_cm"] for r in q), f("move_cm"), f("joint_deg"), f("worst_deg"), max(r["tilt"] for r in q), f("sway_mm"), sum(r["fell"] for r in q), 100 * max(r["limit"] for r in q)))
