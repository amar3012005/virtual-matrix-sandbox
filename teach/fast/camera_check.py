"""The honest path: the robot sees only its own camera pictures, the skill runs in its own process.  Same 8 s rule.  Only the brain is shared, for speed.
    python -m teach.fast.camera_check <skill dir> <first seed> <n per ball> [balls=light,heavy] [workers=7]"""
import os, sys, json, time, shutil, numpy as np
from multiprocessing import get_context
from teach.fast.lane import ROOT, WEIGHT, KEEP, one_at_a_time


def init(pipes, q):
    global ME, PAIR
    me = q.get(); [p.close() for i, p in enumerate(pipes) if i != me]; from teach.fast.brain import Ask; PAIR = Ask(pipes[me]).pair()


def trace(T, seed, ball):
    """for a repair agent: every picture the robot took, and ten times a second where the ball and both hands really were (cm, seen from the pelvis start: x forward, y left, z above the table)"""
    d = os.path.join(os.environ["G1_TRACE"], "%s_%d" % (ball, seed)); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); f = open(os.path.join(d, "truth.csv"), "w"); f.write("step,ball_x,ball_y,ball_z,left_x,left_y,left_z,right_x,right_y,right_z,ball_touched_by,held_s\n"); seen = [0]
    def row(e):
        if T.frame != seen[0]:
            seen[0] = T.frame; src = os.path.join(T.out, "frame_%05d.png" % T.frame)
            if os.path.exists(src): shutil.copy(src, os.path.join(d, "step_%04d_%05d.png" % (e.steps, T.frame)))
        if e.steps % 5: return
        from teach.rax_pick.env import CENTER; D = e.d; z = np.array([0, 0, e.table_h]); g = e.m.geom("ball").id; by = {e.m.body(e.m.geom_bodyid[c.geom2 if c.geom1 == g else c.geom1]).name for c in D.contact[:D.ncon] if g in (c.geom1, c.geom2)}
        P = [D.xpos[e.ball] - z] + [D.xpos[e.wr[s]] + D.xmat[e.wr[s]].reshape(3, 3) @ CENTER[s] - z for s in ("left", "right")]; f.write("%d,%s,%s,%.2f\n" % (e.steps, ",".join("%.1f" % (100 * x) for p in P for x in p), "+".join(sorted(by)), e.held / 50)); f.flush()
    return row


def one(a):
    skill, seed, ball = a; import teach.rax_mem.world as W; W.SKILL = skill
    def shared(self): self.enc, self.dec = PAIR; self.enc_in, self.dec_in = "e", "d"
    W.E.PickEnv._sonic_init = shared; W.E.LIMIT_STEPS = 1500; top = [0]
    def setup(T):
        from teach.fast.senses import fit; fit(T.e); rows = trace(T, seed, ball) if os.environ.get("G1_TRACE") else None
        T.e.hook = lambda e: (top.__setitem__(0, max(top[0], e.held)), rows and rows(e))
    r = W.episode(seed, os.path.join(ROOT, "teach/out/fast/camera", "%d_%s" % (seed, ball)), dict(mass=WEIGHT[ball]), dict(MAX_STEP=1490), "camera check: %s ball" % ball, True, setup); return dict(r, ball=ball, held_s=top[0] / 50, kept=top[0] >= KEEP)


def run(skill, jobs, w=7):
    """jobs: (seed, ball) pairs"""
    lock = one_at_a_time(); C = get_context("spawn"); from teach.fast.brain import serve
    two = [C.Pipe() for _ in range(w)]; q = C.Queue(); [q.put(i) for i in range(w)]; ready = C.Event(); B = C.Process(target=serve, args=([a for a, _ in two], ready), daemon=True); B.start(); ready.wait(60)
    try:
        with C.Pool(w, initializer=init, initargs=([b for _, b in two], q)) as p: return list(p.imap_unordered(one, [(os.path.abspath(skill), s, b) for s, b in jobs], 1))
    finally: B.terminate(); lock.close()


if __name__ == "__main__":
    skill, s0, n = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); balls = (sys.argv[4] if len(sys.argv) > 4 else "light,heavy").split(","); w = int(sys.argv[5]) if len(sys.argv) > 5 else 7; t = time.time()
    R = run(skill, [(s0 + i, b) for i in range(n) for b in balls], w)
    for b in balls: X = sorted((r for r in R if r["ball"] == b), key=lambda r: r["seed"]); print("camera path, %-6s ball: kept 8 s %d of %d | 2 s rule %d | fell %d | blow-ups %d | best hold %s" % (b, sum(r["kept"] for r in X), len(X), sum(r["success"] for r in X), sum(r["fell"] for r in X), sum(r["blowups"] for r in X), [round(r["held_s"], 1) for r in X]))
    print("errors", {r["err"][-160:] for r in R if r["rc"]}, "| %.0f s, mean %.0f s each" % (time.time() - t, np.mean([r["wall"] for r in R]))); json.dump(R, open(os.path.join(ROOT, "teach/out/fast/camera_%d_%s.json" % (s0, os.path.basename(skill))), "w"))
