"""Fast lane for imagined futures: same robot, same SONIC brain, same physics, same skill code, same judge as teach/rax_mem, but
  - no camera pictures: in an imagined world the ball's place is known, so the skill gets it directly (with 1 mm noise) in place of a picture to analyse
  - the skill runs inside the simulator's process: no messages, no files
  - workers stay alive between futures, so nothing is loaded twice
  - one shared brain answers all robots at once (teach/fast/brain.py); ten copies of it slowed each other ten times
  - robots can share what they learn while they run: before every grab a robot reads the board of all finished grabs (teach/fast/hive.py)
Only for futures.  Anything judged as "real" still uses the camera path (teach/rax_mem/world.py).
    python -m teach.fast.lane [layouts=1] [workers=10]      demo: 10 futures side by side, shown at http://127.0.0.1:8792"""
import os, sys, json, time, struct, fcntl, numpy as np
from multiprocessing import get_context
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); WALL = os.path.join(ROOT, "teach", "out", "wall"); LOCK = os.path.join(ROOT, "teach", "out", "sim.lock")
WEIGHT = dict(light=.058, w200=.200, middle=.350, w500=.500, heavy=.700); CAND = [(c, z) for z in (.010, .007) for c in (.66, .72, .80, .88, .96)]; CAP = 1300; KEEP = 400      # ticks: a future ends once the ball has stayed up in the hand for 8 s.  The old 2 s rule passed grips that dropped the heavy ball a few seconds later


class Kept(BaseException): pass      # ends a future early; not an Exception, so the skill's own error handling lets it through


W = {}      # what a worker keeps between futures


def one_at_a_time():
    """only one batch of simulations on this Mac at once: two at a time made both about ten times slower"""
    os.makedirs(os.path.dirname(LOCK), exist_ok=True); f = open(LOCK, "w")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise SystemExit("another simulation batch is running; wait for it or stop it first")
    return f


def start(brain=None):
    if brain is not None: pipes, q = brain; me = q.get(); [p.close() for i, p in enumerate(pipes) if i != me]; from teach.fast.brain import Ask; enc, dec = Ask(pipes[me]).pair()
    import mujoco
    class NoCamera:
        def __init__(self, *a, **k): pass
        def enable_depth_rendering(self): pass
    mujoco.Renderer = NoCamera
    import teach.rax_pick.env as E; from teach.rax_pick.tools import Tools, Refused, K, r3
    from teach.rax_mem.world import SKILL; import tempfile; sys.path.insert(0, os.environ.get("G1_SKILL") or SKILL); import perception, motion, pick
    E.Live = lambda *a, **k: None

    class FastTools(Tools):
        def _obs(self):
            e = self.e; q = e.encoders(); fp, ft = e.fingers(); self.frame += 1
            return dict(step=e.steps, joint_positions_rad=r3(q), finger_positions_rad=r3(fp), finger_torques_nm=r3(ft), commanded_joints_rad=r3(e.q_cmd), commanded_hands=r3(e.h_cmd), hands_pelvis=self._hands(q), rgb_png="%05d.png" % self.frame, level_from_pelvis=np.round(self._level(), 6).tolist())

    class Eyes:      # stands in for the skill's picture analysis; same outputs, same frame (level, from the pelvis)
        def __init__(self): self.c = None; self.n = 0; self.r = E.BALL_R; self.frac = 0.; self.table = None; self.seen = False; self.rng = np.random.default_rng(7)
        def _at(self, obs, x): e = W["T"].e; return np.array(obs["level_from_pelvis"]) @ (e.d.xmat[e.pel].reshape(3, 3).T @ (np.asarray(x) - e.d.xpos[e.pel]))
        def _look(self, obs):
            e = W["T"].e; b = e.d.xpos[e.ball]; up = b[2] - e.table_h
            if not (.012 < up < .5 and abs(b[1]) < .6 and b[0] < 1.): self.frac = 0.; return False
            self.c = self._at(obs, b) + self.rng.normal(0, .001, 3); self.n = 2000; self.frac = 1.; self.seen = True; return True
        def acquire(self, obs):
            e = W["T"].e; b = e.d.xpos[e.ball]
            if b[2] - e.table_h > .09 or not self._look(obs): return False
            self.table = dict(z=float(self._at(obs, [b[0], b[1], e.table_h])[2]), x_near=float(self._at(obs, [e.m.body_pos[e.tab][0] - .3, b[1], e.table_h])[0])); return True
        def update(self, obs): return self.c if self._look(obs) else None

    def call(ctx, tool, **a):
        T = W["T"]
        try: return T._obs() if tool == "g1_observe" else getattr(T, "t_" + tool)(**a)
        except (Refused, TypeError, ValueError, KeyError) as x: return dict(error=type(x).__name__, message=str(x))
        finally:
            if tool == "g1_step" and T.e.steps >= E.LIMIT_STEPS: pass
    motion.call = call; pick.BallTracker = Eyes; pick.log = lambda *a: (W["say"].append(" ".join(map(str, a))), W["grab"]() if a and a[0] == "attempt" else None)
    E.PickEnv.ort_threads = 1; init = E.PickEnv._sonic_init
    def one(self):
        if brain is not None: self.enc, self.dec, self.enc_in, self.dec_in = enc, dec, "e", "d"
        else: self.ort_threads = 1; init(self)
    E.PickEnv._sonic_init = one; E.LIMIT_STEPS = CAP; pick.MAX_STEP = CAP - 10
    T = FastTools(tempfile.mkdtemp(prefix="g1fast_")); from teach.fast.senses import fit; fit(T.e); act = T.e._sonic_act; T.e.blow = 0
    def count(*a, **k): T.e.blow += int(sum(w.number for w in T.e.d.warning[4:7])); [setattr(w, "number", 0) for w in T.e.d.warning]; return act(*a, **k)      # a blown-up simulation resets itself silently
    T.e._sonic_act = count; b = T.e.ball; W.update(own=(pick.CLOSE, pick.DZ), T=T, E=E, pick=pick, log=[], base=(float(T.e.m.body_mass[b]), T.e.m.body_inertia[b].copy()), mj=mujoco, physics=T.e._physics)


def future(j):
    """j: dict(slot, seed, layout=[table height, near edge, ball past the edge, ball sideways], belief, close, dz, reflex, show)"""
    if not W: start()
    T, E, pick, mujoco = W["T"], W["E"], W["pick"], W["mj"]; e = T.e; m = e.m; t0 = time.perf_counter(); b = e.ball; mass = WEIGHT[j["belief"]]
    m.body_mass[b] = mass; m.body_inertia[b] = W["base"][1] * mass / W["base"][0]; g = m.geom("ball").id; m.geom_priority[g] = 1; m.geom_friction[g, 0] = 1.; mujoco.mj_setConst(m, mujoco.MjData(m)); e._physics = W["physics"]; R = None
    if j.get("reflex"): from teach.reflex.reflex_core import install, SETTINGS; R = install(e, SETTINGS[j["reflex"]])
    f = np.random.default_rng; left = [True]
    class Fix:      # hands reset() the seen layout in place of its random draws
        def __init__(self, r): self.r = r; self.v = list(j["layout"])
        def uniform(self, lo, hi): return self.v.pop(0) if self.v else self.r.uniform(lo, hi)
        def __getattr__(self, n): return getattr(self.r, n)
    def rng(x=None):
        if left[0]: left[0] = False; return Fix(f(x))
        return f(x)
    e.hook = None; np.random.default_rng = rng
    try: e.reset(j["seed"])
    finally: np.random.default_rng = f
    T.live = True; T.fresh = None; e.blow = 0; out = None; own = j.get("close") is None; G = dict(n=0, best=0, top=0, close=W["own"][0] if own else j["close"], dz=W["own"][1] if own else j["dz"], open=False, all=[]); hive = None; tb = m.body_pos[e.tab]
    if j.get("board"): from teach.fast.hive import Hive; hive = Hive(j["board"], j["slot"], j["share"], j["seed"])
    def finish():      # one grab is over: put what happened on the board, straight away
        if G["open"]: G["open"] = False; G["all"].append(round(G["best"] / 50, 2)); hive and hive.tell(G["close"], G["dz"], G["best"], G["best"] >= KEEP)
    def grab():        # a new grab is about to start: read the board first
        finish(); G.update(n=G["n"] + 1, best=0, open=True)
        if hive: G["close"], G["dz"] = hive.choose()
        pick.CLOSE, pick.DZ = G["close"], G["dz"]
    W["grab"] = grab; W["say"] = say = []; ev = j.get("evidence") and os.environ.get("G1_EVIDENCE"); rows = []; ids = {s: (m.body(s + "_wrist_yaw_link").id, 0 if s == "left" else 7) for s in ("left", "right")}
    def feel(q):      # what a robot could feel, plus where the ball really was
        s = "left" if q.h_cmd[0] >= q.h_cmd[1] else "right"; w, k = ids[s]; d = q.d; rel = d.xmat[w].reshape(3, 3).T @ (d.xpos[b] - d.xpos[w]); rows.append([q.steps, G["n"], s, "%.2f" % q.h_cmd[int(k > 0)], *("%.3f" % x for x in d.qpos[q.hq[k:k + 7]]), *("%.2f" % x for x in d.actuator_force[q.ha[k:k + 7]]), *("%.1f" % (1000 * x) for x in rel), "%.1f" % (100 * (d.xpos[b][2] - .0335 - q.table_h)), "%.2f" % (q.held / 50)])
    if j.get("show"): out = open(os.path.join(WALL, "%s_%d_%d.bin" % (j["show"], j["slot"], j.get("turn", 0))), "wb")
    def hook(q):
        G["best"] = max(G["best"], q.held)
        G["top"] = max(G["top"], q.held)
        if out and q.steps % 2 == 0:
            out.write(struct.pack("<9f", q.steps / 50, q.held, float(q.fell), float(q.success), tb[0], q.table_h, G["close"], G["dz"], G["n"]) + q.d.qpos.astype("<f4").tobytes())
            if q.steps % 10 == 0: out.flush()
        if ev and q.steps % 5 == 0: feel(q)
        if q.held >= KEEP: raise Kept
    e.hook = hook; pick.CLOSE, pick.DZ = G["close"], G["dz"]; said = None
    try:
        said = pick.main(None)
        if e.steps < CAP and not e.fell: e._run(np.tile(np.concatenate([e.q_cmd, e.h_cmd]), (min(150, CAP - e.steps), 1)))
    except Kept: pass
    finish()
    if out: out.close()
    if ev:
        with open(os.path.join(ev, j["evidence"] + ".csv"), "w") as f: f.write("step,grab,side,squeeze_command," + ",".join("pos_%s" % x for x in ("thumb0", "thumb1", "thumb2", "index0", "index1", "middle0", "middle1")) + "," + ",".join("torque_%s" % x for x in ("thumb0", "thumb1", "thumb2", "index0", "index1", "middle0", "middle1")) + ",ball_in_hand_x_mm,ball_in_hand_y_mm,ball_in_hand_z_mm,ball_above_table_cm,held_s\n" + "".join(",".join(map(str, x)) + "\n" for x in rows))
        open(os.path.join(ev, j["evidence"] + ".txt"), "w").write("\n".join(say) + "\n")
    return dict(slot=j["slot"], turn=j.get("turn", 0), seed=j["seed"], belief=j["belief"], close=G["close"], dz=G["dz"], reflex=j.get("reflex"), kept=G["top"] >= KEEP, held_s=G["all"], why=None if said is None or said.get("ok") else str(said.get("why"))[-600:], success=bool(e.success), fell=bool(e.fell), sim_s=e.steps / 50, wall=round(time.perf_counter() - t0, 2), attempts=G["n"], blowups=e.blow, stats=R.stats() if R else None)


def play(jobs): return [future(j) for j in jobs]      # one robot working through its own list, in order


class Futures:
    """keep one of these open; each call to ask() is a fresh set of futures.  shared=False gives every robot its own copy of the brain (the old, slow way)"""
    def __init__(self, workers=10, shared=True):
        self.lock = one_at_a_time(); os.makedirs(WALL, exist_ok=True); C = get_context("spawn"); self.n = workers; self.brain = None; init = ()
        if shared:
            from teach.fast.brain import serve, NPZ, SLOTS
            assert workers <= SLOTS and os.path.exists(NPZ), "run teach.fast.brain.export() once, and use at most %d workers" % SLOTS
            two = [C.Pipe() for _ in range(workers)]; q = C.Queue(); [q.put(i) for i in range(workers)]; ready = C.Event(); self.brain = C.Process(target=serve, args=([a for a, _ in two], ready), daemon=True); self.brain.start(); ready.wait(60); init = (([b for _, b in two], q),)
        self.p = C.Pool(workers, initializer=start, initargs=init)
        if shared: self.keep = two
    def ask(self, jobs, show=None, title="", board=None):
        """jobs with the same slot are played one after another by the same robot"""
        if show:
            for f in os.listdir(WALL): os.unlink(os.path.join(WALL, f))      # only the last set is kept for the view
        jobs = [{**j, "show": show, "turn": sum(x["slot"] == j["slot"] for x in jobs[:i])} for i, j in enumerate(jobs)]; slots = sorted({j["slot"] for j in jobs}); info = dict(id=show, title=title, started=time.time(), board=board, robots=len(slots), jobs=[dict(slot=j["slot"], turn=j["turn"], ball=j["belief"], reflex=bool(j.get("reflex"))) for j in jobs])
        if show: self.note(info)
        R = sum(self.p.imap_unordered(play, [[j for j in jobs if j["slot"] == s] for s in slots], 1), [])
        if show: self.note({**info, "ended": time.time(), "robot_s": sum(r["sim_s"] for r in R)})
        return sorted(R, key=lambda r: (r["slot"], r["turn"]))
    @staticmethod
    def note(info): t = os.path.join(WALL, "wall.tmp"); json.dump(info, open(t, "w")); os.replace(t, os.path.join(WALL, "wall.json"))
    def close(self):
        self.p.close(); self.p.join(); self.lock.close()
        if self.brain: self.brain.terminate()


def layout(seed):
    """a random practice layout, drawn as the simulator draws it"""
    r = np.random.default_rng(seed); h = r.uniform(.70, .80); edge = r.uniform(.29, .32); return [h, edge, r.uniform(.07, .15), r.uniform(-.25, .25)]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1; w = int(sys.argv[2]) if len(sys.argv) > 2 else 10; t = time.time(); F = Futures(w)
    F.p.map(len, [[]] * w); print("workers ready in %.1f s" % (time.time() - t), flush=True)
    for s in range(n):
        t = time.time(); R = F.ask([dict(slot=i, seed=820000 + s, layout=layout(820000 + s), belief="heavy", close=c, dz=z) for i, (c, z) in enumerate(CAND)], show="demo%d" % s, title="Heavy ball, 10 ways to grip it"); x = time.time() - t; rob = sum(r["sim_s"] for r in R)
        print("10 futures in %.1f s: %.0f s of robot time, %.0f times faster than real time; kept %d of 10; mean %.1f s each; blow-ups %d" % (x, rob, rob / x, sum(r["kept"] for r in R), np.mean([r["wall"] for r in R]), sum(r["blowups"] for r in R)), flush=True)
    F.close()
