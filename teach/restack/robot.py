"""The agent's only door to the robot:   ./robot run FILE [--layout N[,N..]] [--from BOOKMARK]      ./robot judge FILE [--layout N[,N..]]
FILE defines main(bot).  Several layouts run at the same time; the first one is shown in the live window.  Only sensors, cameras and moves go through; true positions stay in here."""
import os, sys, re, json, time, copy, pickle, argparse, traceback, numpy as np, mujoco, cv2
from multiprocessing import Pool
from teach.live.publish import Live
from teach.pm_tracker import DEFAULT, DT
from teach.restack import arms as A, room as R
from teach.restack.arms import Hands, RIGHT, wrap
from teach.restack.show import say
from teach.restack import reward as W
HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent"); PRACTICE = (1, 2, 3, 4, 5, 6); LOG = os.path.join(R.OUT, "agent_runs.jsonl"); LESSONS = os.path.join(HOME, "memory", "lessons.jsonl")
KEEP = "tilted b13 bow_goal bow_rate hist last_act delta q_cmd steps limit fell lean imu_bias up up_goal up_rate h h_goal v walk yaw Q corr want est L rng level twist raised".split()
BAN = re.compile(r"_robot|mujoco|\bteach\b|__|xpos|qpos|xmat|importlib|\beval\b|\bexec\b|subprocess|\bos\b|\bsys\b|getattr|\bopen\(|pickle|inspect|globals|gc\b")


class Bot:
    """what the coding agent can use"""
    def __init__(self, w, tag): self._robot = w; self._tag = tag; self.memory = {}; self._n = 0; self._shots = {}; self._judge = W.Judge(w)

    # -- senses
    def where(self): p = np.mean([self._robot.place() for _ in range(10)], 0); return dict(x=float(p[0]), y=float(p[1]), heading=float(p[2]))
    def sense(self):
        w = self._robot; h, f, n = w.hand_now(); a, t = w.fingers(); return dict(time=w.steps * DT, hand=h.round(4).tolist(), fingers_heading=float(np.arctan2(f[1], f[0])), palm_tilt_deg=float(np.degrees(np.arcsin(np.clip(n[2], -1, 1)))), finger_loads=np.abs(t[7:]).round(2).tolist(), finger_angles=a[7:].round(2).tolist(), closed=float(w.h_goal[1]), lean_deg=w.tilt(), **self.where())

    def capture(self, camera="front", name=None):
        """photo + distance picture of what the robot sees now.  camera: front (level) or down.  Returns dict(image, file, id); image is RGB 640x480"""
        w = self._robot; cam = dict(front="eyes", down="head")[camera]; w.rgb.update_scene(w.d, cam); w.dep.update_scene(w.d, cam); im = w.rgb.render().copy(); z = w.dep.render().astype(float); z += w.rng.normal(0, 1, z.shape) * (.001 + .002 * z * z); z[(z < .15) | (z > 5)] = np.nan
        w.rgb.enable_segmentation_rendering(); w.rgb.update_scene(w.d, cam); g = w.rgb.render()[:, :, 0]; w.rgb.disable_segmentation_rendering(); own = np.isin(g, [i for i in range(w.m.ngeom) if w.m.body_rootid[w.m.geom_bodyid[i]] == w.m.body_rootid[w.pel]]); z[cv2.dilate(own.astype(np.uint8), np.ones((7, 7))) > 0] = np.nan          # I know where my own body is: never take it for a thing
        self._n += 1; name = re.sub(r"\W", "_", name or "%s_%d" % (camera, self._n)); f = os.path.join(HOME, "captures", "%s_%s.png" % (name, self._tag)); cv2.imwrite(f, im[:, :, ::-1]); P, Rm, q = w.base(); k = w._fk(q); i = w.m.camera(cam).id; C = Rm @ k.cam_xmat[i].reshape(3, 3); fl = 240 / np.tan(np.radians(w.m.cam_fovy[i]) / 2); self._shots[name] = (z, P + Rm @ k.cam_xpos[i], C, fl); return dict(image=im, file="captures/" + os.path.basename(f), id=name)

    def look(self, name="look"):
        """one tiled picture of everything I see now: level camera, camera that looks down, and a close-up around my right hand from the camera that sees it best.  Returns dict(image, file, shots: {front, down})"""
        S = {c: self.capture(c, "%s_%s" % (name, c)) for c in ("front", "down")}; h = self._robot.hand_now()[0]; T = [cv2.resize(S[c]["image"], (480, 360)) for c in S]; best = None
        for c, s in S.items():
            _, P, C, fl = self._shots[s["id"]]; q = C.T @ (h - P); u, v = (319.5 + fl * q[0] / -q[2], 239.5 - fl * q[1] / -q[2]) if q[2] < -.1 else (-1, -1)
            if 0 < u < 640 and 0 < v < 480 and (best is None or np.hypot(u - 320, v - 240) < best[0]): best = (np.hypot(u - 320, v - 240), c, int(np.clip(u, 100, 540)), int(np.clip(v, 75, 405)))
        close = cv2.resize(S[best[1]]["image"][best[3] - 75:best[3] + 75, best[2] - 100:best[2] + 100], (480, 360)) if best else np.zeros((360, 480, 3), np.uint8); T = T + [np.ascontiguousarray(close)]
        for t, l in zip(T, ("AHEAD", "DOWN", "MY HAND, CLOSE" if best else "MY HAND IS OUT OF VIEW")): cv2.rectangle(t, (0, 0), (16 + 13 * len(l), 30), (0, 0, 0), -1); cv2.putText(t, l, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        im = np.hstack(T); f = os.path.join(HOME, "captures", "%s_%s.png" % (re.sub(r"\W", "_", name), self._tag)); cv2.imwrite(f, im[:, :, ::-1]); return dict(image=im, file="captures/" + os.path.basename(f), shots=S)

    def locate(self, shot, u, v):
        """room position (x, y, z) in metres of the thing at pixel column u, row v of a capture; None where the distance is unknown"""
        z, P, C, fl = self._shots[shot["id"] if isinstance(shot, dict) else shot]; u, v = int(round(u)), int(round(v)); s = z[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
        if not np.isfinite(s).any(): return None
        r = np.nanmedian(s); return (P + C @ np.array([(u - 319.5) / fl * r, -(v - 239.5) / fl * r, -r])).tolist()

    def points(self, shot, step=2):
        """all pixels at once: room positions (n, 3), colours 0..1 (n, 3), pixel (u, v) (n, 2).  Much faster than locate in a loop"""
        z, P, C, fl = self._shots[shot["id"]]; v, u = np.mgrid[0:480:step, 0:640:step]; r = z[v, u]; k = np.isfinite(r); u, v, r = u[k], v[k], r[k]; return P + np.stack([(u - 319.5) / fl * r, -(v - 239.5) / fl * r, -r], 1) @ C.T, shot["image"][v, u] / 255., np.stack([u, v], 1)

    # -- moves
    def turn(self, heading, limit=12, hold=False): w = self._robot; w.guard = hold; r = w.turn(heading, limit=limit); lost = hold and w.lost(); w.guard = False; w.stand(.4); return dict(ok=bool(r), lost=bool(lost), **self.where())
    def walk(self, x, y, heading, speed=.4, limit=20, hold=False): w = self._robot; w.guard = hold; r = w.line(x, y, heading, fast=min(speed, .4), limit=limit); lost = hold and w.lost(); w.guard = False; w.stand(); return dict(ok=bool(r), lost=bool(lost), **self.where())
    def go(self, x, y, heading, avoid=(), hold=False, limit=40):
        """walk to (x, y), face heading, stand still.  My body does the rest by itself: turning, steps to any side, going around the things in avoid [(x, y, radius)], staying off the racks, correcting until I am there"""
        w = self._robot; w.guard = hold; ok = w.go(float(x), float(y), float(heading), [tuple(map(float, a)) for a in avoid], limit=limit); lost = hold and w.lost(); w.guard = False
        if lost: w.stand()
        return dict(ok=bool(ok), lost=bool(lost), **self.where())
    def bend(self, seconds=3.): z = self._robot.bow(True, max(2., float(seconds))); return dict(hips_height=round(float(z), 3), hand=self._robot.hand_now()[0].round(4).tolist())
    def rise(self, seconds=3.): z = self._robot.bow(False, max(2., float(seconds))); return dict(hips_height=round(float(z), 3), hand=self._robot.hand_now()[0].round(4).tolist())
    def reach_low(self, xyz, heading, seconds=1., tol=.012, extra=3., near=False, below=None): e = self._robot.low(np.array(xyz, float), heading, seconds, tol=tol, extra=extra, near=near, below=below); return dict(error=e, hand=self._robot.hand_now()[0].round(4).tolist())
    def wait(self, seconds): self._robot.run(float(np.clip(seconds, .02, 20)))
    def reach(self, xyz, heading, seconds=1., tol=.01, extra=1.5, roll=0., still=False): self._robot.still = bool(still); e = self._robot.move(np.array(xyz, float), heading, seconds, tol=tol, extra=extra, roll=float(np.clip(roll, -.5, 1.4))); return dict(error=e, hand=self._robot.hand_now()[0].round(4).tolist())
    def swing(self, xyz, heading, seconds=1.5, roll=0.):
        w = self._robot; P, Rm, q = w.base(); F = Rm.T @ w.frame(heading); sd = DEFAULT.copy(); sd[RIGHT] = A.ELBOW; a, e = w.solve(Rm.T @ (np.array(xyz, float) - P), F @ [1, 0, 0], F @ [0, np.cos(roll), np.sin(roll)], sd, True, iters=80); w.pose(a[RIGHT], a[[12, 13, 14]], seconds); return dict(planned_error=e, hand=w.hand_now()[0].round(4).tolist())
    def press(self, drop, heading, force=6., roll=0., at=None):
        """lower my hand until the part in it touches something"""
        self._robot.still = True; t, z, f = self._robot.press(float(np.clip(drop, .005, .12)), heading, force=force, roll=roll, at=None if at is None else np.array(at[:2], float)); return dict(touched=bool(t), lowered=round(z, 4), force=round(f, 1), lean_deg=round(self._robot.lean_hand(), 1))
    def nudge(self, xyz, heading, seconds=.6, tol=.006, extra=.6, calm=False):
        """small straight move (up to about 10 cm) that keeps my torso and my elbow posture: no jump.  calm: does not swing past the goal"""
        e = self._robot.slide(np.array(xyz, float), heading, float(np.clip(seconds, .1, 6)), tol=tol, extra=float(np.clip(extra, 0, 5)), lag=3 if calm else 0); return dict(error=e, hand=self._robot.hand_now()[0].round(4).tolist())
    def upright(self, heading, foot=.1, seconds=.4, extra=1., lean=(0, 0)):
        """turn my hand upright; the foot of the part (foot m below my hand) stays where it is.  lean (x, y) in degrees: let my hand lean this far towards +x, +y instead, when the part sits crooked in it.  Returns the error that is left (deg)"""
        ax = np.sin(np.radians(np.clip(np.array(lean, float), -20, 20)))
        return dict(lean_deg=round(self._robot.upright(heading, float(np.clip(foot, 0, .2)), float(np.clip(seconds, .1, 3)), float(np.clip(extra, 0, 3)), axis=ax), 1), hand=self._robot.hand_now()[0].round(4).tolist())
    def let_go(self, heading, seconds=1.2, lean=(0, 0)):
        """open my fingers slowly while my arm keeps my hand exactly here: with grip() alone it drifts up to 5 cm and pushes the part over"""
        w = self._robot; h0 = np.mean([w.hand_now()[0] for _ in range(10)], 0); c = float(w.h_goal[1]); w.slide(h0, heading, float(np.clip(seconds, .3, 5)), tol=0., extra=.3, axis=np.sin(np.radians(np.clip(np.array(lean, float), -20, 20))), fingers=lambda a: c * (1 - a)); w.h_goal[1] = 0.; h = np.mean([w.hand_now()[0] for _ in range(10)], 0); return dict(moved=(h - h0).round(4).tolist(), hand=h.round(4).tolist(), finger_loads=self.sense()["finger_loads"])
    def squeeze(self, close, xyz, heading, seconds=.9):
        """close my fingers while my arm moves slowly to this place and stays there, without a jump (close_at() plans anew all the time and sometimes throws my hand 4 to 25 cm away)"""
        w = self._robot; c0 = float(w.h_goal[1]); c1 = float(np.clip(close, 0, 1.3)); e = w.slide(np.array(xyz, float), heading, float(np.clip(seconds, .1, 5)), tol=0., extra=.2, lag=3, fingers=lambda a: c0 + a * (c1 - c0)); w.h_goal[1] = c1; return dict(error=e, finger_loads=self.sense()["finger_loads"], finger_angles=self.sense()["finger_angles"])
    def posture(self, xyz, heading):
        """choose one good posture for my hand at a place; reach(..., still=True) then takes this torso posture and keeps it"""
        return dict(planned_error=round(float(self._robot.plan(np.array(xyz, float), heading)), 4))
    def tuck(self, seconds=1.4, roll=0., level=0.): self._robot.carry(seconds, float(np.clip(roll, -.5, 1.65))); self._robot.level = float(level) if roll > .5 and level is not None else None
    def lift(self, up=True, seconds=4.5, level=0.):
        """raise what I hold from my chest to shoulder height (or back down), level all the way so that it does not slide.  I must stand clear of a rack"""
        self._robot.lift(bool(up), max(2.5, float(seconds)), float(level)); return dict(hand=self._robot.hand_now()[0].round(4).tolist(), lean_deg=self._robot.tilt())
    def grip(self, close, seconds=.9): (self._robot.unlevel() if close < .5 else None); self._robot.h_goal[1] = float(np.clip(close, 0, 1.3)); self._robot.run(seconds); return self.sense()["finger_loads"]

    def close_at(self, close, xyz, heading, seconds=.9):
        """close my fingers while my arm keeps my hand at this place: otherwise it drifts up to 2 cm while they close"""
        w = self._robot; w.still = False; w.h_goal[1] = float(np.clip(close, 0, 1.3)); e = w.move(np.array(xyz, float), heading, .1, tol=0., extra=max(.1, float(seconds) - .1)); return dict(error=e, finger_loads=self.sense()["finger_loads"])

    # -- notes and bookmarks
    def note(self, text):
        print("[%s] %s" % (self._tag, text), flush=True)
        if self._robot.live: say(str(text)[:300], kind="note")
    def finish(self, step, part, at=None):
        """I say that a small step is finished (find, stand, bend, above, down, grip, lift, rise, chest).  The judge scores it from the true physics; the score is shown to people and to the coding agent after the run, never to the running skill"""
        r, l, why, fines = self._judge.mark(step, part, at)
        if self._robot.live: say("%s: +%.1f, loss %.1f (%s)%s" % (W.SAY[step], r, l, why, "".join("  %s, -%.1f" % (f, W.FINE[f]) for f in fines)), l < .2 * W.STEPS[step] and not fines, "reward")
    def remember(self, about, lesson, **facts):
        """write a lesson into my own lasting memory (kept between runs)"""
        r = dict(t=round(time.time(), 1), about=about, lesson=str(lesson)[:300], layout=self._tag, **{k: (v if isinstance(v, (str, bool, int)) or v is None else np.round(v, 4).tolist()) for k, v in facts.items()}); f = os.open(LESSONS, os.O_WRONLY | os.O_CREAT | os.O_APPEND); os.write(f, (json.dumps(r) + "\n").encode()); os.close(f)
        if self._robot.live: say(r["lesson"], kind="learn")
    def recall(self, about):
        """all lessons I wrote about this, oldest first"""
        return [r for r in map(json.loads, open(LESSONS)) if r["about"] == about] if os.path.exists(LESSONS) else []
    def bookmark(self, name):
        """remember this moment (robot, parts and bot.memory), to practise from it later with --from NAME"""
        w = self._robot; d = w.d; s = dict(q=d.qpos.copy(), v=d.qvel.copy(), a=d.qacc_warmstart.copy(), c=d.ctrl.copy(), t=d.time, py=copy.deepcopy({k: getattr(w, k, None) for k in KEEP}), g=copy.deepcopy({k: v for k, v in w.gait.__dict__.items() if k not in ("e", "f")}), mem=copy.deepcopy(self.memory)); pickle.dump(s, open(os.path.join(HOME, "bookmarks", "%s_%s.pkl" % (re.sub(r"\W", "_", name), self._tag)), "wb"))


def short(v):
    if isinstance(v, dict): return ", ".join("%s %s" % (k.replace("_", " "), short(x)) for k, x in v.items() if k in ("ok", "lost", "hips_height", "error", "planned_error", "hand", "x", "y", "heading", "file", "finger_loads", "lean_deg"))
    if isinstance(v, (list, tuple, np.ndarray)): return "[" + ", ".join(short(x) for x in v) + "]"
    return "%.3g" % v if isinstance(v, (float, np.floating)) else str(v)


def shown(name, kind):
    """every sense and move of the robot on screen also goes to the live window"""
    f = getattr(Bot, name)
    def g(self, *a, **k):
        top = not getattr(self, "_busy", False) and self._robot.live
        if top: self._busy = True; t = self._robot.steps
        try: r = f(self, *a, **k)
        finally:
            if top: self._busy = False
        if top: say("%s(%s)" % (name, ", ".join([short(x) for x in a] + ["%s=%s" % (n, short(x)) for n, x in k.items()])) + ("  →  " + short(r) if r is not None else ""), kind=kind, img=os.path.basename(r["file"]) if name in ("look", "capture") else None)
        return r
    setattr(Bot, name, g)


for n in ("go", "turn", "walk", "wait", "bend", "rise", "reach_low", "reach", "swing", "tuck", "lift", "close_at", "grip", "press"): shown(n, "move")
for n in ("look", "capture", "sense", "where"): shown(n, "sense")


def restore(w, s):
    m, d = w.m, w.d; mujoco.mj_resetData(m, d); d.qpos[:] = s["q"]; d.qvel[:] = s["v"]; d.qacc_warmstart[:] = s["a"]; d.time = s["t"]; d.ctrl[:] = s.get("c", 0)
    for k, v in s["py"].items(): setattr(w, k, v)
    if len(w.Q[0]) == 32: w.Q = [np.append(q, 0.) for q in w.Q]; w.b13 = np.zeros(13); w.bow_goal = np.zeros(13)          # moments saved before I could bend
    for k, v in s["g"].items(): setattr(w.gait, k, v)
    R.dress(m, w.L); mujoco.mj_forward(m, d); return s["mem"]


def seats(w):
    """how many parts stand upright inside their own tray"""
    n = 0
    for s, p in enumerate(w.L["want"]):
        if p is not None: x, y, z = R.place(s); q = w.d.xpos[w.pid[p]]; n += bool(np.hypot(q[0] - x, q[1] + y) < .03 and abs(q[2] - z) < .01 and w.d.xmat[w.pid[p]][8] > .99)
    return n


def go(a):
    file, seed, start, live = a; w = go.w = getattr(go, "w", None) or Hands(); label = "%s, layout %d" % (os.path.basename(file)[:-3].replace("_", " "), seed); w.reset(seed, label, publish=False); b = Bot(w, "L%d" % seed)
    if start:
        f = os.path.join(HOME, "bookmarks", "%s_L%d.pkl" % (start, seed))
        if not os.path.exists(f): return seed, None, 0, "no bookmark %s for layout %d" % (start, seed), 0, None
        b.memory = restore(w, pickle.load(open(f, "rb"))); b._judge = W.Judge(w)
    w.live = Live("restack", label, w.m.nq, seed=int(seed)) if live else None; t = w.steps; out = None; sys.path.insert(0, os.path.dirname(file))
    try: env = {}; exec(compile(open(file).read(), file, "exec"), env); out = env["main"](b); why = ""
    except RuntimeError as x: why = str(x)
    except Exception: why = traceback.format_exc()[-1500:]
    if w.live: say("stopped: " + why.strip().split("\n")[-1] if why else "finished: " + str(out)[:200], not why, "result")
    if w.live and not w.fell:
        try: w.run(1.)
        except RuntimeError: pass
    return seed, out, seats(w), why + (" (the robot fell)" if w.fell else ""), (w.steps - t) * DT, b._judge.total() if b._judge.marks else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="./robot"); ap.add_argument("what", choices=["run", "judge"]); ap.add_argument("file"); ap.add_argument("--layout", default="1"); ap.add_argument("--from", dest="start"); o = ap.parse_args(); file = os.path.realpath(os.path.join(HOME, o.file)); Ls = [int(v) for v in o.layout.split(",")][:6]; hidden = os.path.exists(os.path.join(R.OUT, "allow_hidden"))
    if not file.startswith(os.path.join(HOME, "skill") + os.sep): sys.exit("FILE must be inside skill/")
    if not hidden and any(v not in PRACTICE for v in Ls): sys.exit("practice layouts are 1 to 6")
    for f in os.listdir(os.path.dirname(file)):
        if f.endswith(".py"):
            hit = BAN.search(open(os.path.join(os.path.dirname(file), f)).read())
            if hit: sys.exit("%s uses '%s': only the bot's own tools, numpy, cv2, math and time are allowed" % (f, hit.group()))
    t = time.time(); J = [(file, v, o.start if o.what == "run" else None, i == 0) for i, v in enumerate(Ls)]
    if len(J) == 1: res = [go(J[0])]
    else:
        with Pool(min(5, len(J))) as pool: res = pool.map(go, J, 1)
    for s, out, n, why, sec, _ in res:
        print("layout %d: robot time %.0f s, returned %r%s%s" % (s, sec, out, ", JUDGE: %d of 5 parts in the right slot" % n if o.what == "judge" else "", ("\n  stopped: " + why) if why else ""))
    G = {r[0]: r[5] for r in res if r[5]}
    if G:
        text, tab = W.table(file, G); print(text); say("Reward %.1f of %.0f, loss %.1f. Next I work on: %s" % (tab["reward"], tab["full"], tab["loss"], tab["weak"]), tab["before"] is None or tab["reward"] >= tab["before"], "reward")
    if o.what == "judge": say("Judge, whole job: " + ", ".join("%d of 5" % r[2] for r in res), all(r[2] == 5 for r in res))
    open(LOG, "a").write(json.dumps(dict(t=time.time(), what=o.what, file=o.file, layouts=Ls, start=o.start, seats=[r[2] for r in res], why=[r[3][:200] for r in res], real_s=round(time.time() - t, 1))) + "\n"); print("took %.0f s" % (time.time() - t))
