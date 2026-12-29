"""One permanent window on every trial.   .venv/bin/python teach/live/viewer.py [port]     -> http://127.0.0.1:8791
Reads only: published motion (teach/out/live), the practice session's tool log and camera frames, and formal results.  Never talks to the robot server."""
import os, sys, json, time, glob, re, threading, ast, colorsys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, mujoco, cv2
from teach.live.publish import DIR
from teach.pm_tracker import XML
from teach.rax_pick.env import build, JOINTS

WS = os.path.join(ROOT, "teach", "rax_pick", "workspace"); LOG = os.path.join(WS, "frames", "tool_log.jsonl"); PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html"); RES = os.path.join(ROOT, "teach", "out", "rax_pick")
LOCK = threading.Condition(); JPG = {"main": b"", "head": b""}; SEQ = [0]; CAM = dict(az=150., el=-18., dist=2.3); STATE = [{}]; PICK = [None]; SEEN = dict(main=0., wall=0.); WALLST = [{}]; WALLJPG = [b""]; ASKED = [0]
WALL = os.path.join(ROOT, "teach", "out", "wall"); TW, TH, COLS = 300, 340, 5


class Run:
    def __init__(self, meta):
        self.id = os.path.basename(meta)[:-5]; self.m = json.load(open(meta)); self.bin = meta[:-5] + ".bin"; self.w = 4 + self.m["nq"]; self.rows = np.zeros((0, self.w), np.float32); self.cur = 0.; self.touched = time.time(); self.pos = 0; self.poll()

    def poll(self):
        try:
            with open(self.bin, "rb") as f: f.seek(self.pos); b = f.read()
        except OSError: return
        n = len(b) // (4 * self.w)
        if n: self.rows = np.vstack([self.rows, np.frombuffer(b[:n * 4 * self.w], "<f4").reshape(n, self.w)]); self.pos += n * 4 * self.w; self.touched = time.time()

    @property
    def growing(self): return time.time() - self.touched < 4
    def left(self): return len(self.rows) - 1 - self.cur
    def info(self):
        l = self.rows[-1] if len(self.rows) else np.zeros(4); return dict(kind=self.m["kind"], id=self.id, label=self.m["label"], started=self.m["started"], sim_s=round(float(l[0]), 1), live=self.growing, fell=bool(l[2]), success=bool(l[3]))


class Wall:
    """ten (or fewer) robots side by side: follows the newest set of futures while it runs, then replays it at normal speed"""
    def __init__(self): self.id = None; self.R = None; self.m = self.d = None; self.t = 0.; self.scan = 0.; self.mt = 0
    def load(self):
        try: k = os.path.getmtime(os.path.join(WALL, "wall.json")); j = json.load(open(os.path.join(WALL, "wall.json"))) if k != self.mt else self.j
        except (OSError, ValueError, AttributeError): return
        if j["id"] + str(j["started"]) != self.id: self.id = j["id"] + str(j["started"]); self.S = {x["slot"]: dict(jobs=[], cur=0., rows=np.zeros((0, 9 + self.nq), np.float32), turn=[], files={}) for x in j["jobs"]}; self.live = True; self.again = 0; self.shown = 0
        if k != self.mt:
            self.mt = k; self.j = j
            for z in self.S.values(): z["jobs"] = []
            for x in j["jobs"]: self.S[x["slot"]]["jobs"].append(x)
        for i, z in self.S.items():
            for x in z["jobs"]:
                f = os.path.join(WALL, "%s_%d_%d.bin" % (j["id"], i, x["turn"])); w = 4 * (9 + self.nq)
                try:
                    with open(f, "rb") as h: h.seek(z["files"].get(f, 0)); b = h.read()
                except OSError: continue
                n = len(b) // w
                if n: z["files"][f] = z["files"].get(f, 0) + n * w; z["rows"] = np.vstack([z["rows"], np.frombuffer(b[:n * w], "<f4").reshape(n, -1)]); z["turn"] += [x["turn"]] * n
    def grabs(self, i, z, ended):
        """every finished grab of one robot, read off its own recording: (row where it ended, what happened)"""
        A = z["rows"]
        if z.get("seen") == (len(A), ended): return z["ev"]
        z["seen"] = (len(A), ended); z["ev"] = []; T = np.array(z["turn"])
        if not len(A): return z["ev"]
        key = T * 100 + A[:, 8]; cut = [0, *(np.flatnonzero(np.diff(key)) + 1), len(A)]
        for p, q in zip(cut, cut[1:]):
            h = float(A[p:q, 1].max()) / 50
            if A[p, 8] > 0 and (q < len(A) or ended or h >= 7.95): z["ev"].append((q - 1, dict(me=i, turn=int(T[p]) + 1, close=round(float(A[p, 6]), 2), mm=round(1000 * float(A[p, 7]), 1), held=round(h, 1), ok=h >= 7.95, up=round(100 * float((A[p:q, 9 + self.ballz] - .0335 - A[p:q, 5]).max()), 1), t=float(A[q - 1][0]))))
        return z["ev"]
    def step(self, now, dt):
        if self.m is None: self.m = build(); self.m.vis.global_.offwidth = 960; self.m.vis.global_.offheight = 640; self.d = mujoco.MjData(self.m); self.R = mujoco.Renderer(self.m, TH, TW); self.nq = self.m.nq; self.ballz = self.m.joint("ball_free").qposadr[0] + 2; self.bg = self.m.geom("ball").id; self.tb = self.m.body("table").id; self.R.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; self.R.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        if now - self.scan > .15: self.scan = now; self.load()
        if self.id is None: WALLST[0] = dict(ready=False); return
        ended = "ended" in self.j; T = []; im = np.zeros((TH * -(-len(self.S) // COLS), TW * COLS, 3), np.uint8); im[:] = (32, 20, 13); left = [len(z["rows"]) - 1 - z["cur"] for z in self.S.values()]
        if self.live and ended and max(left) <= 0: self.live = False; self.again = now + 4
        if not self.live and self.again and now > self.again: self.again = 0; [z.update(cur=0.) for z in self.S.values()]
        if not self.live and not self.again and max(left) <= 0: self.again = now + 4
        for n, (i, z) in enumerate(sorted(self.S.items())):
            L = len(z["rows"]) - 1 - z["cur"]; sp = max(1., L / 25) if self.live else 1.; q = dict(slot=i, wait=True, ball=z["jobs"][0]["ball"], reflex=z["jobs"][0]["reflex"], total=len(z["jobs"]))
            if len(z["rows"]):
                z["cur"] = min(len(z["rows"]) - 1., z["cur"] + 25 * dt * sp); c = int(max(0, z["cur"])); a = z["rows"][c]; m, d = self.m, self.d; d.qpos[:] = a[9:]; m.body_pos[self.tb] = [a[4], 0, a[5]]; m.geom_rgba[self.bg] = [.95, .45, .1, 1] if z["jobs"][0]["ball"] == "light" else [.55, .35, .95, 1]
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.azimuth, cam.elevation, cam.distance = CAM["az"], CAM["el"], CAM["dist"] * 1.02; cam.lookat[:] = [d.qpos[0] + .15, d.qpos[1], .78]
                self.R.update_scene(d, cam); y, x = TH * (n // COLS), TW * (n % COLS); im[y:y + TH, x:x + TW] = self.R.render()[:, :, ::-1]; t = z["turn"][c]; ev = [g for k, g in self.grabs(i, z, ended) if k <= c]; same = z["rows"][max(0, c - 700):c + 1]; same = same[(same[:, 8] == a[8]) & (np.array(z["turn"][max(0, c - 700):c + 1]) == t)]; best = float(same[:, 1].max()) / 50
                q.update(wait=False, sim_s=round(float(a[0]), 1), held_s=round(float(a[1]) / 50, 1), fell=bool(a[2]), kept=best >= 7.95, best=round(best, 1), close=round(float(a[6]), 2), mm=round(1000 * float(a[7]), 1), grab=int(a[8]), turn=t + 1, wins=sum(g["ok"] for g in ev), last=c >= len(z["rows"]) - 1 and ended)
            T.append(q)
        WALLJPG[0] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(); B = sorted([(c - k, g) for z, c in ((z, int(z["cur"])) for z in self.S.values()) for k, g in z.get("ev", []) if k <= c], key=lambda x: x[0]); rob = self.j.get("robot_s") or sum(z["rows"][np.searchsorted(z["turn"], t, "right") - 1][0] for z in self.S.values() for t in set(z["turn"])); wall = (self.j.get("ended") or now) - self.j["started"]
        WALLST[0] = dict(ready=True, cols=COLS, title=self.j["title"], live=self.live, running=not ended, tiles=T, speed=round(float(rob) / max(wall, .1), 1), took=round(wall, 1), robot_s=round(float(rob)), board=[g for _, g in B[:12]], shares=bool(self.j.get("board")) and "tell each other" in self.j["title"], known=len(B))


def tail(path, n=200000):
    try:
        with open(path, "rb") as f: f.seek(0, 2); k = f.tell(); f.seek(max(0, k - n)); return f.read().decode("utf8", "replace").splitlines()[1 if k > n else 0:]
    except OSError: return []


def practice():
    """what the working agent is doing by hand, from its own log"""
    L = []; pose = None
    for x in tail(LOG):
        try: L.append(json.loads(x))
        except ValueError: pass
    for x in reversed(L):
        g = re.search(r"'joint_positions_rad': (\[[^\]]*\])", x["reply"]) if x["tool"] == "g1_observe" else None
        if g: q = ast.literal_eval(g.group(1)); pose = (x["t"], x["ep"], np.array(q)) if len(q) == 29 else None; break
    return L, pose


def words(x):
    a, t = x["args"], x["tool"]; g = lambda k: (re.search(r"'%s': ('[^']*'|\[[^\]]*\]|[-\d.]+)" % k, a) or [None, ""])[1].strip("'")
    if t in ("g1_move_hand", "g1_ik"):
        try: p = " to " + ", ".join("%.2f" % v for v in ast.literal_eval(g("position"))) + " m"
        except Exception: p = ""
        s = ("move %s hand" if t == "g1_move_hand" else "work out reach for %s hand") % g("side") + p
    else: s = dict(g1_observe="look (camera and joints)", g1_pixel_to_position="measure distance to points in the image", g1_move_joints="move joints", g1_step="send motion frames", g1_fk="work out hand position", evaluate="check success", rehearse="rehearse its code alone on a new layout", start_episode="start a new practice layout", status="read robot status").get(t, t)
    r = "" if x["ok"] else "refused: " + (re.search(r"'message': ['\"](.*?)['\"]\}?$", x["reply"]) or [None, x["reply"]])[1][:110]
    if t in ("evaluate", "rehearse") and x["ok"]: r = "SUCCESS" if "'success': True" in x["reply"] else "not yet" if t == "evaluate" else "FAILED"
    return dict(t=x["t"], ep=x["ep"], text=s, note=r, ok=x["ok"])


def loop():
    M = {"pick": build(), "g1": mujoco.MjModel.from_xml_path(XML)}; D = {k: mujoco.MjData(m) for k, m in M.items()}; R = {}; runs = {}; cur = None; t0 = time.time(); scan = 0; prac, pose = [], None; last_draw = 0; key = None; replay = False; W = Wall()
    for m in M.values(): m.vis.global_.offwidth, m.vis.global_.offheight = max(960, m.vis.global_.offwidth), max(640, m.vis.global_.offheight)
    qa = [M["pick"].joint(n + "_joint").qposadr[0] for n in JOINTS]; ballg, tabg, tabb = M["pick"].geom("ball").id, M["pick"].geom("table_top").id, M["pick"].body("table").id
    while True:
        now = time.time(); dt = min(.2, now - t0); t0 = now
        if now - SEEN["wall"] < 3:
            try: W.step(now, dt)
            except Exception as x: print("wall:", repr(x), flush=True)
        if now - SEEN["main"] > 3: time.sleep(max(.01, .07 - (time.time() - now)) if now - SEEN["wall"] < 3 else .15); continue      # draw only what somebody is looking at
        if now - scan > .4:
            scan = now
            for f in sorted(glob.glob(os.path.join(DIR, "*.json")))[-60:]:
                i = os.path.basename(f)[:-5]
                if i not in runs:
                    try: runs[i] = Run(f)
                    except Exception: pass
            for i in sorted(runs)[:-60]: runs.pop(i)
            prac, pose = practice()
        for r in runs.values():
            if r.growing or r is cur: r.poll()
        order = [runs[i] for i in sorted(runs)]
        if PICK[0] in runs: cur = runs[PICK[0]]; cur.cur = 0.; PICK[0] = None; replay = False
        new = next((r for r in reversed(order) if r.growing and r is not cur and r.cur == 0), None)
        if new and (cur is None or cur.left() <= 0 and not cur.growing or cur.left() <= 0 and now - cur.touched > 1.5 or replay): cur = new; cur.cur = 0.; replay = False
        if not new and not (pose and now - pose[0] < 60) and (cur is None or cur.left() <= 0 and not cur.growing and now - cur.touched > 8):          # nothing live: replay recent trials, oldest first, at normal speed
            done = [x for x in order[-14:] if not x.growing and len(x.rows) > 50]
            if done: cur = done[(done.index(cur) + 1) % len(done)] if cur in done else done[0]; cur.cur = 0.; replay = True
        mode = "run" if cur and (cur.left() > 0 or cur.growing or now - cur.touched < 8) else "practice" if pose and now - pose[0] < 900 else "run" if cur else "idle"
        info = dict(mode=mode, now=now); kind = "pick"; moving = False; speed = 0
        if mode == "run":
            L = cur.left(); speed = 0 if L <= 0 else 1. if L < 50 or replay else min(6., L / 50); cur.cur = min(len(cur.rows) - 1, cur.cur + 25 * dt * speed); moving = L > 0; kind = cur.m["kind"]; m, d = M[kind], D[kind]
            if len(cur.rows):
                row = cur.rows[int(max(cur.cur, 0))]; d.qpos[:] = row[4:]; info.update(replay=replay, kind=kind, label=cur.m["label"], sim_s=round(float(row[0]), 1), fell=bool(row[2]), success=bool(row[3]), held_s=round(float(row[1]) / 50, 1), speed=round(speed, 1))
                if kind == "pick": m.body_pos[tabb] = cur.m["table"]; m.geom_rgba[ballg] = cur.m["ball_rgba"]; m.geom_rgba[tabg] = cur.m["table_rgba"]; info["ball_cm"] = round(100 * float(d.qpos[-5] - .0335 - cur.m["table_h"]), 1)
        elif mode == "practice":
            m, d = M["pick"], D["pick"]; t, ep, q = pose; r = np.random.default_rng(1000 + ep - 1); th = r.uniform(.70, .80); m.body_pos[tabb] = [r.uniform(.29, .32) + .3, 0, th]; m.geom_rgba[ballg, 3] = 0; m.geom_rgba[tabg] = [.55, .42, .3, 1]
            tgt = np.zeros(m.nq); tgt[2] = .763; tgt[3] = 1; tgt[qa] = q; d.qpos[:] = d.qpos + (tgt - d.qpos) * min(1, 6 * dt); d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[-7:] = [0, 0, -5, 1, 0, 0, 0]; moving = now - t < 3; info.update(label="practice episode %d" % ep, age_s=round(now - t))
        k2 = (mode, tuple(CAM.values())); draw = moving or k2 != key or now - last_draw > 1.0
        if draw:
            key = k2; last_draw = now; m, d = M[kind], D[kind]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d)
            if kind not in R: R[kind] = mujoco.Renderer(m, 600, 900)
            c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.azimuth, c.elevation, c.distance = CAM["az"], CAM["el"], CAM["dist"]; c.lookat[:] = [d.qpos[0] + .2, d.qpos[1], .75]; enc = lambda im: cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
            R[kind].update_scene(d, c); a = enc(R[kind].render()); h = b""
            if kind == "pick" and mode == "run": R[kind].update_scene(d, "head"); h = enc(cv2.resize(R[kind].render()[:, 50:850], (480, 360)))
            elif mode == "practice":
                f = sorted(glob.glob(os.path.join(WS, "frames", "frame_*.png")))[-1:]; im = cv2.imread(f[0]) if f else None; h = JPG["head"] if im is None else cv2.imencode(".jpg", cv2.resize(im, (480, 360)))[1].tobytes()
            with LOCK: JPG["main"] = a; JPG["head"] = h or JPG["head"]; SEQ[0] += 1; LOCK.notify_all()
        reh = [dict(n=i + 1, ok="'success': True" in x["reply"]) for i, x in enumerate([x for x in prac if x["tool"] == "rehearse" and x["ok"]])]; formal = []
        if draw:
            for f in sorted(glob.glob(os.path.join(RES, "*", "results.json"))):
                try: q = json.load(open(f)); formal.append(dict(name=os.path.basename(os.path.dirname(f)), ok=sum(x["success"] for x in q), n=len(q)))
                except Exception: pass
            info.update(runs=[r.info() for r in reversed(order[-14:])], showing=cur.id if cur and mode == "run" else None, feed=[words(x) for x in prac[-14:]][::-1], rehearsals=reh, formal=formal, agent_age_s=round(now - prac[-1]["t"]) if prac else None); STATE[0] = info
        time.sleep(max(0, 1 / 15 - (time.time() - now)))


class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, b, ct): self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        try:
            if p == "/": self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")
            elif p == "/state": self.send(json.dumps(STATE[0]).encode(), "application/json")
            elif p == "/wall.json": SEEN["wall"] = time.time(); self.send(json.dumps(WALLST[0]).encode(), "application/json")
            elif p in ("/main.jpg", "/head.jpg", "/wall.jpg"):      # one picture per request: a lost one is simply asked for again, so the page can never stay blank
                k = p[1:5]; SEEN["wall" if k == "wall" else "main"] = time.time(); b = WALLJPG[0] if k == "wall" else JPG[k]
                if b: self.send(b, "image/jpeg")
                else: self.send_response(204); self.end_headers()
            elif p in ("/main.mjpg", "/head.mjpg"):
                k = p[1:5]; self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.send_header("Cache-Control", "no-store"); self.end_headers(); s = -1
                while True:
                    with LOCK: LOCK.wait_for(lambda: SEQ[0] != s, 5); s = SEQ[0]; b = JPG[k]
                    if b: self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
            else: self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, OSError): pass
    def do_POST(self):
        try: q = json.loads(self.rfile.read(min(2000, int(self.headers.get("Content-Length", 0)))))
        except ValueError: return self.send_error(400)
        if self.path == "/cam": CAM.update(az=float(q["az"]), el=float(np.clip(q["el"], -85, 5)), dist=float(np.clip(q["dist"], .6, 6)))
        elif self.path == "/show": PICK[0] = str(q["id"])
        self.send(b"{}", "application/json")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791; s = ThreadingHTTPServer(("127.0.0.1", port), Hd); s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); print("viewer http://127.0.0.1:%d" % port, flush=True); loop()
