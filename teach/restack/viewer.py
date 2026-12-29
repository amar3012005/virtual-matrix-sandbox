"""Live window on the restacking room.   .venv/bin/python teach/restack/viewer.py [port]   -> http://127.0.0.1:8792
Follows the newest published run (teach/out/live, kind "restack"), draws the room, the robot's two cameras and a floor map, and lists the steps written with teach.restack.show.say().  Reads only."""
import os, sys, json, time, glob, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, mujoco, cv2
from teach.live.publish import DIR
from teach.pm_tracker import DEFAULT
from teach.rax_pick.env import JOINTS
from teach.restack import room as R
from teach.restack.show import STEPS
JPG = dict(main=b"", eyes=b"", head=b""); CAM = dict(az=0., el=-24., dist=4.9, x=.1, y=0., z=.75, follow=False); STATE = [{}]; PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")


def loop():
    m = R.build(); d = mujoco.MjData(m); r = mujoco.Renderer(m, 760, 1240); small = mujoco.Renderer(m, 360, 480); L = R.layout(1); R.dress(m, L); d.qpos[2] = .79; d.qpos[3] = 1
    for n, v in zip(JOINTS, DEFAULT): d.qpos[m.joint(n + "_joint").qposadr[0]] = v
    R.stock(m, d.qpos, L); cur = None; rows = np.zeros((0, 4 + m.nq), np.float32); pos = 0; at = 0.; t0 = time.time(); scan = 0; seen = 0; k = 0; row = None; started = 0; enc = lambda im, q=84: cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes(); trail = []; key = None
    while True:
        now = time.time(); dt = min(.2, now - t0); t0 = now
        if now - scan > .3:
            scan = now
            for f in sorted(glob.glob(os.path.join(DIR, "*.json")))[-12:][::-1]:
                try: j = json.load(open(f))
                except Exception: continue
                if j["kind"] == "restack":
                    if f != cur and j["nq"] == m.nq: cur = f; meta = j; rows = rows[:0]; pos = 0; at = 0.; trail = []; L = R.layout(j["seed"]); R.dress(m, L); started = j["started"]
                    break
        if cur:
            try:
                with open(cur[:-5] + ".bin", "rb") as h: h.seek(pos); b = h.read()
                n = len(b) // (4 * (4 + m.nq))
                if n: rows = np.vstack([rows, np.frombuffer(b[:n * 4 * (4 + m.nq)], "<f4").reshape(n, -1)]); pos += n * 4 * (4 + m.nq); seen = now
            except OSError: pass
        left = len(rows) - 1 - at
        if left > 0: at = min(len(rows) - 1, at + 25 * dt * (1 if left < 75 else min(6, left / 60)))      # a little behind the robot, faster when it runs ahead
        if len(rows): row = rows[int(at)]; d.qpos[:] = row[4:]
        q = d.qpos; yaw = float(np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)))
        k2 = (at, cur, *CAM.values())
        if k2 != key or k % 15 == 0:
            key = k2; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d); c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = CAM["az"], CAM["el"], CAM["dist"]; c.lookat[:] = [q[0], q[1], .85] if CAM["follow"] else [CAM["x"], CAM["y"], CAM["z"]]; r.update_scene(d, c); JPG["main"] = enc(r.render())
            if k % 3 == 0:
                for n in ("eyes", "head"): small.update_scene(d, n); JPG[n] = enc(small.render(), 78)
        k += 1
        if not trail or np.hypot(trail[-1][0] - q[0], trail[-1][1] - q[1]) > .03: trail.append((round(float(q[0]), 2), round(float(q[1]), 2)))
        P = [[round(float(v), 3) for v in q[a:a + 3]] for a in (m.joint(j).qposadr[0] for j in R.JOINT)]; steps = []
        try:
            for l in open(STEPS).read().splitlines()[-150:]: steps.append(json.loads(l))
        except (OSError, ValueError): pass
        try: ladder = {str(i + 1): dict(name=str(e.get("step", "")), state=e.get("state", "todo"), result=str(e.get("result", ""))) for i, e in enumerate(json.load(open(os.path.join(ROOT, "teach/restack/agent/skill/plan.json"))))}
        except Exception: ladder = {}
        try: score = json.load(open(os.path.join(R.OUT, "reward.json")))
        except (OSError, ValueError): score = None
        STATE[0] = dict(score=score, label=meta["label"] if cur else "The room, ready", live=now - seen < 3 or left > 1, fell=bool(row is not None and row[2]), sim_s=round(float(row[0]), 1) if row is not None else 0, robot=[round(float(q[0]), 3), round(float(q[1]), 3), round(yaw, 3)], parts=P, names=R.NAMES, kg=R.KG, want=L["want"], slots=[[x, -R.place(i)[1], h] for i, (x, h) in enumerate(R.SLOTS)], trail=trail[-400:], steps=steps[::-1], ladder=ladder, now=now, follow=CAM["follow"])
        time.sleep(max(.002, 1 / 20 - (time.time() - now)))


class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, b, ct): self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        try:
            if p == "/": self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")
            elif p == "/state": self.send(json.dumps(STATE[0]).encode(), "application/json")
            elif p.startswith("/cap/"):
                f = os.path.join(ROOT, "teach/restack/agent/captures", os.path.basename(p)); self.send(open(f, "rb").read(), "image/png") if os.path.exists(f) else self.send_error(404)
            elif p[1:-4] in JPG and p.endswith(".jpg"):
                b = JPG[p[1:-4]]
                if b: self.send(b, "image/jpeg")
                else: self.send_response(204); self.end_headers()
            else: self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, OSError): pass
    def do_POST(self):
        try: q = json.loads(self.rfile.read(min(2000, int(self.headers.get("Content-Length", 0)))))
        except ValueError: return self.send_error(400)
        lim = dict(az=(-1e4, 1e4), el=(-89, 5), dist=(.6, 8), x=(-3, 3), y=(-3, 3), z=(0, 2)); [CAM.__setitem__(k, float(np.clip(q[k], *lim[k]))) for k in lim if k in q]; CAM["follow"] = bool(q.get("follow", CAM["follow"])); self.send(b"{}", "application/json")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8792; s = ThreadingHTTPServer(("127.0.0.1", port), Hd); s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); print("room viewer http://127.0.0.1:%d" % port, flush=True); loop()
