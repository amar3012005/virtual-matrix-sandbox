"""RAX-style tool surface over PickEnv: JSON-RPC lines in RAX's own protocol, so RAX's unmodified client (api/runtime.py: Context, main) talks to it.
    exploration server:  python -m teach.rax_pick.tools --socket S --out DIR
    frozen evaluation:   teach/rax_pick/formal.py (controller in its own process, tools over its stdin/stdout)"""
import os, sys, json, time, socket, argparse, subprocess, traceback, numpy as np
from PIL import Image
from teach.rax_pick.env import PickEnv, JOINTS, HANDJ, W, H, FOVY, LIMIT_STEPS, ARM, minjerk
from teach.sonic import q2R
from teach.pm_tracker import DT, ROOT

K = [[H / 2 / np.tan(np.radians(FOVY / 2)), 0, W / 2], [0, H / 2 / np.tan(np.radians(FOVY / 2)), H / 2], [0, 0, 1]]
r3 = lambda a: np.round(np.asarray(a, float), 4).tolist()
DOC = {
    "status": "Session state: joint names (order used everywhere), limits, hand joints, episode and rehearsal budget. No arguments.",
    "start_episode": "Fresh standing robot and a new random layout (table height, ball position and colour change). Uses one exploration episode. No arguments.",
    "g1_observe": "Sensors now: joint_positions_rad (29 encoders), joint_velocities_rad_s, imu_quat_wxyz, gyro_rad_s, finger_positions_rad and finger_torques_nm (14), measured hand centres in the pelvis frame (FK on encoders), and one RGB-D frame of the head camera. Files: rgb_png, rgb_npy (480x640x3 uint8), depth_npy (480x640 uint16 millimetres along the optical axis, 0 = invalid). camera_intrinsics K and camera_pose_pelvis (4x4, camera to pelvis; camera axes x right, y down, z forward). No arguments.",
    "g1_pixel_to_position": "pixels: [[u,v],...] (max 32) of the latest g1_observe frame. Median depth in a 5x5 window, back-projected to the pelvis frame and the gravity-level frame. Refused after any motion (observe again).",
    "g1_fk": "joints: 29 angles. Hand centre, fingers direction and palm direction of both hands in the pelvis frame. No motion.",
    "g1_ik": "side: left|right, position: [x,y,z] of the hand centre in the pelvis frame, optional fingers: direction the open fingers point, optional palm: direction the closing side faces, use_waist (default true). Returns 29 joints and residuals. No motion, no collision check.",
    "g1_move_joints": "joints: 29 absolute angles, or {name: angle} to change only some; seconds; optional left_hand/right_hand closure 0..1 (0 open, 1 fist; ramped over the move). Smooth move from the last command.",
    "g1_move_hand": "g1_ik followed by a straight-line move of the hand centre (IK every few cm). Same arguments as g1_ik plus seconds and optional left_hand/right_hand closure. Refused if any waypoint residual exceeds 2 cm or 15 deg.",
    "g1_step": "actions: 1..100 rows of 31 numbers at 50 Hz: 29 absolute joint references + left and right hand closure 0..1. Raw access.",
    "evaluate": "Whether the task's success condition has been met in this episode. No arguments.",
    "rehearse": "source: absolute path of a project directory holding controller.py. Runs main(ctx) alone, in a fresh process on a fresh layout, and grades it. Uses one rehearsal."}
FORMAL = [k for k in DOC if k not in ("start_episode", "evaluate", "rehearse")]


class Refused(Exception): pass


class Tools:
    def __init__(self, out, episodes=30, rehearsals=30, seed0=1000):
        self.e = PickEnv(); self.out = out; os.makedirs(out, exist_ok=True); self.n_ep, self.n_re, self.used, self.reh, self.seed0 = episodes, rehearsals, 0, 0, seed0; self.live = False; self.frame = 0; self.fresh = None; self.log = open(os.path.join(out, "tool_log.jsonl"), "a")

    def handle(self, name, a, allowed=DOC):
        t = time.time()
        try:
            if name not in allowed: raise Refused("unknown or unavailable tool %r; available: %s" % (name, ", ".join(allowed)))
            if name not in ("status", "start_episode", "rehearse") and not self.live: raise Refused("no live episode: call start_episode")
            if name.startswith("g1_move") or name == "g1_step":
                if self.e.fell: raise Refused("the robot has fallen; the episode is over")
                if self.e.steps >= LIMIT_STEPS: raise Refused("episode step limit reached")
            r = getattr(self, "t_" + name)(**a); err = False
        except (Refused, TypeError, ValueError, KeyError) as x: r = dict(error=type(x).__name__, message=str(x)); err = True
        except Exception as x: r = dict(error="internal", message=repr(x)); err = True; traceback.print_exc()
        self.log.write(json.dumps(dict(t=round(t, 1), ep=self.used, tool=name, args=str(a)[:300], ok=not err, wall=round(time.time() - t, 2), reply=str(r)[:300])) + "\n"); self.log.flush()
        return dict(content=[dict(type="text", text=json.dumps(r))], isError=err)

    # ------------------------------------------------------------------ session
    def t_status(self):
        e = self.e; return dict(joint_names=JOINTS, joint_lower_rad=r3(e.lo), joint_upper_rad=r3(e.hi), finger_joint_names=HANDJ, control_hz=50, episode_live=self.live, episodes_left=self.n_ep - self.used, rehearsals_left=self.n_re - self.reh, episode_steps_used=e.steps if self.live else None, episode_step_limit=LIMIT_STEPS, tools=DOC)

    def t_start_episode(self):
        if self.used >= self.n_ep: raise Refused("exploration budget used up")
        self.begin(self.seed0 + self.used); self.used += 1; return dict(episode=self.used, episodes_left=self.n_ep - self.used)

    def begin(self, seed):
        if self.e.live_label == "pick up the ball" or self.e.live_label.startswith("practice"): self.e.live_label = "practice episode %d" % (self.used + 1)
        self.e.reset(seed); self.live = True; self.fresh = None

    def t_evaluate(self): return dict(success=bool(self.e.success), fallen=bool(self.e.fell), steps_used=self.e.steps)

    def t_rehearse(self, source):
        if self.reh >= self.n_re: raise Refused("rehearsal budget used up")
        if not os.path.isfile(os.path.join(source, "controller.py")): raise Refused("no controller.py in %s" % source)
        s = 500000 + self.seed0 + self.reh; self.reh += 1; out = os.path.join(self.out, "rehearsal_%02d" % self.reh)
        p = subprocess.run([sys.executable, "-m", "teach.rax_pick.formal", source, "--seeds", str(s), "1", "--out", out, "--workers", "1", "--quiet"], cwd=ROOT, capture_output=True, text=True, timeout=900)
        try: r = json.load(open(os.path.join(out, "results.json")))[0]; os.unlink(os.path.join(out, "results.json"))   # holds the true ball position: not for the agent
        except Exception: raise Refused("rehearsal failed to run: " + p.stderr[-800:])
        r.pop("seed", None); r.pop("truth", None); r["rehearsals_left"] = self.n_re - self.reh; r["frames_dir"] = os.path.join(out, "ep_%d" % s); return r

    # ------------------------------------------------------------------ sensing
    def _hands(self, q):
        s = self.e._fk(q); o = {}
        for side in ARM: c, f, n = self.e.hand(side, s); o[side] = dict(center=r3(c), fingers=r3(f), palm=r3(n))
        return o

    def _level(self):   # rotation pelvis -> gravity-level frame (x = pelvis forward on the floor plane), from the IMU
        R = q2R(self.e.quat()); y = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(y), np.sin(y); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ R

    def t_g1_observe(self):
        e = self.e; q = e.encoders(); fp, ft = e.fingers(); im, mm = e.images(); self.frame += 1; b = os.path.join(self.out, "frame_%05d" % self.frame); Image.fromarray(im).save(b + ".png"); np.save(b + "_rgb.npy", im); np.save(b + "_depth.npy", mm); T = e.cam_pose(q); self.fresh = (mm, T, e.steps)
        return dict(step=e.steps, joint_positions_rad=r3(q), joint_velocities_rad_s=r3(e.d.qvel[e.va] + e.rng.normal(0, .05, 29)), imu_quat_wxyz=r3(e.quat()), gyro_rad_s=r3(e.d.qvel[3:6]), finger_positions_rad=r3(fp), finger_torques_nm=r3(ft),
                    commanded_joints_rad=r3(e.q_cmd), commanded_hands=r3(e.h_cmd), hands_pelvis=self._hands(q), rgb_png=b + ".png", rgb_npy=b + "_rgb.npy", depth_npy=b + "_depth.npy", camera_intrinsics=r3(K), camera_pose_pelvis=np.round(T, 6).tolist(), level_from_pelvis=np.round(self._level(), 6).tolist())

    def t_g1_pixel_to_position(self, pixels):
        if self.fresh is None or self.fresh[2] != self.e.steps: raise Refused("no current frame: call g1_observe first (any motion makes the last one stale)")
        mm, T, _ = self.fresh; L = self._level(); out = []
        for u, v in pixels[:32]:
            u, v = int(round(u)), int(round(v)); w = mm[max(0, v - 2):v + 3, max(0, u - 2):u + 3].astype(float) if 0 <= u < W and 0 <= v < H else np.zeros(0); w = w[w > 0]
            if len(w) < 5: out.append(dict(pixel=[u, v], valid=False)); continue
            z = np.median(w) / 1000; p = (T @ [*(z * np.linalg.solve(K, [u, v, 1.])), 1])[:3]; out.append(dict(pixel=[u, v], valid=True, depth_m=round(z, 4), depth_spread_m=round((w.max() - w.min()) / 1000, 4), pelvis=r3(p), level=r3(L @ p)))
        return dict(points=out)

    # ------------------------------------------------------------------ kinematics and motion
    def t_g1_fk(self, joints): return self._hands(self._q(joints))

    def _q(self, j):
        if isinstance(j, dict):
            q = self.e.q_cmd.copy()
            for n, v in j.items():
                if n not in JOINTS: raise ValueError("unknown joint %r" % n)
                q[JOINTS.index(n)] = float(v)
            return q
        q = np.asarray(j, float)
        if q.shape != (29,) or not np.isfinite(q).all(): raise ValueError("joints must be 29 finite numbers")
        return q

    def _side(self, s):
        if s not in ARM: raise ValueError("side must be left or right")
        return s

    def t_g1_ik(self, side, position, fingers=None, palm=None, use_waist=True):
        r = self.e.ik(self._side(side), position, fingers, palm, use_waist); r["joints"] = r3(r.pop("q")); return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}

    def _go(self, Q, lh, rh):
        h0 = np.array(self.e.h_cmd, float); h1 = np.array([h0[0] if lh is None else lh, h0[1] if rh is None else rh], float); n = len(Q); return self._reply(*self.e._run(np.hstack([Q, minjerk(h0, h1, n)])))

    def _reply(self, n, tilt):
        e = self.e; q = e.encoders(); fp, ft = e.fingers(); err = np.abs(q - e.q_cmd)
        return dict(ticks_executed=n, ticks_left=LIMIT_STEPS - e.steps, fallen=bool(e.fell), max_tilt_deg=round(tilt, 1), max_joint_error_rad=round(float(err.max()), 3), worst_joint=JOINTS[int(err.argmax())], hands_pelvis=self._hands(q), hands_commanded=self._hands(e.q_cmd), finger_positions_rad=r3(fp), finger_torques_nm=r3(ft))

    @staticmethod
    def _n(seconds):
        s = float(seconds)
        if not .1 <= s <= 10: raise ValueError("seconds must be 0.1..10")
        return max(5, int(round(s / DT)))

    def t_g1_move_joints(self, joints, seconds=1.0, left_hand=None, right_hand=None): return self._go(minjerk(self.e.q_cmd, self._q(joints), self._n(seconds)), left_hand, right_hand)

    def t_g1_move_hand(self, side, position, fingers=None, palm=None, use_waist=True, seconds=1.5, left_hand=None, right_hand=None):
        e = self.e; n = self._n(seconds); c0, f0, p0 = e.hand(self._side(side), e._fk(e.q_cmd)); pos = np.asarray(position, float); m = max(2, int(np.ceil(np.linalg.norm(pos - c0) / .03))); q = e.q_cmd.copy(); W_ = [q]; nz = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-9)
        for i in range(1, m + 1):
            a = i / m; mix = lambda a0, b: None if b is None else nz((1 - a) * a0 + a * nz(b)); r = e.ik(side, c0 + a * (pos - c0), mix(f0, fingers), mix(p0, palm), use_waist, seed=q, tries=1 if i < m else 2)
            if r["pos_err_m"] > .02 or (i == m and max(r["fingers_err_deg"], r["palm_err_deg"]) > 15): raise Refused("waypoint %d/%d unreachable: position error %.1f cm, fingers %.0f deg, palm %.0f deg" % (i, m, 100 * r["pos_err_m"], r["fingers_err_deg"], r["palm_err_deg"]))
            q = r["q"]; W_.append(q)
        s = minjerk(np.zeros(1), np.ones(1) * m, n)[:, 0]; W_ = np.array(W_); i = np.minimum(s.astype(int), m - 1); f = (s - i)[:, None]; return self._go(W_[i] * (1 - f) + W_[i + 1] * f, left_hand, right_hand)

    def t_g1_step(self, actions):
        F = np.asarray(actions, float)
        if F.ndim != 2 or F.shape[1] != 31 or not 1 <= len(F) <= 100 or not np.isfinite(F).all(): raise ValueError("actions must be 1..100 rows of 31 finite numbers")
        return self._reply(*self.e._run(F))


def serve(tools, reader, writer, allowed=DOC):
    """answer RAX runtime requests until the peer closes"""
    prints = []
    for line in reader:
        try: q = json.loads(line)
        except ValueError: continue
        if q.get("method") == "logs/write": prints.append(q["params"]["text"]); continue
        if "id" not in q: continue
        if q["method"] == "tools/call": res = tools.handle(q["params"]["name"], q["params"].get("arguments", {}), allowed)
        elif q["method"] == "tools/list": res = dict(tools=[dict(name=k, description=DOC[k]) for k in allowed])
        else: res = dict(protocolVersion="2025-06-18", capabilities={}, serverInfo=dict(name="g1-sandbox", version="1"))
        try: writer.write(json.dumps(dict(jsonrpc="2.0", id=q["id"], result=res)) + "\n"); writer.flush()
        except (BrokenPipeError, OSError): break
    return "".join(prints)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--socket"); ap.add_argument("--out"); a = ap.parse_args(); T = Tools(a.out)
    if os.path.exists(a.socket): os.unlink(a.socket)
    s = socket.socket(socket.AF_UNIX); s.bind(a.socket); s.listen(4); print("ready", a.socket, flush=True)
    while True:
        c, _ = s.accept()
        try: serve(T, c.makefile("r"), c.makefile("w"))
        except OSError: pass
        finally: c.close()
