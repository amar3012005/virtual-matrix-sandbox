#!/usr/bin/env python3
"""Live closed loop: webcam -> MediaPipe pose -> intent -> G1 responds in MuJoCo physics (gravity on).

  .venv/bin/python live.py --camtest            # camera + perception only, prints intents and latency (no sim)
  .venv/bin/mjpython live.py --view --seconds 90  # full loop with the viewer (bounded, closes itself)

Responses: STRIKE -> raise both arms to block; APPROACH -> block + lean back; WAVE -> wave back with the
right arm; GUARD -> hold guard; IDLE -> relax. A 'fist' sphere follows your right/left wrist so contacts are real.
Frames stay in RAM; the log holds only timestamps, intents and keypoint features.
"""
import argparse
import json
import os
import threading
import time

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "pose_landmarker_lite.task")
STIFF = float(os.environ.get("G1_STIFF", "1"))
LOG = os.path.join(HERE, "logs", "live_%d.jsonl" % int(time.time()))


class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None  # dict from perception thread
        self.stop = False


def perception_thread(sh, cam):
    from perception import Perception, IntentDetector, L_WR, R_WR
    p = Perception(MODEL, cam)
    det = IntentDetector()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logf = open(LOG, "a")
    n, t_start = 0, time.monotonic()
    try:
        while not sh.stop:
            r = p.read()
            if r is None:
                continue
            t_int = time.monotonic()
            intent, info = det.update(r["t_grab"], r["kp"], r.get("kpw"))
            fist = None
            if r["kp"] is not None:
                f = det.features(r["kp"])
                side = "R" if f["R_reach"] >= f["L_reach"] else "L"
                fist = {"reach": float(f[side + "_reach"]), "xy": f["wr_xy"][side].tolist()}
            n += 1
            out = {"t_grab": r["t_grab"], "t_pose": r["t_pose"], "t_intent": time.monotonic(),
                   "intent": intent, "info": info, "fist": fist,
                   "kp": None if r["kp"] is None else np.round(r["kp"][[0, 11, 12, 13, 14, 15, 16]], 3).tolist()}
            out["kpw"] = r.get("kpw")
            out["frame"] = r["frame"]; out["kp_full"] = r["kp"]
            with sh.lock:
                sh.latest = out
            slim = {k: v for k, v in out.items() if k not in ("kpw", "frame", "kp_full")}
            logf.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in slim.items()}, default=float) + "\n")
    finally:
        logf.close()
        p.close()
        sh.fps = n / max(time.monotonic() - t_start, 1e-3)


def warm_camera(cam):
    """macOS asks for camera permission only from the main thread: open once here before the worker starts."""
    import cv2
    c = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
    ok = c.isOpened() and c.read()[0]
    c.release()
    print("camera warm-up:", "ok" if ok else "FAILED (allow camera for this app in System Settings > Privacy & Security > Camera)", flush=True)
    return ok


def camtest(seconds, cam, guided=False):
    if not warm_camera(cam):
        return
    if guided:
        plan = [(0, "STAND STILL"), (5, "WAVE your right hand"), (11, "JAB toward the camera, 6 times, fast"),
                (19, "STAND STILL"), (23, "LEAN toward the camera quickly, twice")]
        print("GUIDED: follow the prompts. Total %ds" % seconds, flush=True)
        shown = set()
    sh = Shared()
    th = threading.Thread(target=perception_thread, args=(sh, cam), daemon=True)
    th.start()
    t0, last = time.time(), None
    lat = []
    while time.time() - t0 < seconds:
        if guided:
            for at, msg in plan:
                if time.time() - t0 >= at and at not in shown:
                    shown.add(at); print(">>> NOW (%2ds): %s" % (at, msg), flush=True)
        with sh.lock:
            cur = sh.latest
        if cur and cur is not last:
            last = cur
            lat.append((cur["t_pose"] - cur["t_grab"]) * 1000)
            if cur["intent"] not in ("IDLE",):
                print("%.2f %-8s %s" % (cur["t_grab"] % 1000, cur["intent"], cur["info"]), flush=True)
        time.sleep(0.005)
    sh.stop = True
    th.join(timeout=3)
    if lat:
        print("frames %d  fps %.1f  grab->pose latency ms: median %.1f p95 %.1f" % (
            len(lat), getattr(sh, "fps", 0), np.median(lat), np.percentile(lat, 95)))
    else:
        print("no frames (camera blocked or no permission)")



# ---- synthetic skeleton so the whole pipeline can be checked without a camera -------------------------
def fake_kpw(t):
    k = np.zeros((33, 4)); k[:, 3] = 0.99
    k[0] = [0, -0.62, 0, 1]
    k[11] = [0.18, -0.45, 0, 1]; k[12] = [-0.18, -0.45, 0, 1]   # person's left is +x in MediaPipe world
    k[23] = [0.10, 0, 0, 1]; k[24] = [-0.10, 0, 0, 1]
    ph = t % 12
    # left arm rests; right arm: raise+wave (3-6 s), jab toward the camera (7-9 s), else rest
    k[13] = [0.24, -0.20, 0, 1]; k[15] = [0.26, 0.02, 0, 1]
    k[14] = [-0.24, -0.20, 0, 1]; k[16] = [-0.26, 0.02, 0, 1]
    if 3 <= ph < 6:
        k[14] = [-0.30, -0.45, 0, 1]; k[16] = [-0.30 + 0.12 * np.sin(2 * np.pi * 2.2 * ph), -0.80, 0, 1]
    elif 7 <= ph < 9:
        s_ = 0.5 - 0.5 * np.cos(np.pi * min((ph - 7) / 0.25, 1)) if ph < 8 else 0.5 + 0.5 * np.cos(np.pi * min((ph - 8) / 0.5, 1))
        k[14] = [-0.22, -0.40, -0.10 * s_, 1]; k[16] = [-0.20, -0.42, -0.62 * s_, 1]
    return k


def fake_thread(sh):
    from perception import IntentDetector
    det = IntentDetector(); t0 = time.monotonic()
    while not sh.stop:
        t = time.monotonic() - t0; kpw = fake_kpw(t)
        # image-plane keypoints are only used for the intent rules; derive a crude 2D from the world skeleton
        kp = np.zeros((33, 4)); kp[:, 0] = 0.5 - kpw[:, 0] * 0.8; kp[:, 1] = 0.5 + kpw[:, 1] * 0.8; kp[:, 2] = kpw[:, 2]; kp[:, 3] = 0.99
        tg = time.monotonic()
        intent, info = det.update(tg, kp, kpw)
        with sh.lock:
            sh.latest = {"t_grab": tg, "t_pose": tg, "t_intent": time.monotonic(), "intent": intent, "info": info, "fist": None, "kpw": kpw}
        time.sleep(1 / 30)


BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24]
PERSON_X, PERSON_Z = 1.0, 0.95  # where the person's hips stand in the sim (1 m in front of the G1, facing it)


ANCHOR = {"x": PERSON_X, "y": 0.0, "z": PERSON_Z}  # updated live from the depth cloud so the skeleton sits on the person in the cloud


def to_sim(w):
    """MediaPipe world (x image-right, y down, z smaller=nearer the camera) -> sim (x toward the person, y left, z up)."""
    return np.array([ANCHOR["x"] + w[2], -w[0] + ANCHOR["y"], ANCHOR["z"] - w[1]])


def to_robot_vec(d):
    """A person-arm vector (world axes) -> the same gesture performed by the G1 facing the person (imitation)."""
    return np.array([-d[2], d[0], -d[1]])


def draw_person(viewer, kpw, start=0):
    import mujoco
    scn = viewer.user_scn
    scn.ngeom = start

    def add(kind, size, pos, rgba, p2=None, width=0.025):
        if scn.ngeom >= scn.maxgeom:
            return
        gm = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gm, kind, np.array(size, float), np.array(pos, float), np.eye(3).flatten(), np.array(rgba, np.float32))
        if p2 is not None:
            mujoco.mjv_connector(gm, kind, width, np.array(pos, float), np.array(p2, float))
        scn.ngeom += 1

    if kpw is None:
        return
    def col(z):  # depth colour: near the robot = red, far = blue
        t = float(np.clip((z + 0.6) / 0.8, 0, 1))
        return [1 - t, 0.25, t, 1.0]
    P = {i: to_sim(kpw[i]) for i in JOINTS}
    for a, b in BONES:
        if kpw[a, 3] > 0.3 and kpw[b, 3] > 0.3:
            add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.02, 0, 0], P[a], [0.85, 0.85, 0.9, 0.9], p2=P[b])
    for i in JOINTS:
        if kpw[i, 3] > 0.3:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.035 if i not in (15, 16) else 0.05, 0, 0], P[i], col(kpw[i, 2]))
    # depth scale on the floor: a bar from the person's hips to the front, so depth is readable
    add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.005, 0, 0], [PERSON_X - 0.6, 0.55, 0.01], [0.6, 0.6, 0.6, 0.6], p2=[PERSON_X + 0.4, 0.55, 0.01], width=0.006)


def depth_thread(sh):
    from depth_cloud import DepthCloud
    import time as _t
    dc = DepthCloud()
    last = None
    while not sh.stop:
        with sh.lock:
            cur = sh.latest
        if not cur or cur.get("frame") is None or cur["t_grab"] == last:
            _t.sleep(0.01); continue
        last = cur["t_grab"]
        t0 = _t.monotonic()
        frame, kp = cur["frame"], cur.get("kp_full")
        pts, rgb, zp = dc.compute(frame, kp)
        anchor = None
        if kp is not None and cur.get("kpw") is not None and kp[0, 3] > 0.5:
            anchor = dc.anchor(kp, cur["kpw"], frame.shape[1], frame.shape[0], zp)
        with sh.lock:
            sh.cloud = {"pts": pts, "rgb": rgb, "zp": zp, "anchor": anchor, "ms": (_t.monotonic() - t0) * 1000, "t": last}


class NullViewer:
    class _cam: lookat = [0, 0, 0]
    cam = _cam()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def is_running(self): return True
    def sync(self): pass
    def lock(self):
        import contextlib; return contextlib.nullcontext()


def run_view(seconds, cam, mirror=True, fake=False, headless=False, cloud=True):
    import mujoco
    import mujoco.viewer as mjv
    from g1_defense import G1, MirrorIK, minjerk
    if not fake and not warm_camera(cam):
        return

    POLICY = os.environ.get("G1_CTRL", "policy") == "policy"  # Unitree pretrained leg policy (default) or the simple ankle feedback
    if POLICY:
        from g1_policy_body import PolicyG1
        g = PolicyG1(name="g1_live_policy")
    else:
        g = G1(pinned=False, name="g1_live")
    guard = g.guard_targets()
    gp = json.load(open(os.path.join(HERE, "guard_pose.json")))
    home = g.q_home.copy()
    wave = home.copy()
    wave[g.arm_act["right"]] = gp["wave_right"]
    waist_pitch = -1
    for a in range(g.m.nu):
        if "waist_pitch" in (mujoco.mj_id2name(g.m, mujoco.mjtObj.mjOBJ_JOINT, g.m.actuator_trnid[a, 0]) or ""):
            waist_pitch = a
    ik = MirrorIK(g)
    if STIFF > 1:
        g.stiffen(STIFF)
    BAL = None if POLICY else os.environ.get("G1_BAL", "1,1,0.1,0")  # ankle-strategy balance "sign,kp,kd,ky"; set G1_BAL="" to disable
    if BAL:
        bs = [float(x) for x in BAL.split(",")]
        g.init_balance(*bs)
    if mirror:  # the G1 reaches toward the person's own hand in mirror mode: do not let that collider shove it over
        g.m.geom_contype[g.fist_geom] = 0; g.m.geom_conaffinity[g.fist_geom] = 0
    sh = Shared()
    th = threading.Thread(target=(fake_thread if fake else perception_thread), args=((sh,) if fake else (sh, cam)), daemon=True)
    th.start()
    sh.cloud = None
    dth = None
    if cloud and not fake and not headless and os.path.exists(os.path.join(HERE, 'models', 'depth_anything_v2_vits.pth')):
        dth = threading.Thread(target=depth_thread, args=(sh,), daemon=True); dth.start()
    n_cloud, cloud_t, cloud_ms = 0, None, 0.0

    LM = {"right": (12, 14, 16), "left": (11, 13, 15)}  # person's anatomical side, MediaPipe indices
    mode, mode_t0, mode_until = "IDLE", 0.0, 0.0
    prev_target = home.copy()
    mir = home.copy(); mir_ok = False
    plen = {"right": 0.55, "left": 0.55}
    seen, falls, lat_log, kpw, tmax, dbg_last, cooldown_until = -1.0, 0, [], None, 0.0, -1, 0.0
    with (NullViewer() if headless else mjv.launch_passive(g.m, g.d)) as viewer:
        if not headless:
            viewer.cam.lookat[:] = [1.3, 0, 0.95]; viewer.cam.distance = 4.2
            viewer.cam.azimuth = 180.0; viewer.cam.elevation = -10.0
        n_sub = max(1, int(round((1 / 60) / g.m.opt.timestep)))
        wall_end = time.time() + seconds
        while viewer.is_running() and time.time() < wall_end:
            t_wall0 = time.time()
            with sh.lock:
                cur = sh.latest
            now = time.monotonic()
            if cur and cur["t_grab"] != seen:
                seen = cur["t_grab"]
                intent, kpw = cur["intent"], cur.get("kpw")
                if os.environ.get("G1_NO_REACT"):
                    intent = "IDLE"
                new = None
                if intent in ("STRIKE", "APPROACH") and g.d.time < cooldown_until:
                    intent = "IDLE"  # let mirroring have the robot back between blocks: no permanent guard lock
                if intent in ("STRIKE", "APPROACH"):
                    new, hold = intent, 0.8
                    cooldown_until = g.d.time + 0.8 + 0.7
                elif intent == "GUARD":
                    new, hold = "GUARD", 0.4
                elif intent == "WAVE" and not mirror:
                    new, hold = "WAVE", 1.2
                if new:
                    if new != mode:
                        if headless: print("  [%.2f] %s -> %s (tilt %.1f)" % (g.d.time, mode, new, g.tilt_deg()), flush=True)
                        prev_target = g.d.ctrl.copy(); mode_t0 = g.d.time
                    mode, mode_until = new, g.d.time + hold
                    if intent in ("STRIKE", "APPROACH"):
                        lat_log.append(round((now - cur["t_grab"]) * 1000, 1))
                if kpw is not None:
                    # fist collider follows the more forward wrist, never closer than 0.30 m (the guard zone)
                    fw = max((16, 15), key=lambda i: kpw[11 if i == 15 else 12, 2] - kpw[i, 2])
                    p = to_sim(kpw[fw]); p[0] = max(p[0], 0.30)
                    g.set_fist(p)
                    if mirror:
                        ok_any = False
                        for side, (s_i, e_i, w_i) in LM.items():
                            if min(kpw[s_i, 3], kpw[e_i, 3], kpw[w_i, 3]) < 0.5:
                                continue
                            el = to_robot_vec(kpw[e_i, :3] - kpw[s_i, :3]); wr = to_robot_vec(kpw[w_i, :3] - kpw[s_i, :3])
                            L = np.linalg.norm(kpw[e_i, :3] - kpw[s_i, :3]) + np.linalg.norm(kpw[w_i, :3] - kpw[e_i, :3])
                            plen[side] = 0.9 * plen[side] + 0.1 * L
                            q = ik.solve(side, el, wr, plen[side])
                            mir[g.arm_act[side]] = q; ok_any = True
                        mir_ok = ok_any
                else:
                    mir_ok = False
            if mode != "IDLE" and g.d.time > mode_until:
                prev_target = g.d.ctrl.copy(); mode, mode_t0 = "IDLE", g.d.time
            if g.tilt_deg() > 35 or g.d.xpos[g.pelvis][2] < 0.45:
                print("G1 fell (tilt %.0f deg) at sim t=%.1fs, mode %s: resetting" % (g.tilt_deg(), g.d.time, mode), flush=True)
                g.reset(); prev_target = home.copy(); mode, mode_t0, mode_until = "IDLE", 0.0, 0.0
                falls += 1
            idle_tgt = mir if (mirror and mir_ok) else home
            tgt = {"IDLE": idle_tgt, "STRIKE": guard, "APPROACH": guard.copy(), "GUARD": guard, "WAVE": wave.copy()}[mode]
            if POLICY:
                g.pol.cmd[:] = [-0.3, 0, 0] if mode == "APPROACH" else [0, 0, 0]  # APPROACH: the G1 steps back (policy walk command)
            elif mode == "APPROACH" and waist_pitch >= 0:
                tgt[waist_pitch] = home[waist_pitch] - 0.12
            if mode == "WAVE":
                tgt[g.arm_act["right"][2]] += 0.35 * np.sin(2 * np.pi * 2.2 * (g.d.time - mode_t0))
            k = minjerk(g.d.time - mode_t0, 0.15 if mode in ("STRIKE", "APPROACH", "GUARD") else 0.45)  # block fast, relax slowly
            for _ in range(n_sub):
                c = prev_target + (tgt - prev_target) * k
                g.d.ctrl[:] = g.balance(c, g.m.opt.timestep) if BAL else c
                if POLICY:
                    g.step_policy()
                else:
                    g.step()
            tmax = max(tmax, g.tilt_deg())
            if (not headless) and int(g.d.time * 2) != dbg_last:
                dbg_last = int(g.d.time * 2)
                if dbg_last % 4 == 0:
                    arm_dev = float(np.abs(g.d.qpos[g.arm_q_idx('right')] - home[g.arm_act['right']] * 0).max()) if False else float(np.abs(tgt[g.arm_act['right']] - home[g.arm_act['right']]).max())
                    print('  [dbg t=%.0f] mode=%s mir_ok=%s kpw=%s arm dev %.2f rad tilt %.1f falls %d cloud=%d pts depth %.0f ms' % (g.d.time, mode, mir_ok, kpw is not None, arm_dev, g.tilt_deg(), falls, n_cloud, cloud_ms), flush=True)
            if headless and os.environ.get("G1_DEBUG") and g.tilt_deg() > 6:
                cs = {(g.body_name(c.geom1), g.body_name(c.geom2)) for c in g.d.contact[:g.d.ncon]}
                cs = [c for c in cs if not any("ankle_roll" in n or n == "world" or n == "" for n in c)]
                print("  tilt %.1f t=%.2f contacts %s" % (g.tilt_deg(), g.d.time, sorted(cs)[:6]), flush=True)
            if headless and abs(g.d.time % 0.5) < 0.02:
                print("t=%.1f mode=%s intent=%s tilt=%.1f fwd=%s" % (g.d.time, mode, cur["intent"] if cur else None, g.tilt_deg(), (cur or {}).get("info", {}).get("fwd_speed_R")), flush=True)
            with viewer.lock():
                if not headless:
                    with sh.lock:
                        cl = sh.cloud
                    if cl is not None and cl['t'] != cloud_t:
                        cloud_t, cloud_ms = cl['t'], cl['ms']
                        scn = viewer.user_scn
                        n = min(len(cl['pts']), scn.maxgeom - 80)
                        eye = np.eye(3).flatten(); size = np.array([0.02, 0, 0])
                        for i in range(n):
                            mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE, size, cl['pts'][i], eye,
                                                np.array([*cl['rgb'][i], 0.9], np.float32))
                        n_cloud = n
                        if cl['anchor'] is not None:
                            ANCHOR['x'], ANCHOR['y'], ANCHOR['z'] = cl['anchor']
                    draw_person(viewer, kpw, start=n_cloud)
            viewer.sync()
            left = 1 / 60 - (time.time() - t_wall0)
            if left > 0:
                time.sleep(left)
    sh.stop = True
    th.join(timeout=3)
    print("closed. sim %.1fs, perception fps %.1f, falls %d, tilt now %.1f deg" % (g.d.time, getattr(sh, "fps", 0), falls, g.tilt_deg()))
    if lat_log:
        print("grab->command latency at strike/approach (ms): median %.1f max %.1f n=%d" % (
            np.median(lat_log), max(lat_log), len(lat_log)))
    print("log:", LOG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camtest", action="store_true")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--guided", action="store_true")
    ap.add_argument("--fake", action="store_true", help="synthetic skeleton instead of the webcam (pipeline check)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-cloud", action="store_true", help="skip the depth point cloud")
    ap.add_argument("--no-mirror", action="store_true", help="only the fixed reactions, no continuous arm mirroring")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()
    if a.camtest:
        camtest(a.seconds, a.cam, a.guided)
    elif a.view:
        run_view(a.seconds, a.cam, mirror=not a.no_mirror, fake=a.fake, headless=a.headless, cloud=not a.no_cloud)
    else:
        ap.print_help()
