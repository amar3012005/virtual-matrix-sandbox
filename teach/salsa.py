"""Salsa from a video on the G1, no training: skeleton -> joint reference (imitate.py PM_DUMP) + exact arms -> frozen SONIC, through the Kalman filter with sensors 20 ms late.
    python -m teach.salsa test                       both sections, facing forward and with the dancer's turns, exact state and 3 noise seeds
    python -m teach.salsa film <short|long> <face|turn>    side-by-side video, teach/out/salsa/<name>.mp4
Scores: fall; arm and leg bone direction error vs the dancer's skeleton (itself an estimate, seen from behind); step match = how well the robot's feet rise and fall with his (1 = same rhythm)."""
import os, sys, time, pickle, numpy as np, cv2, mujoco
from multiprocessing import get_context
from teach.pm_tracker import DT, ROOT
OUT = os.path.join(ROOT, "teach", "out", "salsa"); LEAD = 75; LATE = 4      # LATE x 5 ms


def heading(kp, fps):
    """the dancer's facing angle over time (rad, 0 = back to the camera, left turn positive); sudden half-turns are left/right mix-ups of the pose estimator, not real turns"""
    a = []; prev = None
    for k in kp:
        if k is None: a.append(a[-1] if a else 0.); continue
        l = (k[11, :3] - k[12, :3]) + (k[23, :3] - k[24, :3]); h = np.arctan2(l[2], l[0])      # x to the right in the picture, z away from the camera: seen from behind, a left turn brings the left shoulder nearer, angle up
        if prev is not None:
            d = (h - prev + np.pi) % (2 * np.pi) - np.pi
            if abs(d) > 2.: d = (d + np.pi + np.pi) % (2 * np.pi) - np.pi
            h = prev + d
        a.append(h); prev = h
    from scipy.ndimage import gaussian_filter1d; a = gaussian_filter1d(np.array(a), .10 * fps); a0 = np.median(a[:max(3, int(.3 * fps))]); return a - np.pi - 2 * np.pi * np.round((a0 - np.pi) / (2 * np.pi))      # 0 = back square to the camera (left shoulder on the left of the picture), not wherever the clip happens to start


def legs(ref, kp, fps, smooth=.05):
    """leg joints straight from the skeleton's bone directions: no live filter, no 2.5 rad/s cap (both flattened the steps); smoothing looks both ways, so no delay"""
    from teach import imitate as I, fullbody as FB; from scipy.ndimage import gaussian_filter1d; m = mujoco.MjModel.from_xml_path(I.W.XML); ik = FB.LegIK(m, I.T); out = ref.copy(); t = (np.arange(len(ref)) - LEAD) * DT; V = {}
    good = [i for i, k in enumerate(kp) if k is not None]; B = {i: I.body_frame(kp[i]) for i in good}
    for s in ("left", "right"):
        X = np.array([np.concatenate(FB.leg_targets(kp[i], B[i], s, ik)[:2]) for i in good]); X = gaussian_filter1d(np.stack([np.interp(np.arange(len(kp)), good, X[:, j]) for j in range(6)], 1), smooth * fps, axis=0); V[s] = X
        X = np.stack([np.interp(t, np.arange(len(kp)) / fps, X[:, j]) for j in range(6)], 1); a = 0 if s == "left" else 6
        for k in range(LEAD, len(ref)):
            q = ik.solve(s, X[k, :3], X[k, 3:]); e = min(1., (k - LEAD) / 25); q = (1 - e) * ref[0, a:a + 4] + e * q; q = out[k - 1, a:a + 4] + np.clip(q - out[k - 1, a:a + 4], -.2, .2); out[k, a:a + 4] = q; out[k, a + 4:a + 6] = FB.flat_foot(q)
    return out, V["left"][:, 3:] - V["right"][:, 3:]


def prep(c):
    p = os.path.join(OUT, c + ".pkl")
    if os.path.exists(p): return c
    from teach import imitate as I; from teach.arm_dirs import exact_arms
    P = I.extract_pose(os.path.join(OUT, c + ".mp4"), 60., None); kp = [None if k is None else np.asarray(k) for k in P["kpw"]]
    ref = exact_arms(np.load(os.path.join(OUT, c + "_plain.npy")), kp, P["fps"], smooth=9); old = ref; ref, feet = legs(ref, kp, P["fps"]); n = len(ref); h = heading(kp, P["fps"]); t = (np.arange(n) - LEAD) * DT
    yaw = np.interp(t, np.arange(len(h)) / P["fps"], h); yaw[:LEAD] = 0; yaw[:LEAD + 25] *= np.clip((np.arange(LEAD + 25) - LEAD) / 25, 0, 1)
    pickle.dump(dict(kp=kp, fps=P["fps"], ref=ref, old=old, feet=feet, yaw=yaw), open(p, "wb")); return c


def steps(F, tv, H, fps):
    """left foot relative to the right one, forward / sideways / up, robot against dancer (his bone directions on robot leg lengths): (match -1..1 at the best delay up to 0.4 s, delay in ms, step size as a share of his)"""
    best = (-2,)
    for lag in range(21):
        ok = tv - lag * DT; w = (ok > .7) & (ok < len(H) / fps - .1); X = np.stack([np.interp(ok[w], np.arange(len(H)) / fps, H[:, j]) for j in range(3)], 1); Y = F[w]; X = X - X.mean(0); Y = Y - Y.mean(0); best = max(best, (float((X * Y).sum() / np.sqrt((X ** 2).sum() * (Y ** 2).sum())), lag * 20, float(np.sqrt((Y ** 2).sum() / (X ** 2).sum()))))
    return best


def run(a, film=None):
    c, turn, mode, seed = a[:4]; from teach.sonic import SonicPolicy, Sonic; from teach.robust_sonic import RobustSonic; from teach.sonic_smpl_bench import g1_dirs, g1_dirs_t, human_dirs_t, score
    SonicPolicy.ort_threads = 1; Z = pickle.load(open(os.path.join(OUT, c + ".pkl"), "rb")); kp, fps, ref = Z["kp"], Z["fps"], Z["old" if len(a) > 4 else "ref"]; yaw = Z["yaw"] if turn else np.zeros(len(ref)); rq = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    D, Dt, F, Y, X = [], [], [], [], []
    def hook(k, t, m, d):
        q = d.qpos[3:7]; D.append(g1_dirs(m, d)); Dt.append(g1_dirs_t(m, d)); F.append(d.xmat[m.body("pelvis").id].reshape(3, 3).T @ (d.xpos[m.body("left_ankle_roll_link").id] - d.xpos[m.body("right_ankle_roll_link").id])); Y.append(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))); X.append(d.qpos[:2].copy())
        if film: film(k, m, d)
    if mode == "exact": s = Sonic(); r = s.run(ref, hook=hook, root_quat_wxyz=rq)
    else: s = RobustSonic("inekf", seed=seed, latency=LATE); s.live_label = "salsa, %s section, %s" % (c, "with turns" if turn else "facing forward"); r = s.episode(ref, hook=hook, root_quat_wxyz=rq)
    tv = (np.arange(len(D)) - LEAD) * DT; body = score(D, tv, kp, fps, 0.); arm = score(Dt, tv, kp, fps, 0., human_fn=human_dirs_t, keys=("arm_up", "arm_fore")); Y = np.unwrap(Y)
    best = steps(np.array(F), tv, Z["feet"], fps)
    return dict(clip=c + (" OLD legs" if len(a) > 4 else ""), turn=turn, mode=mode, seed=seed, fell=r["fell"], secs=len(ref) * DT, arms=(arm["arm_up"], arm["arm_fore"]), legs=(body["leg_up"], body["leg_low"]), step=best, yaw_err=float(np.degrees(np.sqrt(np.mean((Y - Y[0] - yaw[:len(Y)]) ** 2)))), yaw_range=(float(np.degrees(yaw.min())), float(np.degrees(yaw.max()))), drift=float(np.linalg.norm(np.array(X)[-1] - X[0])), tilt=float(r["tilt_deg"].max() if "tilt_deg" in r else r["tilt"].max()))


def film(c, turn):
    cap = cv2.VideoCapture(os.path.join(OUT, c + ".mp4")); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; x = int(w / 2 - h * .5); fr.append(cv2.resize(f[:, x:x + h], (720, 720)))
    fps = cap.get(cv2.CAP_PROP_FPS); S = {}; p = os.path.join(OUT, "salsa_%s_%s" % (c, "turns" if turn else "forward")); vw = cv2.VideoWriter(p + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (1440, 720))
    def shot(k, m, d):
        if k % 2: return
        if not S:
            m.vis.global_.offwidth = m.vis.global_.offheight = 720; S["r"] = mujoco.Renderer(m, 720, 720); S["c"] = C = mujoco.MjvCamera(); C.elevation, C.distance, C.azimuth = -8, 2.7, 0.; C.lookat[:] = [0, 0, .75]      # from behind, as the dancer is filmed
        S["c"].lookat[:2] += .05 * (d.qpos[:2] - S["c"].lookat[:2]); S["r"].update_scene(d, camera=S["c"]); g = cv2.cvtColor(S["r"].render(), cv2.COLOR_RGB2BGR); i = int(np.clip((k - LEAD) * DT * fps, 0, len(fr) - 1)); vw.write(np.hstack([fr[i], g]))
    r = run((c, turn, "inekf", 1), shot); vw.release(); start = 28 if c == "short" else 4
    os.system('ffmpeg -v error -y -i "%s_raw.mp4" -itsoffset %.2f -ss %d -t %.1f -i "%s/videos/youtube/yQSNo38nWVg.mp4" -map 0:v -map 1:a? -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac "%s.mp4"' % (p, LEAD * DT, start, len(fr) / fps, ROOT, p)); os.unlink(p + "_raw.mp4"); return p + ".mp4", r


def line(r): return "%-5s %-8s %-6s seed %d | %s | arms off by %.0f/%.0f deg, legs %.0f/%.0f deg | step match %.2f (%d ms behind, step size %.0f%% of his) | facing off by %.0f deg (asked %.0f..%.0f) | wandered %.1f m | worst lean %.0f deg" % (r["clip"], "turns" if r["turn"] else "forward", r["mode"], r["seed"], "stayed up %.0f s" % r["secs"] if r["fell"] is None else "FELL at %.1f of %.0f s" % (r["fell"], r["secs"]), *r["arms"], *r["legs"], r["step"][0], r["step"][1], 100 * r["step"][2], r["yaw_err"], *r["yaw_range"], r["drift"], r["tilt"])


if __name__ == "__main__":
    from teach.fast.lane import one_at_a_time; lock = one_at_a_time(); t = time.time()
    if sys.argv[1] == "film": p, r = film(sys.argv[2], sys.argv[3] == "turn"); print(line(r)); print(p)
    else:
        with get_context("spawn").Pool(8) as p:
            p.map(prep, ["short", "long"], 1); print("prepared %.0f s" % (time.time() - t), flush=True)
            for r in p.imap(run, [("long", True, "inekf", s) + x for s in (1, 2, 3) for x in ((), ("old",))] + [("long", False, "inekf", 1), ("short", False, "inekf", 1), ("short", True, "inekf", 1), ("short", True, "inekf", 1, "old")], 1): print(line(r), flush=True)
        print("%.0f s" % (time.time() - t))
