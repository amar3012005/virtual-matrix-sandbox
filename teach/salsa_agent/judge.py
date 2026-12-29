"""LOCKED scoring for the salsa coding agent.
    python -m teach.salsa_agent.judge try "<note>"      four robots, never accepted
    python -m teach.salsa_agent.judge round "<note>"    ten robots with different sensor noise; the only way a version gets accepted
    python -m teach.salsa_agent.judge exam <folder>     (not for the agent)
Session 2 score 0-100: place on the floor 25 (sideways AND forward/back), steps 20, lifts 15, facing 15, legs 15, arms 10; a fall costs at least half.  'old' = the session 1 score."""
import os, sys, re, json, time, pickle, shutil, importlib.util, traceback, numpy as np, cv2, mujoco
from multiprocessing import get_context
from teach.pm_tracker import DT, ROOT
WS = os.path.join(ROOT, "teach/salsa_agent"); OUT = os.path.join(ROOT, "teach/out/salsa"); EV = os.path.join(WS, "evidence"); LEAD = 75; MAX = {"try": 6, "round": 3}
BAD = r"qpos|qvel|xpos|sensordata|inspect|_getframe|\bgc\b|judge|exam|evidence|pickle|open\(|globals|__dict__|subprocess|\bos\b|\bsys\b"
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def load(d):
    s = importlib.util.spec_from_file_location("dance_skill", os.path.join(d, "dance.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def material(c):
    """video, skeleton and the judge's own idea of the dance"""
    V = {"practice": ("long.mp4", os.path.join(OUT, "long_plain.npy")), "repeat": ("exam/exam.mp4", os.path.join(OUT, "exam/exam_plain.npy")), "other": (os.path.join(ROOT, "videos/youtube/pDTvqS2GMVo.mp4"), os.path.join(ROOT, "teach/out/dumps/yt_pDTvqS2GMVo.npy"))}[c]
    p = os.path.join(OUT, "judge2_%s.pkl" % c)
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    from teach import imitate as I, fullbody as FB, salsa; from scipy.ndimage import gaussian_filter1d as G
    video = V[0] if V[0][0] == "/" else os.path.join(OUT, V[0]); sec = 20. if c == "other" else 60.; P = I.extract_pose(video, sec, None); kp, kpi = [[None if k is None else np.asarray(k) for k in P[x]] for x in ("kpw", "kp")]; fps = P["fps"]; N = len(kp)
    base = np.load(V[1])[:int(LEAD + N / fps * 50 + 50)]; ts = np.arange(N) / fps; t = (np.arange(len(base)) - LEAD) * DT; h = salsa.heading(kp, fps); front = int(np.round(np.median(h[:9]) / np.pi)) % 2; h = h - np.pi * np.round(np.median(h[:9]) / np.pi); yaw = np.where(t < 0, 0, np.interp(t, ts, h))
    m = mujoco.MjModel.from_xml_path(I.W.XML); ik = FB.LegIK(m, I.T); good = [i for i, k in enumerate(kp) if k is not None]; f = np.array([FB.leg_targets(kp[i], I.body_frame(kp[i]), "left", ik)[1] - FB.leg_targets(kp[i], I.body_frame(kp[i]), "right", ik)[1] for i in good]); feet = G(np.stack([np.interp(np.arange(N), good, f[:, j]) for j in range(3)], 1), .05 * fps, axis=0)
    hh, w = P["frames"][0].shape[:2]; hip = np.array([(kpi[i][23, :2] + kpi[i][24, :2]) / 2 for i in good]); low = np.array([max(kpi[i][27, 1], kpi[i][28, 1]) for i in good]); scale = ik.leg_len["left"] / np.percentile(low - hip[:, 1], 80)      # metres (robot size) per picture height
    x = G(np.interp(np.arange(N), good, hip[:, 0]), .15 * fps) * w / hh * scale; side = np.where(t < 0, 0, np.interp(t, ts, (1 if front else -1) * (x - np.median(x[:9]))))      # seen from behind: right in the picture = the robot's right = -y; a dancer who starts facing the camera is the other way round
    J = [11, 12, 23, 24, 25, 26, 27, 28]; big = []      # distance to the camera from his size in the picture (agrees with where his feet are in the picture, r 0.8-0.94); 1.4 = assumed focal length in picture heights
    for i in good: A = kp[i][J, :2] - kp[i][J, :2].mean(0); B = kpi[i][J, :2] * [w / hh, 1]; B = B - B.mean(0); big.append((A * B).sum() / (A * A).sum())
    legm = np.median([np.linalg.norm(kp[i][23 + s, :3] - kp[i][25 + s, :3]) + np.linalg.norm(kp[i][25 + s, :3] - kp[i][27 + s, :3]) for i in good for s in (0, 1)]); far = 1.4 / G(np.interp(np.arange(N), good, big), .4 * fps) * ik.leg_len["left"] / legm; fwd = np.where(t < 0, 0, np.interp(t, ts, (-1 if front else 1) * (far - np.median(far[:9]))))
    Z = dict(fwd=fwd, kp=kp, kpi=kpi, fps=fps, base=base, yaw=yaw, feet=feet, side=side, video=video); pickle.dump(Z, open(p, "wb")); return Z


def one(a):
    c, d, seed, plan = a; from teach.sonic import SonicPolicy; from teach.robust_sonic import RobustSonic; from teach.robust import qmul; from teach.sonic import M2I; from teach.sonic_smpl_bench import g1_dirs, g1_dirs_t, human_dirs, human_dirs_t
    SonicPolicy.ort_threads = 1; Z = material(c); kp, fps = Z["kp"], Z["fps"]; mod = load(d); live = mod.Live(plan); yaw = np.asarray(plan["yaw"], float); rq = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1); rows = []; Q = []; F = []; err = ""
    Y = lambda q: np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    class R(RobustSonic):
        def _policy(self, rp, rv, rr, k, S):
            w = self.sens.window(4); pq = np.array(S["pq"], float); est = dict(q=np.array(S["qpos"], float), dq=np.array(S["qvel"], float), quat=pq, yaw=float(Y(pq)), gyro=np.array(S["gyro"], float), gyro_raw=np.mean([x[0] for x in w], 0), gyro_bias=np.array(self.att.b, float), vel=np.array(self.kf.v, float), pos=np.array(self.kf.p, float), contact=tuple(bool(x) for x in self.cs))
            self.ey = est["yaw"]; ys, ds = live.step(k, est)
            if ys: rr = np.array([qmul(np.array([np.cos(ys / 2), 0, 0, np.sin(ys / 2)]), q) for q in rr[k:k + 80]]); rr = np.concatenate([np.repeat(rr[:1], k, 0), rr, np.repeat(rr[-1:], len(rp) - k - len(rr), 0)])
            if ds is not None: rp = rp + np.asarray(ds, float)[M2I]
            return RobustSonic._policy(self, rp, rv, rr, k, S)
    def hook(k, t, m, dd):
        Q.append(dd.qpos.copy()); L = dd.xmat[m.body("pelvis").id].reshape(3, 3); F.append(L.T @ (dd.xpos[m.body("left_ankle_roll_link").id] - dd.xpos[m.body("right_ankle_roll_link").id])); tv = t - LEAD * DT; i = int(round(tv * fps)); ea = el = np.nan
        if 0 <= i < len(kp) and kp[i] is not None:
            g = lambda A, B, ks: float(np.mean([np.degrees(np.arccos(np.clip((A[x] * B[x]).sum(-1), -1, 1))).mean() for x in ks])); ea = g(g1_dirs_t(m, dd), human_dirs_t(kp[i]), ("arm_up", "arm_fore")); el = g(g1_dirs(m, dd), human_dirs(kp[i]), ("leg_up", "leg_low"))
        rows.append((tv, Z["yaw"][k], s.ey, Y(dd.qpos[3:7]), Z["side"][k], dd.qpos[1], dd.qpos[0] - Q[0][0], ea, el, np.degrees(np.arccos(np.clip(L[2, 2], -1, 1))), Z["fwd"][k], F[-1][2]))
    s = R("inekf", seed=seed, latency=4); s.live_label = "salsa, the coding agent's version, robot %d" % seed
    try: fell = s.episode(plan["dof"], hook=hook, root_quat_wxyz=rq)["fell"]
    except Exception: err = traceback.format_exc()[-900:]; fell = len(rows) * DT
    X = np.array(rows) if rows else np.zeros((1, 12)); X[:, 2] = np.unwrap(X[:, 2]); X[:, 3] = np.unwrap(X[:, 3]); T = (len(Z["base"]) - LEAD) * DT - 1.; u = (X[:, 0] > .5) & (X[:, 0] < T); part = dict(facing=0., steps=0., path=0., arms=0., legs=0., lifts=0., place=0.); raw = dict(lifts=0., place=99., back=0., facing=999., path=99., arms=99., legs=99., steps=0., size=0.)
    if u.sum() > 50:
        raw["facing"] = float(np.degrees(np.sqrt(np.mean((X[u, 3] - X[u, 1]) ** 2)))); raw["path"] = float(np.sqrt(np.mean((X[u, 5] - X[u, 4]) ** 2))); raw["arms"], raw["legs"] = float(np.nanmean(X[u, 7])), float(np.nanmean(X[u, 8])); B = np.array(F)[u]; B = B - B.mean(0); best = 0.
        for lag in range(0, 6):
            A = np.stack([np.interp(X[u, 0] - lag * DT, np.arange(len(Z["feet"])) / fps, Z["feet"][:, j]) for j in range(3)], 1); A = A - A.mean(0); best = max(best, float(2 * (A * B).sum() / ((A ** 2).sum() + (B ** 2).sum())))
        raw["steps"] = best; raw["place"] = float(np.sqrt(np.mean((X[u, 5] - X[u, 4]) ** 2 + (X[u, 6] - X[u, 10]) ** 2))); raw["back"] = float((X[u, 6] - X[u, 10])[-1]); q = X[u, 0]; raw["lifts"] = max(0., max(float(2 * (a * b).sum() / ((a ** 2).sum() + (b ** 2).sum())) for a in [np.interp(q - l * DT, np.arange(len(Z["feet"])) / fps, Z["feet"][:, 2]) for l in range(6)] for b in [X[u, 11]])); raw["size"] = float(np.sqrt((B ** 2).sum() / (A ** 2).sum())); part = dict(lifts=raw["lifts"], place=max(0, 1 - raw["place"] / 2), facing=max(0, 1 - raw["facing"] / 90), steps=max(0, best), path=max(0, 1 - raw["path"] / 2), arms=max(0, 1 - raw["arms"] / 45), legs=max(0, 1 - raw["legs"] / 45))
    old = 30 * part["facing"] + 25 * part["steps"] + 15 * (part["path"] + part["arms"] + part["legs"]); tot = 25 * part["place"] + 20 * part["steps"] + 15 * (part["lifts"] + part["facing"] + part["legs"]) + 10 * part["arms"]; old *= 1 if fell is None else .5 * min(1, len(rows) / len(plan["dof"])); tot *= 1 if fell is None else .5 * min(1, len(rows) / len(plan["dof"]))
    return dict(seed=seed, fell=fell, total=tot, old=old, raw=raw, X=X, Q=np.array(Q), err=err)


def pictures(c, r, out):
    from teach.pm_tracker import XML
    Z = material(c); X = r["X"]; cap = cv2.VideoCapture(Z["video"]); m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m); m.vis.global_.offwidth = m.vis.global_.offheight = 360; R = mujoco.Renderer(m, 360, 360); C = mujoco.MjvCamera(); C.elevation, C.distance, C.azimuth = -8, 2.7, 0.
    bad = np.abs(X[:, 3] - X[:, 1]) / 1.5 + np.nan_to_num(X[:, 7]) / 45 + np.nan_to_num(X[:, 8]) / 45; bad[X[:, 0] < .5] = -1; T = []; b = bad.copy()
    for _ in range(8): k = int(b.argmax()); T.append(k); b[max(0, k - 60):k + 60] = -1
    for name, ks in (("worst", sorted(T)), ("overview", [int(v) for v in np.linspace(LEAD + 20, len(X) - 1, 16)])):
        P = []
        for k in ks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(X[k, 0] * Z["fps"]))); ok, f = cap.read(); f = f if ok else np.zeros((720, 1280, 3), np.uint8); h, w = f.shape[:2]; e = min(h, w); f = cv2.resize(f[(h - e) // 2:(h + e) // 2, (w - e) // 2:(w + e) // 2], (360, 360)); d.qpos[:] = r["Q"][k]; mujoco.mj_forward(m, d); C.lookat[:] = [d.qpos[0], d.qpos[1], .75]; R.update_scene(d, camera=C); g = cv2.cvtColor(R.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(f, "%.1f s asked %d" % (X[k, 0], np.degrees(X[k, 1])), (6, 22), 0, .6, (0, 255, 255), 2); cv2.putText(g, "true facing %d" % np.degrees(X[k, 3]), (6, 22), 0, .6, (0, 255, 255), 2); P.append(np.hstack([f, g]))
        cv2.imwrite(os.path.join(out, name + ".png"), np.vstack([np.hstack(P[i:i + 4]) for i in range(0, len(P), 4)]))


def evaluate(c, d, seeds, ev=None):
    src = open(os.path.join(d, "dance.py")).read(); bad = sorted(set(re.findall(BAD, re.sub(r'""".*?"""', "", src, flags=re.S))))
    if bad: raise SystemExit("REFUSED: dance.py may not use %s" % bad)
    Z = material(c); P = load(d).plan([None if k is None else k.copy() for k in Z["kp"]], [None if k is None else k.copy() for k in Z["kpi"]], Z["fps"], Z["base"].copy(), LEAD); P["dof"], P["yaw"] = np.asarray(P["dof"], float), np.asarray(P["yaw"], float); assert P["dof"].shape == Z["base"].shape and P["yaw"].shape == (len(Z["base"]),) and np.isfinite(P["dof"]).all() and np.isfinite(P["yaw"]).all()
    with get_context("spawn").Pool(min(12, len(seeds))) as p: R = p.map(one, [(c, d, s, P) for s in seeds], 1)
    if ev:
        shutil.rmtree(ev, ignore_errors=True); os.makedirs(ev); H = "time_s,facing_asked_deg,facing_filter_deg,facing_true_deg,side_asked_cm,side_true_cm,forward_true_cm,arms_off_deg,legs_off_deg,lean_deg,forward_asked_cm,left_minus_right_foot_height_cm"
        for r in R: X = r["X"][::10].copy(); X[:, 1:4] = np.degrees(X[:, 1:4]); X[:, 4:7] *= 100; X[:, 10:12] *= 100; np.savetxt(os.path.join(ev, "robot_%d.csv" % r["seed"]), X, "%.1f", ",", header=H, comments="")
        if len(R[0]["Q"]) > 100: pictures(c, R[0], ev)
    return R


def show(R):
    for r in R: x = r["raw"]; print("robot %-2d %5.1f points | %s | facing off %.0f deg, steps %.2f (size %.0f%%), lifts %.2f, place off %.2f m (sideways %.2f, ends %+.1f m forward/back), arms %.0f deg, legs %.0f deg%s" % (r["seed"], r["total"], "stayed up" if r["fell"] is None else "FELL at %.1f s" % r["fell"], x["facing"], x["steps"], 100 * x["size"], x["lifts"], x["place"], x["path"], x["back"], x["arms"], x["legs"], " | ERROR " + r["err"] if r["err"] else ""))
    m = lambda k: float(np.mean([r["raw"][k] for r in R])); s = dict(score=round(float(np.mean([r["total"] for r in R])), 1), old=round(float(np.mean([r["old"] for r in R])), 1), falls=sum(r["fell"] is not None for r in R), of=len(R), **{k: round(m(k), 2) for k in ("facing", "steps", "size", "lifts", "place", "path", "back", "arms", "legs")}); print("MEAN", json.dumps(s)); return s


if __name__ == "__main__":
    from teach.fast.lane import one_at_a_time; lock = one_at_a_time(); t = time.time(); what, note = sys.argv[1], sys.argv[2]; HF = os.path.join(WS, "history.jsonl"); BF = os.path.join(WS, "best.json")
    if what == "exam":
        for c in ("repeat", "other"): print("==", c); show(evaluate(c, note, tuple(range(21, 33))))
        raise SystemExit
    H = [json.loads(l) for l in open(HF)] if os.path.exists(HF) else []; used = sum(h["what"] == what and h["note"] != "baseline" for h in H)
    if used >= MAX[what]: raise SystemExit("no %s left (%d used)" % (what, used))
    S = os.path.join(WS, "skill"); s = show(evaluate("practice", S, (1, 5, 9, 10) if what == "try" else tuple(range(1, 11)), EV)); best = json.load(open(BF)) if os.path.exists(BF) else None; ok = None
    if what == "round":
        ok = best is None or (s["falls"] <= best["falls"] and s["score"] >= best["score"] + .5); V = os.path.join(WS, "versions", "baseline" if note == "baseline" else "round_%d" % (used + 1)); shutil.rmtree(V, ignore_errors=True); shutil.copytree(S, V, ignore=shutil.ignore_patterns("__pycache__"))
        if ok: A = os.path.join(WS, "accepted"); shutil.rmtree(A, ignore_errors=True); shutil.copytree(V, A); json.dump(dict(s, note=note), open(BF, "w"))
        print("ACCEPTED, now the version to beat" if ok else "NOT ACCEPTED, best stays %.1f points" % best["score"])
    open(HF, "a").write(json.dumps(dict(what=what, note=note, accepted=ok, wall=round(time.time() - t), **s)) + "\n"); print("%.0f s | %s left: %d" % (time.time() - t, what, MAX[what] - used - (note != "baseline")))
