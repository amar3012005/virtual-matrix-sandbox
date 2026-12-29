"""Controller hand-off on ONE simulated G1: general ProtoMotions tracker <-> KungfuBot per-motion specialist, switched mid-run.

  general tracker follows the (guarded) video reference
    -> 1.0 s before the hand-off the reference eases to the specialist's standing pose, 0.5 s hold
    -> specialist (horse_stance_pose, 23-DoF, 200 Hz sim, its own PD/torque limits/armature, phase clock from 0) performs the library stance (~7 s)
    -> general tracker resumes: its reference eases from the joints the robot actually has back onto the video reference over 1.0 s
Hand-off times come from router.stance_holds (sustained deep knees + wide hips), aligned so the specialist's hold sits on the video's hold.
Guard (reference competence limiter): the general tracker falls when the video asks for more than it can do (found on real clips: pose-estimator glitch giving knee
2.5 rad on a flame-effect intro; a long front stance with arms out).  Hip pitch is limited to [-0.6, 0.4], |hip roll| to 0.35, knee to [0, 1.3] rad before tracking.
Run: .venv/bin/python -m teach.handoff DUMP.npy [--secs N] [--no-handoff] [--no-guard]      (DUMP = imitate.py PM_DUMP array, 50 Hz, 1.5 s standing lead)
"""
import os, sys, argparse
import numpy as np, mujoco, onnxruntime as ort
from teach import pm_tracker as PM, pbhc_policy as PP, router as RT

LEAD = 1.5
GUARD = dict(hip_pitch=(-0.6, 0.4), hip_roll=0.35, knee=(0.0, 1.3))
STAND23 = PP.DEF23


def guard(d29, g=GUARD):
    o = d29.copy()
    for p, r, k in ((0, 1, 3), (6, 7, 9)):
        o[:, p] = np.clip(o[:, p], *g["hip_pitch"]); o[:, r] = np.clip(o[:, r], -g["hip_roll"], g["hip_roll"]); o[:, k] = np.clip(o[:, k], *g["knee"])
    return o, float(np.mean(np.any(o != d29, axis=1)))


def ease(a, b, n):
    w = np.linspace(0, 1, n)[:, None]; w = w * w * (3 - 2 * w); return (1 - w) * a + w * b


class Specialist:
    """one PBHC policy driving the shared MuJoCo model (parameters swapped in/out)."""
    def __init__(self, m, policy, motion):
        self.m = m; self.sess = ort.InferenceSession(os.path.join(PP.EX, policy, "model_50000.onnx" if os.path.exists(os.path.join(PP.EX, policy, "model_50000.onnx")) else "model_33000.onnx"), providers=["CPUExecutionProvider"])
        mo = PP.load_motion(motion); self.T = len(mo["dof"]) / float(mo["fps"]); self.motion = motion
        self.saved = None; self.ramp_s = 0.0; KEYS = ["actions", "base_ang_vel", "dof_pos", "dof_vel", "projected_gravity", "ref_motion_phase"]; self.KEYS = KEYS
        self.DIM = dict(actions=23, base_ang_vel=3, dof_pos=23, dof_vel=23, projected_gravity=3, ref_motion_phase=1)

    def begin(self, d):
        m = self.m; self.saved = dict(dt=m.opt.timestep, arm=m.dof_armature.copy(), fr=m.actuator_forcerange.copy(), fl=m.actuator_forcelimited.copy())
        m.opt.timestep = 0.005; m.dof_armature[6:] = 0.03
        kp = np.zeros(29); kd = np.zeros(29); kp[PP.IDX23] = PP.KP; kd[PP.IDX23] = PP.KD; kp[PP.WRIST] = 20; kd[PP.WRIST] = 1.0
        for j, i in enumerate(PP.IDX23): m.actuator_forcerange[i] = [-PP.TAU[j], PP.TAU[j]]; m.actuator_forcelimited[i] = 1
        for i in PP.WRIST: m.actuator_forcerange[i] = [-5, 5]; m.actuator_forcelimited[i] = 1
        for i in range(29): m.actuator_gainprm[i, :] = 0; m.actuator_biasprm[i, :] = 0; m.actuator_gainprm[i, 0] = kp[i]; m.actuator_biasprm[i, 1] = -kp[i]; m.actuator_biasprm[i, 2] = -kd[i]
        self.hist = {k: np.zeros((4, self.DIM[k])) for k in self.KEYS}; self.act = np.zeros(23); self.n = 0; self.q_in = d.qpos[7:].copy()

    def step(self, d, pel, rb=None):
        """rb: optional teach.robust.Robust.  Its sensor model supplies what a real G1 would give the policy (gyro, gravity from the attitude filter, encoders) instead of
        exact state, and its push is applied here too.  rb=None is the original exact-state behaviour."""
        m = self.m; sensed = rb is not None and rb.mode != "oracle"
        if sensed:
            rb._estimate(); q, qd = rb.q_m[PP.IDX23], rb.dq_m[PP.IDX23]; gyro = rb.gyro; grav = rb.R_est.T @ np.array([0, 0, -1.0])
        else:
            Rm = d.xmat[pel].reshape(3, 3); q = d.qpos[7:][PP.IDX23]; qd = d.qvel[6:][PP.IDX23]; gyro = d.qvel[3:6]; grav = Rm.T @ np.array([0, 0, -1.0])
        c = dict(actions=self.act.copy(), base_ang_vel=gyro * 0.25, dof_pos=q - PP.DEF23, dof_vel=qd * 0.05, projected_gravity=grav, ref_motion_phase=np.array([self.n * 0.02 / self.T]))
        h = np.concatenate([self.hist[k].reshape(-1) for k in self.KEYS])
        obs = np.concatenate([c["actions"], c["base_ang_vel"], c["dof_pos"], c["dof_vel"], h, c["projected_gravity"], c["ref_motion_phase"]]).astype(np.float32)[None]
        self.act = np.clip(self.sess.run(None, {"actions" if False else "actor_obs": obs})[0][0], -100, 100)
        for k in self.KEYS: self.hist[k] = np.vstack([c[k][None], self.hist[k][:-1]])
        tgt = np.zeros(29); tgt[PP.IDX23] = PP.DEF23 + 0.25 * self.act; tgt[PP.WRIST] = 0
        if self.ramp_s > 0: w = min(1.0, self.n * 0.02 / self.ramp_s); w = w * w * (3 - 2 * w); tgt = w * tgt + (1 - w) * self.q_in   # soften the policy's opening move: targets fade from the handoff pose to the policy's own
        d.ctrl[:] = tgt
        for _ in range(4):
            if rb is not None: rb.apply_push(d)
            mujoco.mj_step(m, d)
            if sensed: rb.sens.sample(d, rb._contact())      # one 200 Hz sensor sample per 5 ms physics step
        if rb is not None: rb.t += 0.02
        self.n += 1

    def done(self): return self.n * 0.02 >= self.T

    def end(self):
        m, s = self.m, self.saved; m.opt.timestep = s["dt"]; m.dof_armature[:] = s["arm"]; m.actuator_forcerange[:] = s["fr"]; m.actuator_forcelimited[:] = s["fl"]
        for i in range(m.nu): m.actuator_gainprm[i, :] = 0; m.actuator_biasprm[i, :] = 0


def plan(d29, secs=None):
    """hand-off start frames (dump time) from the stance-hold detector; the library hold centre is aligned to the video hold centre."""
    from teach.pbhc_test import load_motion
    lib, _, _ = load_motion("Horse-stance_pose"); lh = RT.stance_holds(np.concatenate([lib]), lead=0.0)
    c_lib = (lh[0][0] + lh[0][1]) / 2 if lh else 4.9; out = []; last_end = -1e9
    for a, b in RT.stance_holds(d29, lead=0.0):
        t0 = (a + b) / 2 - c_lib; t0 = max(t0, LEAD + 3.0)
        if secs and t0 + 8.0 > secs + LEAD: continue
        if t0 > last_end + 3.0: out.append(t0); last_end = t0 + 7.0
    return out


def run(d29_in, handoffs, use_guard=True, secs=None, verbose=True, ease_s=1.0, hold_s=0.5, ramp_s=0.3, frame_cb=None, tracker=None, push=None, abort=None):
    n = len(d29_in) if not secs else min(len(d29_in), int((secs + LEAD) * 50) + 75)
    ref = d29_in[:n].copy(); gfrac = 0.0
    if use_guard: ref, gfrac = guard(ref)
    t = tracker or PM.PMTracker(); m, d = t.m, t.d; spec = Specialist(m, "horse_stance_pose", "Horse-stance_pose"); spec.ramp_s = ramp_s; STAND = PM.DEFAULT.copy(); STAND[PP.IDX23] = PP.DEF23; STAND[PP.WRIST] = 0
    sched = []   # (frame_start, kind)
    for h in handoffs:
        k0 = int(round(h * 50)); a, b = max(k0 - int((ease_s + hold_s) * 50), 0), k0 - int(hold_s * 50)
        ref[a:b] = ease(ref[a], STAND, b - a) if False else ease(ref[a], STAND, b - a); ref[b:k0] = STAND
        sched.append(k0)
    vel = np.gradient(ref, PM.DT, axis=0).astype(np.float32); rot = t.reference_from_joints(ref)
    t.reset(ref[0]); rb = t if hasattr(t, "_estimate") else None
    if push is not None and rb is not None: t.t_push = push
    log = dict(q=[], tilt=[], pel=[], mode=[]); fell = None; k = 0; hi = 0; mode = "general"; resume_end = -1; events = []
    video = ref.copy()
    while k < n:
        if mode == "general" and hi < len(sched) and k == sched[hi]:
            mode = "specialist"; spec.begin(d); events.append(("handoff", k * 0.02))
        if mode == "specialist":
            spec.step(d, t.pelvis, rb)
            bad = False
            if abort and rb is not None and rb.mode in ("est", "inekf"):   # supervisor: estimated signals only.  Thresholds sit above everything seen in undisturbed specialist runs
                tl_, gy_, cp_ = rb.signals(); bad = tl_ > abort["tilt"] or gy_ > abort["gyro"] or cp_ > abort["cp"]
            if spec.done() or bad:
                spec.end(); mode = "general"; hi += 1; q_end = d.qpos[7:].copy(); events.append(("abort" if bad else "resume", k * 0.02))
                nb = min(50, n - k - 1); ref[k + 1:] = video[k + 1:]
                if nb > 0: ref[k + 1:k + 1 + nb] = ease(q_end, video[k + 1 + nb] if k + 1 + nb < n else video[-1], nb)
                vel = np.gradient(ref, PM.DT, axis=0).astype(np.float32); rot = t.reference_from_joints(ref); t.last_action = np.zeros(29, np.float32)
        else:
            t.step(ref.astype(np.float32), vel, rot, k)
        Rb = d.xmat[t.pelvis].reshape(3, 3); tilt = float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))
        if frame_cb and k % 2 == 0: frame_cb(k, m, d, mode)
        log["q"].append(d.qpos[7:].copy()); log["tilt"].append(tilt); log["pel"].append(d.xpos[t.pelvis].copy()); log["mode"].append(mode)
        if fell is None and (d.xpos[t.pelvis][2] < 0.45 or tilt > 60): fell = round(k * 0.02 - LEAD, 2); break
        k += 1
    for key in ("q", "tilt", "pel"): log[key] = np.array(log[key])
    log["mode"] = np.array(log["mode"]); log.update(fell=fell, events=events, video=video[:len(log["q"])], guard_frac=gfrac, n=len(log["q"])); return log


def report(name, L):
    q, v, tl, md = L["q"], L["video"], L["tilt"], L["mode"]; gen = md == "general"; sl = slice(int((LEAD + 1.0) * 50), None)
    err = np.degrees(np.abs(q - v))[:, :12]; legs = err[gen][:, :].mean() if gen.any() else 0
    s = "%-30s | %5.1f s run | fell=%s | max tilt %.0f deg | legs err (general frames) %.1f deg | guard altered %.0f%% of frames | events %s" % (name, L["n"] * 0.02 - LEAD, L["fell"], tl.max(), legs, 100 * L["guard_frac"], [(e, round(t_ - LEAD, 1)) for e, t_ in L["events"]])
    print(s); return s


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("--secs", type=float, default=None); ap.add_argument("--no-handoff", action="store_true"); ap.add_argument("--no-guard", action="store_true"); a = ap.parse_args(argv)
    d29 = np.load(a.dump); hs = [] if a.no_handoff else plan(d29, a.secs); print("hand-offs planned at dump time (video time + 1.5 s):", [round(h, 1) for h in hs])
    L = run(d29, hs, use_guard=not a.no_guard, secs=a.secs); return report(os.path.basename(a.dump) + (" handoff" if hs else " general"), L), L




def compare(dump, secs=None):
    """general-only (guarded) vs hand-off on the same clip; knee flexion during each detected stance hold and tilt around the switches."""
    d29 = np.load(dump); hs = plan(d29, secs); holds = RT.stance_holds(d29, lead=0.0)
    G = run(d29, [], secs=secs); H = run(d29, hs, secs=secs); name = os.path.basename(dump)
    print("== %s | holds (dump s) %s | hand-offs %s" % (name, [(round(a, 1), round(b, 1)) for a, b in holds], [round(h, 1) for h in hs]))
    for tag, L in (("general only", G), ("with hand-off", H)): report(tag, L)
    for a, b in holds:
        i, j = int(a * 50), int(b * 50); kv = (L_ := G)["video"][i:j][:, [3, 9]].mean(); res = []
        for tag, L in (("general only", G), ("with hand-off", H)):
            if len(L["q"]) > j: res.append("%s knee %.2f" % (tag, L["q"][i:j][:, [3, 9]].mean()))
        print("   hold %.1f-%.1f s: video-reference knee flexion %.2f rad | %s" % (a - LEAD, b - LEAD, kv, " | ".join(res)))
    for e, t_ in H["events"]:
        i = int(t_ * 50); w = slice(max(i - 100, 0), i + 100); print("   %s at %.1f s: max tilt within +-2 s: with hand-off %.1f deg, general only %.1f deg" % (e, t_ - LEAD, H["tilt"][w].max(), G["tilt"][w].max()))
    return G, H




def render(dump, video, secs, out):
    """source video | G1 (general tracker / specialist label) | with the hand-off run on that clip."""
    import cv2
    d29 = np.load(dump); hs = plan(d29, secs); cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; Hh, Ww = 540, 480; R = {}; frames = []
    def cb(k, m, d, mode):
        if "r" not in R:
            m.vis.global_.offwidth, m.vis.global_.offheight = Ww, Hh; R["r"] = mujoco.Renderer(m, Hh, Ww); R["c"] = mujoco.MjvCamera(); R["c"].elevation = -8; R["c"].azimuth = 150; R["c"].distance = 2.8
        R["c"].lookat[:] = [d.xpos[1][0], d.xpos[1][1], 0.75]; R["r"].update_scene(d, camera=R["c"]); g = cv2.cvtColor(R["r"].render(), cv2.COLOR_RGB2BGR).copy()
        tv = k * 0.02 - LEAD; cap.set(cv2.CAP_PROP_POS_MSEC, max(tv, 0) * 1000); ok, f = cap.read()
        f = cv2.resize(f, (int(f.shape[1] * Hh / f.shape[0]), Hh)) if ok else np.zeros((Hh, Ww, 3), np.uint8); f = cv2.resize(f, (Ww, Hh))
        cv2.rectangle(g, (0, 0), (Ww, 34), (30, 30, 30), -1); cv2.putText(g, "G1: " + ("KungfuBot specialist" if mode == "specialist" else "general tracker"), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120) if mode == "specialist" else (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(f, (0, 0), (Ww, 34), (30, 30, 30), -1); cv2.putText(f, "video  t=%.1f s" % max(tv, 0), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); frames.append(np.hstack([f, g]))
    L = run(d29, hs, secs=secs, frame_cb=cb); vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (2 * Ww, Hh))
    for fr in frames: vw.write(fr)
    vw.release(); print("wrote", out, len(frames), "frames; fell:", L["fell"], "events", [(e, round(t_ - LEAD, 1)) for e, t_ in L["events"]]); return L


if __name__ == "__main__":
    if "--render" in sys.argv: render(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
    elif "--compare" in sys.argv: compare(sys.argv[1], float(sys.argv[sys.argv.index("--secs") + 1]) if "--secs" in sys.argv else None)
    else: main()
