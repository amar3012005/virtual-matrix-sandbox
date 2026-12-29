#!/usr/bin/env python
"""Render the chain  pose points from a clip  ->  aligned onto the G1's joints (IK skill)  ->  G1 moving under physics  as one video.

Panels (left to right):
  1  SOURCE POSE   the human joints/lines (shoulders, elbows, wrists, hips) from the clip, front + side view, wrist trail.
                   NOTE: the clip is the boxing mocap (teach/data/motion_boxing.npz), the stand-in for a video's pose output.
  2  ALIGNMENT     side view in the G1 pelvis frame: the human arm lines scaled to the G1's arm length (blue) over the G1's actual
                   arm lines in the physics sim (orange); numbers show the wrist gap and the G1 joint angles the IK found.
  3  PHYSICS       the G1 in MuJoCo (free base, gravity, torque-limited PD, TWIST whole-body balance) executing its OWN skill
                   (teach/skills_db/robots/g1/punch_v1.json) with the waist/arm correction from teach/whole_body.py.
Run: .venv/bin/python -m teach.visualize [--out teach/out/punch_pipeline.mp4]
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2, mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from teach import whole_body as W  # noqa: E402
T = W.T
PW, PH = 480, 540
BLUE, ORANGE, GREY, GREEN, RED, WHITE = (230, 150, 40), (40, 140, 255), (150, 150, 150), (90, 200, 90), (60, 60, 230), (240, 240, 240)


def put(img, txt, xy, s=0.5, c=WHITE, th=1):
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, s, c, th, cv2.LINE_AA)


def line(img, a, b, c, th=3): cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), c, th, cv2.LINE_AA)
def dot(img, p, c, r=6): cv2.circle(img, (int(p[0]), int(p[1])), r, c, -1, cv2.LINE_AA)


def human_track(npz, window, side):
    d = np.load(npz, allow_pickle=True); t = d["t"]; k = d["kpw"]
    i = (t >= window[0]) & (t <= window[1]); return t[i], k[i]


def panel_source(kpw_f, trail, phase, side):
    img = np.full((PH, PW, 3), 28, np.uint8); put(img, "1  SOURCE: pose points from clip", (12, 24), 0.55)
    ids = dict(ls=11, rs=12, le=13, re=14, lw=15, rw=16, lh=23, rh=24); P = {k: kpw_f[v, :3] for k, v in ids.items()}
    hc = (P["lh"] + P["rh"]) / 2
    for view, (ox, oy, name) in enumerate(((PW * 0.5, 190, "front"), (PW * 0.38, 470, "side"))):
        sc = 330.0
        def prj(p):
            q = p - hc
            return (ox + sc * q[0], oy + sc * q[1]) if view == 0 else (ox + sc * (-q[2]), oy + sc * q[1])
        for a, b in (("ls", "rs"), ("lh", "rh"), ("ls", "lh"), ("rs", "rh"), ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw")):
            act = a[0] == ("l" if side == "left" else "r") or b[0] == ("l" if side == "left" else "r")
            if (a, b) in (("ls", "rs"), ("lh", "rh"), ("ls", "lh"), ("rs", "rh")): act = False
            line(img, prj(P[a]), prj(P[b]), BLUE if act else GREY, 4 if act else 2)
        for k_, p in P.items(): dot(img, prj(p), BLUE if k_[0] == ("l" if side == "left" else "r") and k_[1] in "sew" and k_ not in ("lh", "rh") else GREY, 6)
        wk = "lw" if side == "left" else "rw"
        for j in range(1, len(trail)):
            q0 = trail[j - 1] - hc; q1 = trail[j] - hc
            f = (lambda q: (ox + sc * q[0], oy + sc * q[1])) if view == 0 else (lambda q: (ox + sc * (-q[2]), oy + sc * q[1]))
            line(img, f(q0), f(q1), (200, 200, 90), 1)
        put(img, name + " view", (12, 48 if view == 0 else 300), 0.4, GREY)
    put(img, "stand-in for a video's pose output", (12, PH - 14), 0.4, GREY)
    return img


def panel_align(rel, phase, human_rel, scale, g1, joint_deg, side, gap, label):
    img = np.full((PH, PW, 3), 28, np.uint8); put(img, "2  ALIGN: human lines -> G1 joints (IK)", (12, 24), 0.55)
    sc = 520.0; ox, oy = 150, 330                     # side view: x forward -> right, z up -> up; origin = G1 shoulder
    def prj(p): return (ox + sc * p[0], oy - sc * p[2])
    sh, el, wr = g1
    if human_rel is not None:
        he, hw = human_rel[0] * scale, human_rel[1] * scale
        line(img, prj(np.zeros(3)), prj(he), BLUE, 4); line(img, prj(he), prj(hw), BLUE, 4)
        dot(img, prj(he), BLUE, 7); dot(img, prj(hw), BLUE, 9)
    line(img, prj(sh - sh), prj(el - sh), ORANGE, 3); line(img, prj(el - sh), prj(wr - sh), ORANGE, 3)
    dot(img, prj(el - sh), ORANGE, 6); dot(img, prj(wr - sh), ORANGE, 8); dot(img, prj(np.zeros(3)), WHITE, 9)
    put(img, "shoulder", (ox - 30, oy + 28), 0.4, GREY)
    line(img, (20, 480), (40, 480), BLUE, 4); put(img, "human arm (scaled to G1 arm length)", (48, 484), 0.42, WHITE)
    line(img, (20, 502), (40, 502), ORANGE, 3); put(img, "G1 arm in the physics sim (to hand tip)", (48, 506), 0.42, WHITE)
    put(img, "wrist gap: %s" % (("%.1f cm" % (100 * gap)) if gap is not None else "- (ease-in / out)"), (12, 56), 0.5, GREEN if (gap is not None and gap < 0.058) else WHITE)
    put(img, label, (12, 80), 0.45, GREY)
    names = ["shoulder pitch", "shoulder roll", "shoulder yaw", "elbow", "wrist roll"]
    for i, (n, v) in enumerate(zip(names, joint_deg)): put(img, "%-15s %6.1f deg" % (n, v), (12, 118 + 18 * i), 0.4, GREY)
    put(img, "joints = what the G1 solved for itself", (12, 118 + 18 * 5 + 6), 0.38, GREY)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "out", "punch_pipeline.mp4"))
    ap.add_argument("--human", default=os.path.join(HERE, "skills_db", "human", "punch_demo.json"))
    ap.add_argument("--skill", default=os.path.join(HERE, "skills_db", "robots", "g1", "punch_v1.json")); ap.add_argument("--correct", type=int, default=2)
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sk = json.load(open(a.skill)); hs = json.load(open(a.human)); side = sk["side"]
    mot_o, win, dur = W.build_reference(sk)
    # corrected reference (same measure-and-correct pass as whole_body.main, calibrated on the nominal run)
    mot = dict(mot_o); mot["dof_pos"] = mot_o["dof_pos"].copy(); idx = W.ARM_IDX[side] + W.WAIST; MO = T.Motion(mot_o)
    for it in range(a.correct):
        r = W.rollout(mot, side, dur, win, gravcomp=True); err = r["arm_q"] - np.array([MO.frame(t)[4][idx] for t in r["ts"]])
        k = np.ones(9) / 9; err = np.stack([np.convolve(np.pad(err[:, j], (4, 4), mode="edge"), k, mode="valid") for j in range(len(idx))], 1)
        for i, row in enumerate(np.round(r["ts"] * 50).astype(int) - 1):
            if 0 <= row < len(mot["dof_pos"]): mot["dof_pos"][row, idx] -= 0.8 * err[i]
    # human source
    th, kh = human_track(hs["source_motion"], hs["window_s"], side)
    # collected during the rollout
    frames = []; m0 = mujoco.MjModel.from_xml_path(W.XML)
    sh_b, el_b, wr_b = (m0.body(f"{side}_{n}").id for n in ("shoulder_pitch_link", "elbow_link", "wrist_roll_link")); pel = m0.body("pelvis").id
    d0 = mujoco.MjData(m0); d0.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_kinematics(m0, d0)
    from teach.sandbox import load_robot
    L = float(load_robot("g1").arms[side].arm_len_m)  # same arm length the skill was retargeted with (shoulder->elbow->wrist tip, teach.sandbox)
    chain = float(np.linalg.norm(d0.xpos[el_b] - d0.xpos[sh_b]) + np.linalg.norm(d0.xpos[wr_b] - d0.xpos[el_b]))
    he, hw = np.array(hs["elbow_rel"]), np.array(hs["wrist_rel"]); t_on, t_off = win
    R = {}; trail = []
    def hook(k, t, m, d):
        if k % 2: return
        if "r" not in R: m.vis.global_.offheight = PH; m.vis.global_.offwidth = PW; R["r"] = mujoco.Renderer(m, PH, PW); R["cam"] = mujoco.MjvCamera(); R["cam"].azimuth, R["cam"].elevation, R["cam"].distance = 125, -8, 2.3
        R["cam"].lookat[:] = [d.xpos[pel][0] + 0.15, d.xpos[pel][1], 0.85]
        R["r"].update_scene(d, camera=R["cam"]); g = cv2.cvtColor(R["r"].render(), cv2.COLOR_RGB2BGR).copy()
        Rm = d.xmat[pel].reshape(3, 3).T; pp = lambda b: Rm @ (d.xpos[b] - d.xpos[pel])
        shp, elp, wrp = pp(sh_b), pp(el_b), pp(wr_b)
        wrp = wrp + (wrp - elp) / np.linalg.norm(wrp - elp) * (L - chain)   # extend from the wrist-roll link to the hand tip the skill was solved for
        ph = (t - t_on) / (t_off - t_on); inw = 0 <= ph <= 1
        hrel = None; gap = None
        if inw:
            i = min(int(ph * (len(he) - 1)), len(he) - 1); hrel = (he[i], hw[i]); gap = float(np.linalg.norm((wrp - shp) - hw[i] * L))
        q = d.qpos[7:][W.ARM_IDX[side]]
        pt = np.interp(ph, np.linspace(0, 1, len(th)), np.arange(len(th))) if inw else (0 if ph < 0 else len(th) - 1)
        fi = int(round(pt)); trail_pts = kh[:fi + 1, 15 if side == "left" else 16, :3]
        A = panel_source(kh[fi], trail_pts, ph, side)
        label = "phase %3.0f%%  | human %.2fs -> G1 x%.1f slower" % (100 * np.clip(ph, 0, 1), hs["duration_s"], sk["time_scale"]) if inw else ("easing into guard" if ph < 0 else "easing back")
        B = panel_align(None, ph, hrel, L, (shp, elp, wrp), np.degrees(q), side, gap, label)
        G = g; put(G, "3  PHYSICS: G1 moves (gravity, balance)", (12, 24), 0.55); put(G, "t=%.2fs  G1 runs its own verified skill" % t, (12, PH - 14), 0.4, WHITE)
        cv2.rectangle(G, (0, 0), (PW, 36), (28, 28, 28), -1); put(G, "3  PHYSICS: G1 under gravity + balance", (12, 24), 0.55)
        frames.append(np.hstack([A, B, G]))
    r = W.rollout(mot, side, dur, win, gravcomp=True, hook=hook)
    print("rollout: fell=%s tilt=%.1f deg frames=%d" % (r["fell"], r["tilt_deg"], len(frames)))
    tmp = a.out.replace(".mp4", "_raw.mp4"); vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (PW * 3, PH))
    for f in frames: vw.write(f)
    for _ in range(25): vw.write(frames[-1])
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out], check=True); os.remove(tmp)
    cv2.imwrite(a.out.replace(".mp4", "_mid.png"), frames[len(frames) * 55 // 100])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
