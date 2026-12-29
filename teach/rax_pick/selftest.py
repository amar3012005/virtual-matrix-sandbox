"""Is the world physically sound?  camera view, standing stability, reachability, and whether a closed hand can hold the ball.  (Developer check; never given to the agent.)"""
import numpy as np, mujoco, sys
from PIL import Image
from teach.rax_pick.env import *
e = PickEnv(); OUT = sys.argv[1]
for s in range(3):
    e.reset(s); im, z = e.images(); Image.fromarray(im).save(f"{OUT}/cam{s}.png"); print("layout", s, "table %.3f" % e.table_h, "ball", e.ball0.round(3), "pelvis", e.d.xpos[e.pel].round(3), "tilt %.1f" % e.tilt(), "ball moved %.4f" % np.linalg.norm(e.d.xpos[e.ball] - e.ball0))
    b = e.d.xpos[e.pel]; Rp = e.d.xmat[e.pel].reshape(3, 3); p = Rp.T @ (e.d.xpos[e.ball] - b); T = e.cam_pose(e.encoders()); pc = np.linalg.inv(T) @ [*p, 1]; f = H / 2 / np.tan(np.radians(FOVY / 2)); u, v = W / 2 + f * pc[0] / pc[2], H / 2 + f * pc[1] / pc[2]; print("   ball pixel %.0f %.0f depth there %d mm, expected surface %.0f" % (u, v, z[int(v), int(u)] if 0 <= v < H and 0 <= u < W else -1, 1000 * (pc[2] - BALL_R)))
    side = "left" if p[1] > 0 else "right"
    for name, f_, n_ in (("side, level", [1, 0, 0], [0, 1 if side == "right" else -1, 0]), ("45 down", [1, 0, -1], [0, 1 if side == "right" else -1, 0]), ("top-down", [0, 0, -1], [0, 1 if side == "right" else -1, 0]), ("palm down", [1, 0, 0], [0, 0, -1]), ("any", None, None)):
        r = e.ik(side, p, f_, n_); print("   %-12s %s err %.1f cm, %.0f/%.0f deg" % (name, side, 100 * r["pos_err_m"], r["fingers_err_deg"], r["palm_err_deg"]))
v = mujoco.Renderer(e.m, H, W); v.update_scene(e.d, "view"); Image.fromarray(v.render()).save(f"{OUT}/view.png")
# grip check: teleport the ball into the open right hand held in free space, close, let physics decide
e.reset(1); m, d = e.m, e.d; q = e.ik("right", [.28, -.2, .15], [1, 0, 0], [0, 1, 0])["q"]; F = np.hstack([minjerk(e.q_cmd, q, 100), np.zeros((100, 2))]); e._run(F); g = m.geom("ball").id
for close in (.5, .7, .85, 1.):
    keep = [d.qpos.copy(), d.qvel.copy(), e.hist, e.last_act.copy(), e.steps]; m.body_gravcomp[e.ball] = 1
    for k in range(60):
        c, _, _ = e.hand("right", d); d.qpos[e.bq:e.bq + 3] = c if k < 25 else d.qpos[e.bq:e.bq + 3]
        if k < 25: d.qvel[e.bv:e.bv + 6] = 0
        e._run(np.concatenate([q, [0, close * min(1, k / 25)]])[None])
    m.body_gravcomp[e.ball] = 0; mujoco.mj_setConst; e._run(np.tile(np.concatenate([q, [0, close]]), (150, 1))); c, _, _ = e.hand("right", d); print("grip closure %.2f: ball-to-hand-centre after 3 s of gravity: %.3f m, finger torque max %.2f" % (close, np.linalg.norm(d.xpos[e.ball] - c), np.abs(d.actuator_force[e.ha]).max()))
    d.qpos[:], d.qvel[:] = keep[0], keep[1]; e.hist, e.last_act, e.steps = keep[2], keep[3], keep[4]; mujoco.mj_forward(m, d)
