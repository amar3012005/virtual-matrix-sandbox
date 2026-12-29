"""dancer | version A | version B, same robot and sensor noise.  python -m teach.salsa_agent.film <practice|repeat|other> <seed> <folder A> <folder B> <out.mp4>"""
import sys, os, cv2, numpy as np, mujoco
from teach.salsa_agent import judge as J
from teach.pm_tracker import XML
if __name__ == "__main__":
    from teach.fast.lane import one_at_a_time; lock = one_at_a_time(); c, seed, a, b, out = sys.argv[1:]; R = [J.evaluate(c, d, (int(seed),))[0] for d in (a, b)]; print(["%.1f" % r["total"] for r in R]); Z = J.material(c); cap = cv2.VideoCapture(Z["video"]); F = []
    while len(F) < len(Z["kp"]):
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; e = min(h, w); F.append(cv2.resize(f[(h - e) // 2:(h + e) // 2, (w - e) // 2:(w + e) // 2], (640, 640)))
    m = mujoco.MjModel.from_xml_path(XML); m.vis.global_.offwidth = m.vis.global_.offheight = 640; d = mujoco.MjData(m); r = mujoco.Renderer(m, 640, 640); C = [mujoco.MjvCamera() for _ in R]; vw = cv2.VideoWriter(out + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (1920, 640))
    for x in C: x.elevation, x.distance, x.azimuth = -8, 2.7, 0.; x.lookat[:] = [0, 0, .75]
    for k in range(0, min(len(x["Q"]) for x in R), 2):
        P = [F[int(np.clip((k - J.LEAD) * J.DT * Z["fps"], 0, len(F) - 1))].copy()]
        for x, cam in zip(R, C): d.qpos[:] = x["Q"][k]; mujoco.mj_forward(m, d); cam.lookat[:2] += .05 * (d.qpos[:2] - cam.lookat[:2]); r.update_scene(d, camera=cam); P.append(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR).copy())
        for p, t in zip(P, ("Dancer", "Before", "Coding agent")): cv2.putText(p, t, (16, 36), 0, 1, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(np.hstack(P))
    vw.release(); os.system('ffmpeg -v error -y -i "%s.raw.mp4" -c:v libx264 -crf 20 -pix_fmt yuv420p "%s"' % (out, out)); os.unlink(out + ".raw.mp4")
