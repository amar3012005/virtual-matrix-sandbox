"""Turn a saved run into a video, from the recorded motion (no simulation, no agent):
   .venv/bin/python -m teach.restack.replay list [word]        .venv/bin/python -m teach.restack.replay NAME OUT.mp4 [speed]"""
import os, sys, glob, json, time, subprocess, numpy as np, mujoco
from teach.restack import room as R
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out"); DIRS = [os.path.join(ROOT, d) for d in ("recordings", "live")]


def runs(word=""):
    D = {}
    for d in DIRS:
        for j in glob.glob(d + "/*.json"):
            m = json.load(open(j))
            if m["kind"] == "restack" and word in m["label"] and os.path.exists(j[:-5] + ".bin"): D[os.path.basename(j)[:-5]] = (m, j[:-5] + ".bin")
    return sorted(D.items())


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for n, (m, b) in runs(" ".join(sys.argv[2:])): print(n, time.strftime("%d %b %H:%M", time.localtime(m["started"])), "%4.0f s" % (os.path.getsize(b) / 4 / (4 + m["nq"]) / 25), m["label"])
        sys.exit()
    m, b = dict(runs())[sys.argv[1]]; speed = int(sys.argv[3]) if len(sys.argv) > 3 else 1; A = np.fromfile(b, "<f4"); k = 4 + m["nq"]; A = A[:len(A) // k * k].reshape(-1, k)[::speed]; M = R.build(); d = mujoco.MjData(M); R.dress(M, R.layout(m["seed"])); W, H = 960, 540; M.vis.global_.offwidth, M.vis.global_.offheight = W, H; r = mujoco.Renderer(M, H, W); c = mujoco.MjvCamera(); c.lookat[:] = [0, 0, .8]; c.distance, c.azimuth, c.elevation = 4.6, 180, -22
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "22", sys.argv[2]], stdin=subprocess.PIPE)
    for row in A: d.qpos[:] = row[4:]; mujoco.mj_kinematics(M, d); mujoco.mj_camlight(M, d); r.update_scene(d, c); p.stdin.write(r.render().tobytes())
    p.stdin.close(); p.wait(); print(sys.argv[2], "%.0f s of video, frames %d" % (len(A) / 25, len(A)))
