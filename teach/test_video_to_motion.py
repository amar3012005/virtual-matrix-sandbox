"""Plain-assert tests. Run from the project root:  .venv/bin/python -m teach.test_video_to_motion"""
import json
import os
import sys
import tempfile

import numpy as np

from teach import video_to_motion as v

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BVH = os.path.join(ROOT, "third_party/gmr_work/GMR/assets/xsens_bvh_test/251021_04_boxing_120Hz_cm_3DsMax.bvh")
G1 = os.path.join(ROOT, "third_party/menagerie_extra/unitree_g1/scene.xml")
TMP = tempfile.mkdtemp(prefix="v2m_")
REPORT = {}


def test_bvh():
    out = v.bvh_to_motion(BVH, out_npz=os.path.join(TMP, "motion_boxing.npz"), name="boxing")
    z = np.load(out, allow_pickle=False)
    assert set(["fps", "t", "kpw", "source", "windows", "quality"]) <= set(z.files)
    k, t = z["kpw"], z["t"]
    assert k.ndim == 3 and k.shape[1:] == (33, 4) and k.dtype == np.float32, k.shape
    assert len(t) == len(k) > 500 and abs(float(z["fps"]) - 30) < 0.01
    assert np.isfinite(k).all() and np.isfinite(t).all()
    assert abs(float(np.mean(0.5 * (k[:, 23, :3] + k[:, 24, :3])))) < 1e-5          # hip-centred
    assert k[:, 11, 0].mean() > k[:, 12, 0].mean()                                   # left shoulder is image-right (+x)
    assert np.median(k[:, 11, 1] - k[:, 23, 1]) < -0.2                               # shoulders above hips (y is down)
    ua = np.concatenate([np.linalg.norm(k[:, a, :3] - k[:, b, :3], axis=1) for a, b in ((11, 13), (12, 14))])
    fa = np.concatenate([np.linalg.norm(k[:, a, :3] - k[:, b, :3], axis=1) for a, b in ((13, 15), (14, 16))])
    assert 0.25 <= ua.min() and ua.max() <= 0.40, (ua.min(), ua.max())
    assert 0.20 <= fa.min() and fa.max() <= 0.35, (fa.min(), fa.max())
    w = z["windows"]
    assert w.shape[1] == 2 and len(w) >= 3, w.shape
    assert (w[:, 1] > w[:, 0]).all() and (w[:, 0] >= 0).all() and (w[:, 1] <= t[-1] + 1e-6).all()
    ext = v.body_extension(k)
    q = json.loads(str(z["quality"]))
    for s, (a, b) in zip(q["strikes"], w):
        e, _ = ext[s["side"]]
        m = (t >= a) & (t <= b)
        assert np.nanmax(e[m]) > 0.5, (s, np.nanmax(e[m]))
    # the whole-clip body-frame forward points to where the nose is (nose ahead of shoulder midpoint)
    F, _ = v._forward_axes(k, np.ones(len(k), bool))
    assert np.mean(np.einsum("ij,ij->i", k[:, 0, :3] - 0.5 * (k[:, 11, :3] + k[:, 12, :3]), F) > 0) > 0.95
    REPORT["bvh"] = dict(n_windows=int(len(w)), windows=np.round(w, 2).tolist(), upper_arm_m=[float(ua.min()), float(ua.mean()), float(ua.max())],
                         forearm_m=[float(fa.min()), float(fa.mean()), float(fa.max())], frames=int(len(k)))
    print("bvh ok: %d strike windows, upper arm %.3f-%.3f m, forearm %.3f-%.3f m" % (len(w), ua.min(), ua.max(), fa.min(), fa.max()))


def test_strikes_rotated_body():
    """Same BVH motion yawed 90 degrees about the vertical axis: strikes must still be found (video is not necessarily frontal)."""
    z = np.load(v.bvh_to_motion(BVH, out_npz=os.path.join(TMP, "m.npz"), name="x"))
    k = z["kpw"].copy()
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    k[:, :, :3] = k[:, :, :3] @ R.T
    w0 = v.detect_strikes(z["kpw"], float(z["fps"]))
    w1 = v.detect_strikes(k, float(z["fps"]))
    assert len(w1) == len(w0) >= 3 and np.allclose(w0, w1, atol=0.2), (w0, w1)
    print("yaw-invariance ok (%d windows)" % len(w1))


def render_test_video(path, seconds=3.0, fps=30, size=(480, 640)):
    """Render the menagerie G1 swinging its arms (MuJoCo offscreen). Returns a description string; falls back to OpenCV drawing."""
    import cv2
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_path(G1)
        d = mujoco.MjData(m)
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in
               ("right_shoulder_pitch_joint", "right_elbow_joint", "left_shoulder_pitch_joint", "left_elbow_joint")}
        assert all(i >= 0 for i in ids.values()), ids
        r = mujoco.Renderer(m, size[0], size[1])
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.0, 0.8]
        cam.distance, cam.azimuth, cam.elevation = 2.8, 180, -5     # robot faces +x; look from the front
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[1], size[0]))
        for i in range(int(seconds * fps)):
            ph = 2 * np.pi * i / fps * 1.0
            d.qpos[m.jnt_qposadr[ids["right_shoulder_pitch_joint"]]] = -1.2 * (0.5 + 0.5 * np.sin(ph))
            d.qpos[m.jnt_qposadr[ids["right_elbow_joint"]]] = 1.0 * (0.5 - 0.5 * np.sin(ph))
            d.qpos[m.jnt_qposadr[ids["left_shoulder_pitch_joint"]]] = -1.2 * (0.5 + 0.5 * np.sin(ph + np.pi))
            d.qpos[m.jnt_qposadr[ids["left_elbow_joint"]]] = 1.0 * (0.5 - 0.5 * np.sin(ph + np.pi))
            mujoco.mj_forward(m, d)
            r.update_scene(d, cam)
            vw.write(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        vw.release()
        r.close()
        return "mujoco G1 render"
    except Exception as ex:  # noqa
        H, W = size
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for i in range(int(seconds * fps)):
            f = np.full((H, W, 3), 255, np.uint8)
            cv2.circle(f, (W // 2, H // 4), 30, (0, 0, 0), 3)
            cv2.line(f, (W // 2, H // 4 + 30), (W // 2, H // 2), (0, 0, 0), 3)
            vw.write(f)
        vw.release()
        return "opencv fallback (mujoco failed: %r)" % (ex,)


def test_video_path():
    p = os.path.join(TMP, "g1_arms.mp4")
    how = render_test_video(p)
    assert os.path.getsize(p) > 1000
    out = v.video_to_motion(p, out_npz=os.path.join(TMP, "motion_g1.npz"), name="g1")
    z = np.load(out, allow_pickle=False)
    q = json.loads(str(z["quality"]))
    assert z["kpw"].shape[1:] == (33, 4) and len(z["t"]) == len(z["kpw"]) > 30
    assert "valid_fraction" in q and "arm_visibility_mean" in q and "jitter_m" in q
    assert 0.0 <= q["valid_fraction"] <= 1.0 and np.isfinite(z["kpw"]).all()
    REPORT["video"] = dict(how=how, valid_fraction=q["valid_fraction"], detected_fraction=q["detected_fraction"],
                           arm_visibility_mean=q["arm_visibility_mean"], jitter_m=q["jitter_m"], n_frames=q["n_frames"],
                           person_detected=q["person_detected"], n_strikes=q["n_strikes"])
    print("video path ran on '%s': valid_fraction=%.3f (person detected: %s), strikes=%d" %
          (how, q["valid_fraction"], q["person_detected"], q["n_strikes"]))


def test_gap_interp_and_smoothing():
    fps = 30.0
    N = 60
    x = np.tile(np.linspace(0, 1, N)[:, None], (1, 4))
    valid = np.ones(N, bool)
    valid[10:14] = False          # 4 frames = 0.13 s < 0.3 s: filled
    valid[30:45] = False          # 15 frames = 0.5 s: stays invalid
    y, vv = v._interp_gaps(x, valid, fps)
    assert vv[10:14].all() and not vv[30:45].any()
    assert np.allclose(y[10:14], x[10:14], atol=1e-9)
    print("gap interpolation ok")


if __name__ == "__main__":
    test_bvh()
    test_strikes_rotated_body()
    test_gap_interp_and_smoothing()
    test_video_path()
    print("REPORT", json.dumps(REPORT))
    print("ALL TESTS PASSED")
    sys.exit(0)
