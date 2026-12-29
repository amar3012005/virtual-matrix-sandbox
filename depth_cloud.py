"""Monocular depth -> coloured 3D point cloud of everything the webcam sees, placed in the MuJoCo scene in front of the G1.

Depth Anything V2 Small (Apache-2.0, official weights) gives RELATIVE depth per pixel. It is anchored to a metric scale with
the person's shoulder width (assume 0.40 m), so distances are approximate. This is single-camera depth, not SLAM: the camera is fixed,
so there is no camera motion to map; every frame is a fresh cloud.
"""
import os
import sys
import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "Depth-Anything-V2"))
WEIGHTS = os.path.join(HERE, "models", "depth_anything_v2_vits.pth")
CAM_X, CAM_Z = 0.08, 1.25  # the webcam is the G1's eye: just in front of the torso, at head height (sim metres)
SHOULDER_M = 0.40
HFOV_FX = 0.8  # fx = 0.8 * image width (about a 65 degree horizontal field of view; typical webcam, not calibrated)


class DepthCloud:
    def __init__(self, input_size=336, stride=10):
        import torch
        from depth_anything_v2.dpt import DepthAnythingV2
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.m = m.to(self.dev).eval()
        self.size, self.stride = input_size, stride
        self.z_person = 1.5

    def person_distance(self, kp, w):
        """Distance to the person (m) from shoulder width in pixels; keeps the last value if no person."""
        if kp is not None and min(kp[11, 3], kp[12, 3]) > 0.5:
            sw = abs(kp[11, 0] - kp[12, 0]) * w
            if sw > 8:
                z = HFOV_FX * w * SHOULDER_M / sw
                self.z_person = 0.8 * self.z_person + 0.2 * float(np.clip(z, 0.4, 4.0))
        return self.z_person

    def compute(self, frame_bgr, kp):
        h, w = frame_bgr.shape[:2]
        with self.torch.no_grad():
            disp = self.m.infer_image(frame_bgr, self.size)  # (h, w) float, larger = nearer, affine-invariant
        zp = self.person_distance(kp, w)
        if kp is not None and kp[11, 3] > 0.5 and kp[12, 3] > 0.5:
            cx_, cy_ = int((kp[11, 0] + kp[12, 0]) / 2 * w), int((kp[11, 1] + kp[12, 1]) / 2 * h + 0.12 * h)
        else:
            cx_, cy_ = w // 2, h // 2
        y0, y1, x0, x1 = max(cy_ - 20, 0), min(cy_ + 20, h), max(cx_ - 20, 0), min(cx_ + 20, w)
        d_person = float(np.median(disp[y0:y1, x0:x1])) + 1e-6
        s = self.stride
        ys, xs = np.mgrid[s // 2:h:s, s // 2:w:s]
        d = disp[ys, xs]
        Z = np.clip(zp * d_person / np.maximum(d, 0.12 * d_person), 0.3, 5.0)
        fx = HFOV_FX * w
        X = (xs - w / 2) / fx * Z
        Y = (ys - h / 2) / fx * Z
        pts = np.stack([CAM_X + Z, -X, CAM_Z - Y], axis=-1).reshape(-1, 3)
        rgb = frame_bgr[ys, xs][..., ::-1].reshape(-1, 3) / 255.0
        return pts, rgb, zp

    def anchor(self, kp, kpw, w, h, zp):
        """Where to put the MediaPipe skeleton so its nose sits on the cloud's nose: returns (x0, y_off, z0) for to_sim."""
        fx = HFOV_FX * w
        nx, ny = kp[0, 0] * w, kp[0, 1] * h
        Xn, Yn = (nx - w / 2) / fx * zp, (ny - h / 2) / fx * zp
        x0 = CAM_X + zp
        z0 = (CAM_Z - Yn) + kpw[0, 1]  # nose world y is negative (above hips): hips end up below the nose
        y_off = -Xn + kpw[0, 0]
        return x0, y_off, z0
