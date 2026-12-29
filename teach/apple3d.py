"""Apple Vision 3D body pose (VNDetectHumanBodyPose3DRequest, macOS 14+) from Python via pyobjc. Joint positions in metres, root(hip)-relative, camera-relative axes."""
import numpy as np, Vision, Quartz
JOINTS = ["root", "spine", "center_shoulder", "center_head", "top_head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


def cgimage(bgr):
    rgb = np.ascontiguousarray(bgr[:, :, ::-1]); h, w = rgb.shape[:2]
    prov = Quartz.CGDataProviderCreateWithData(None, rgb.tobytes(), rgb.nbytes, None)
    return Quartz.CGImageCreate(w, h, 8, 24, w * 3, Quartz.CGColorSpaceCreateDeviceRGB(), Quartz.kCGBitmapByteOrderDefault, prov, None, False, Quartz.kCGRenderingIntentDefault)


class Apple3D:
    def __init__(self): self.req = Vision.VNDetectHumanBodyPose3DRequest.alloc().initWithCompletionHandler_(None)   # one request object across frames (stateful)

    def __call__(self, bgr):
        h = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cgimage(bgr), None)
        ok, err = h.performRequests_error_([self.req], None)
        res = self.req.results()
        if not ok or not res: return None
        obs = res[0]; out = {}
        for name in obs.availableJointNames():
            p, e = obs.recognizedPointForJointName_error_(name, None)
            if p is None: continue
            M = p.position()[0]; out[str(name).replace("human_", "").replace("_3D", "")] = np.array(M[3][:3], float)   # translation row of the (column-major) simd matrix: root-relative metres
        return obs, out
