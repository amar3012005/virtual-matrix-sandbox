"""One-shot check, no viewer: grab webcam frames, run pose + depth, print cloud stats, save top/side/camera views as PNG."""
import os, sys, time, numpy as np, cv2
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from perception import Perception
from depth_cloud import DepthCloud
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
p = Perception("models/pose_landmarker_lite.task"); dc = DepthCloud()
for _ in range(15): r = p.read()           # let exposure settle
t0 = time.time(); n = 5
for _ in range(n):
    r = p.read(); pts, rgb, zp = dc.compute(r["frame"], r["kp"])
ms = (time.time() - t0) / n * 1000
print("person visible:", r["kp"] is not None, "| person distance %.2f m" % zp, "| cloud points", len(pts), "| %.0f ms per cloud (pose+depth)" % ms)
print("cloud x (forward) range %.2f..%.2f m, y %.2f..%.2f, z %.2f..%.2f" % (pts[:,0].min(), pts[:,0].max(), pts[:,1].min(), pts[:,1].max(), pts[:,2].min(), pts[:,2].max()))
cv2.imwrite(os.path.join(OUT, "cam.png"), r["frame"])
def view(ax_a, ax_b, name, sa, sb):
    img = np.zeros((480, 640, 3), np.uint8)
    u = ((pts[:, ax_a] - pts[:, ax_a].min()) * 120 + 20).astype(int); v = (460 - (pts[:, ax_b] - pts[:, ax_b].min()) * 120).astype(int)
    ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    img[v[ok], u[ok]] = (rgb[ok][:, ::-1] * 255).astype(np.uint8)
    for i in range(3): img = cv2.dilate(img, np.ones((3, 3), np.uint8))
    cv2.putText(img, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); cv2.imwrite(os.path.join(OUT, name + ".png"), img)
view(0, 2, "side_forward_vs_height", 0, 2)   # x forward (horizontal) vs z height
view(1, 0, "top_lateral_vs_forward", 1, 0)
p.close()
