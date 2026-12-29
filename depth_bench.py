import sys, time, numpy as np, torch, cv2
sys.path.insert(0, "third_party/Depth-Anything-V2")
from depth_anything_v2.dpt import DepthAnythingV2
m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
m.load_state_dict(torch.load("models/depth_anything_v2_vits.pth", map_location="cpu", weights_only=True))
img = cv2.imread("/private/tmp/claude-501/s/181924356694/scratchpad/screen.png")[200:1000, 800:1800]
img = cv2.resize(img, (640, 480))
for dev in ("mps", "cpu"):
    if dev == "mps" and not torch.backends.mps.is_available(): continue
    mm = m.to(dev).eval()
    for size in (252, 364):
        with torch.no_grad():
            mm.infer_image(img, size) if dev == "cpu" else None
            t = time.time(); n = 6
            for _ in range(n):
                d = mm.infer_image(img, size)
            print(dev, size, "%.0f ms/frame" % ((time.time() - t) / n * 1000), d.shape, d.min().round(2), d.max().round(2))
