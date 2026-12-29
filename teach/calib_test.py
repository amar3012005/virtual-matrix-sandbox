"""Synthetic test of teach/calibrate_rig.py: a checkerboard image is warped into known cameras (homography from known K,R,t), then intrinsics and the rig extrinsics are recovered."""
import os, json, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
from teach import calibrate_rig as CR
OUT = "/private/tmp/claude-501/s/181924356694/scratchpad/calib"; os.makedirs(OUT, exist_ok=True)
COLS, ROWS, SQ = 9, 6, 0.10; PXM = 600                                   # inner corners, square size m, board image pixels per metre
sq_px = int(SQ * PXM); board = np.zeros(((ROWS + 1) * sq_px, (COLS + 1) * sq_px), np.uint8)
for r in range(ROWS + 1):
    for c in range(COLS + 1):
        if (r + c) % 2 == 0: board[r * sq_px:(r + 1) * sq_px, c * sq_px:(c + 1) * sq_px] = 255
board = cv2.copyMakeBorder(board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255); bw = board.shape[1]; bh = board.shape[0]
K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]]); W, H = 1280, 720
def render(R, t):
    # board pixel (u,v) -> board metres (x,y) with corner (0,0) at the first inner corner: x=(u-60-sq_px)/PXM
    S = np.array([[1 / PXM, 0, -(60 + sq_px) / PXM], [0, 1 / PXM, -(60 + sq_px) / PXM], [0, 0, 1]]); Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    return cv2.warpPerspective(board, Hm, (W, H), borderValue=200)
rng = np.random.default_rng(0)
# 1) intrinsics from 14 random tilted views
imgs = []
for _ in range(14):
    R = Rot.from_euler("xyz", rng.uniform(-35, 35, 3), degrees=True).as_matrix(); t = np.array([-0.4 + rng.uniform(-0.1, 0.1), -0.25 + rng.uniform(-0.1, 0.1), 1.6 + rng.uniform(-0.3, 0.5)]); imgs.append(cv2.cvtColor(render(R, t), cv2.COLOR_GRAY2BGR))
paths = []
for i, im in enumerate(imgs): p = f"{OUT}/int_{i}.png"; cv2.imwrite(p, im); paths.append(p)
r = CR.intrinsics(COLS, ROWS, SQ, paths); json.dump(r, open(f"{OUT}/cam.json", "w")); Kh = np.array(r["K"]); print("true f=900 cx=640 cy=360 | recovered f=%.1f,%.1f cx=%.1f cy=%.1f" % (Kh[0, 0], Kh[1, 1], Kh[0, 2], Kh[1, 2]))
# 2) three cameras around a floor board: known extrinsics, recover them
truth = []; items = []
for i, az in enumerate((0, 100, 220)):
    Rcw = Rot.from_euler("z", az, degrees=True).as_matrix(); cam_pos = Rcw @ np.array([2.4, 0.0, 1.6]) + np.array([0.4, 0.25, 0]); fwd = (np.array([0.4, 0.25, 0.0]) - cam_pos); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right); down = np.cross(fwd, right); Rwc = np.stack([right, down, fwd]); t = -Rwc @ cam_pos; truth.append((Rwc, t, cam_pos))
    p = f"{OUT}/rig_{i}.png"; cv2.imwrite(p, cv2.cvtColor(render(Rwc, t), cv2.COLOR_GRAY2BGR)); items.append(f"{OUT}/cam.json:{p}")
CR.rig(COLS, ROWS, SQ, f"{OUT}/rig.json", items); res = json.load(open(f"{OUT}/rig.json"))
pe = [-np.array(c["R"]).T @ np.array(c["t"]) for c in res["cams"]]; Re = [np.array(c["R"]) for c in res["cams"]]
print("all cameras above the floor (z>0):", all(p[2] > 0 for p in pe), "| up =", res["up"])
for i in range(1, 3):    # frame-independent: relative rotation and camera-to-camera distance versus the truth
    dRt = truth[i][0] @ truth[0][0].T; dRe = Re[i] @ Re[0].T; err = np.degrees(np.arccos(np.clip((np.trace(dRe @ dRt.T) - 1) / 2, -1, 1)))
    print("cam %d vs cam 0: relative rotation error %.2f deg, baseline error %.1f mm" % (i, err, 1000 * abs(np.linalg.norm(pe[i] - pe[0]) - np.linalg.norm(truth[i][2] - truth[0][2]))))
