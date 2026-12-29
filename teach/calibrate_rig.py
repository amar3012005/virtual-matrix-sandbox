"""Calibrate a small multi-camera rig with a printed checkerboard (OpenCV), producing the json teach/multicam.py reads.
 1. Intrinsics, per camera:   calibrate_rig.py intrinsics BOARD_COLS BOARD_ROWS SQUARE_M  IMAGE_OR_VIDEO [...]   -> prints/saves K and distortion (20+ views of the board, tilted, filling the frame)
 2. Extrinsics, whole rig:    calibrate_rig.py rig BOARD_COLS BOARD_ROWS SQUARE_M OUT.json  cam1.json:image1.jpg cam2.json:image2.jpg ...
    one frame from every camera taken at the same moment (or with a static board) showing the SAME board lying FLAT ON THE FLOOR; the board frame becomes the world
    (x,y on the floor, z up -> 'up' written to the json, metres).  BOARD_COLS x BOARD_ROWS = inner corners.
Images are undistorted points-only (the 2D keypoints are undistorted with K, dist before triangulation if you add dist to the json; this tool stores it)."""
import sys, json, glob
import numpy as np, cv2


def corners(img, cols, rows):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ok, c = cv2.findChessboardCorners(g, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None
    return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))


def board_points(cols, rows, sq):
    p = np.zeros((cols * rows, 3), np.float32); p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq; return p


def frames_of(paths, step=10):
    for p in paths:
        if p.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            cap = cv2.VideoCapture(p); i = 0
            while True:
                ok, f = cap.read()
                if not ok: break
                if i % step == 0: yield f
                i += 1
        else: yield cv2.imread(p)


def intrinsics(cols, rows, sq, paths):
    obj, img, size = [], [], None; bp = board_points(cols, rows, sq)
    for f in frames_of(paths):
        c = corners(f, cols, rows)
        if c is None: continue
        size = f.shape[1::-1]; obj.append(bp); img.append(c)
    assert len(obj) >= 8, "need >= 8 views with the board detected, got %d" % len(obj)
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None); print("intrinsics from %d views, RMS reprojection %.2f px" % (len(obj), rms)); return dict(K=K.tolist(), dist=dist.ravel().tolist(), size=list(size), rms=float(rms))


def rig(cols, rows, sq, out, items):
    bp = board_points(cols, rows, sq); cams = []
    for it in items:
        cj, ip = it.split(":"); intr = json.load(open(cj)); K = np.array(intr["K"]); dist = np.array(intr.get("dist", [0] * 5)); f = cv2.imread(ip); c = corners(f, cols, rows)
        assert c is not None, "board not found in " + ip
        ok, rv, tv = cv2.solvePnP(bp, c, K, dist); Rm = cv2.Rodrigues(rv)[0]; proj = cv2.projectPoints(bp, rv, tv, K, dist)[0].reshape(-1, 2); err = float(np.mean(np.linalg.norm(proj - c.reshape(-1, 2), axis=1)))
        cams.append(dict(K=K.tolist(), R=Rm.tolist(), t=tv.ravel().tolist(), dist=dist.tolist(), name=ip, board_reproj_px=err)); print("%s: board pose reprojection %.2f px" % (ip, err))
    pos = np.array([-np.array(c["R"]).T @ np.array(c["t"]) for c in cams])
    if pos[:, 2].mean() < 0:    # the board frame's z pointed INTO the floor (depends on corner ordering): flip y,z so world z is up and every camera is above the floor
        D = np.diag([1.0, -1.0, -1.0])
        for c in cams: c["R"] = (np.array(c["R"]) @ D).tolist()
        print("board z pointed into the floor: flipped the world frame (y,z) so z is up")
    json.dump(dict(cams=cams, up=[0, 0, 1]), open(out, "w"), indent=1); print("wrote", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "intrinsics":
        r = intrinsics(int(a[1]), int(a[2]), float(a[3]), a[4:]); json.dump(r, open("intrinsics.json", "w"), indent=1); print("wrote intrinsics.json")
    elif a[0] == "rig": rig(int(a[1]), int(a[2]), float(a[3]), a[4], a[5:])
