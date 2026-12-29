"""Pick the ball up: see it (geometry), straddle it from above (thumb near side, fingers far side),
close only part of the way, lift, verify by finger torque, retry if lost."""
import os, sys, traceback, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import BallTracker
from motion import Robot, orient, WAIST, ARM, STAND
warnings.filterwarnings("ignore")

PITCH, ROLL = 45.0, 90.0          # fingers 45 deg down, palm facing down and back
DX, DIN, DZ = 0.006, 0.003, 0.012   # hand centre relative to the ball centre (forward, inward, up)
PRE, CLOSE = 0.30, 0.72           # pre-shape and final closure; a full fist (1.0) squeezes the ball out sideways
LIFT = 0.17
YAW_FROM, YAW_GAIN, YAW_MAX = 0.18, 200.0, 25.0   # m, deg per m, deg
REGRASP, SHARE = 4, 0.3
SLIP = 0.022                      # sideways offset from which the ball always pops out
VERB = False
MAX_STEP = 2990
HELD_TQ = 0.15                    # an empty closed hand reads < 0.08 Nm


def log(*a):
    print(*a, flush=True)


class Lost(Exception):
    pass


def see(r, T, tries=12):
    """Fresh geometric fix on a ball that is not moving."""
    prev = None
    for _ in range(tries):
        r.observe()
        if T.acquire(r.obs):
            if prev is not None and np.linalg.norm(T.c - prev) < 0.012:
                return True
            prev = T.c.copy()
        else:
            prev = None
        r.send(r.cmd, r.hand[r.i], 10)
    return False


def up_pose(r, T):
    f, p = orient(r.side, 20)
    pos = np.array([0.22, r.s * 0.27, T.table["z"] + 0.18])
    return lambda _: (pos, f, p)


def grasp(r, T):
    # a ball near the middle is reached with the hand turned inward, which also keeps it in view
    yaw = float(np.clip(YAW_GAIN * (YAW_FROM - abs(T.c[1])), 0, YAW_MAX))
    s = r.s; f, p = orient(r.side, PITCH, yaw, ROLL)
    c, n = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    head, inw = np.array([c, -s * n, 0]), np.array([-n, -s * c, 0])   # finger heading and inward side
    last = [None]; din = [DIN]

    def at(up):
        def t(rr):
            if last[0] != rr.obs["rgb_png"]:
                T.update(rr.obs); last[0] = rr.obs["rgb_png"]
            return T.c + DX * head + din[0] * inw + np.array([0, 0, DZ + up]), f, p
        return t
    r.servo(up_pose(r, T), 1.2, hand=0, max_extra=0)
    r.servo(at(.11), 1.4, waist=at(0), tol=(.02, 8), max_extra=1.5)
    e = r.servo(at(.10), .4, tol=(.007, 4), settle=2, max_extra=1.6, hand=PRE); log("  yaw %.0f above" % yaw, r.step, e, "ball", T.c.round(3), T.n)
    if e[0] > 0.05:
        raise Lost("cannot reach above the ball: %.3f" % e[0])
    r.servo(at(.01), 1.0, max_extra=0, gain=.3)
    for g in range(REGRASP + 1):
        e = r.servo(at(0), .4, hand=PRE, tol=(.009, 5, .003), settle=1, max_extra=3, gain=.2, verbose=VERB)
        log("  around", r.step, "err %.4f %.1f" % e, "ball", T.c.round(3), "vis %.2f" % T.frac, r.obs["rgb_png"][-9:])
        slip = False
        off = float((r.pos - at(0)(r)[0]) @ inw)
        stuck = abs(off) > .007 and g < REGRASP       # hand pushing the ball along: do not close on it
        for k in range(0 if stuck else 10):
            r.send(r.cmd, min(CLOSE, PRE + (k + 1) * (CLOSE - PRE) / 5), 5); r.observe(); T.update(r.obs)
            L = r.pos - T.c
            if k in (0, 2, 4, 9):
                log("  c%d in %.0f up %.0f vis %.0f" % (k, 1000 * L @ inw, 1000 * L[2], 100 * T.frac), r.ft.round(2))
            if T.frac > 0.3 and abs(L @ inw) > SLIP and k > 2:
                slip = True; break
        # both fingers must share the load against the thumb, or the ball creeps out past the idle one
        idx, mid = abs(r.ft[3:5]).sum(), abs(r.ft[5:7]).sum(); share = min(idx, mid) / max(idx, mid, 1e-3)
        if not stuck and not slip and (share > SHARE or g == REGRASP):
            break
        if not stuck:
            din[0] += -.002 if mid > idx else .002  # towards the finger that did the work
        log("  regrasp: share %.2f slip %s stuck %s off %.3f new offset %.3f" % (share, slip, stuck, off, din[0]))
        for h in np.linspace(r.hand[r.i], PRE - .05, 6):     # open slowly or the fingers fling the ball
            r.send(r.cmd, float(h), 10); r.observe(); T.update(r.obs)
        r.servo(at(.10), 1.0, hand=0, max_extra=.6, tol=(.01, 5))
        if not T.reacquire(r):
            raise Lost("ball left the hand while closing")
        r.servo(at(.10), .4, hand=PRE, tol=(.007, 4), settle=2, max_extra=1.2)
        r.servo(at(.01), 1.0, max_extra=0, gain=.3)
    if slip:
        raise Lost("ball sliding out sideways")
    hold = r.pos.copy(); up = lambda rr: (hold + [0, 0, LIFT], f, p)
    r.servo(up, 1.2, max_extra=.2)
    if not held(r):
        raise Lost("ball lost while lifting")
    return up


def held(r):
    return abs(r.ft).max() > HELD_TQ


def pick(ctx):
    T = BallTracker(); r = Robot(ctx, "right"); n = 0
    while r.step < MAX_STEP - 350:
        if not see(r, T):
            log("ball not found on the table"); 
            if n: return {"ok": False, "why": "ball no longer on the table", "step": r.step}
            r.send(r.cmd, 0, 25); n += 1; continue
        side = "left" if T.c[1] > 0 else "right"
        if side != r.side or r.want is None:
            r = Robot(ctx, side); r.observe()
        n += 1; log("attempt", n, side, "step", r.step, "ball", T.c.round(3), "r %.4f" % T.r, "table z %.3f x %.3f" % (T.table["z"], T.table["x_near"]))
        try:
            up = grasp(r, T)
            t0 = r.step
            while r.step < min(t0 + 450, MAX_STEP):
                r.servo(up, .4, max_extra=0, gain=.15)
                if not held(r):
                    raise Lost("ball lost while holding")
            log("held", r.step, r.ft.round(2))
            return {"ok": True, "attempts": n, "step": r.step}
        except Lost as e:
            log("  lost:", e, "step", r.step, r.obs["rgb_png"][-9:])
        # retreat: open, go back in front of the shoulder, stand, look again
        r.servo(up_pose(r, T), 1.0, hand=0, waist=np.zeros(3), max_extra=0)
        r.send(STAND.copy(), 0, 50); r.want = None; r.corr[:] = 0
    return {"ok": False, "why": "out of time", "step": r.step}


def main(ctx):
    try:
        out = pick(ctx)
    except Exception:
        out = {"ok": False, "why": traceback.format_exc()}
    log(out)
    return out
