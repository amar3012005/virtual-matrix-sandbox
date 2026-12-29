"""Pick the ball up: see it (geometry), straddle it from above (thumb near side, fingers far side),
close only part of the way, lift, verify by finger torque, retry if lost."""
import os, sys, traceback, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import BallTracker
import motion
from motion import Robot, orient, WAIST, ARM, STAND
warnings.filterwarnings("ignore")

PITCH, ROLL = 45.0, 90.0          # fingers 45 deg down, palm facing down and back
DX, DIN, DZ = 0.006, 0.002, 0.010   # hand centre relative to the ball centre (forward, inward, up)
PRE, CLOSE = 0.30, 0.72           # pre-shape and final closure; a full fist (1.0) squeezes the ball out sideways
LIFT = 0.17
BACK, RAISE = 0.22, 0.20
LIFT_STEPS = 6
TILT_GAIN, TILT_MAX, TILT_STEP = 60.0, 30.0, 8.0      # deg of hand roll against sideways creep, deg per 0.2 s
LOOSE = 0.98                      # load on the outer joints at the holding squeeze: about 0.8 against the palm, above 1 when not
GRIP_SEAT, SEAT_TICKS, GRIP_HOLD = 1.0, 50, 0.82   # heavy ball: hard squeeze to seat it, then hold
YAW_FROM, YAW_GAIN, YAW_MAX = 0.18, 200.0, 25.0   # m, deg per m, deg
HOVER, REALIGN = 0.012, 3
VERB = False
MAX_STEP = 2990
HELD_TQ = 0.15                    # an empty closed hand reads < 0.08 Nm


def log(*a):
    print(*a, flush=True)


motion.LOG = lambda *a: log(*a)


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
    pos = np.array([BACK, r.s * 0.27, T.table["z"] + RAISE])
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
    # the hands start below the table top, fingertips close to its edge: a hand that rises or swings
    # forward there catches the edge and pushes the robot away. Swing both arms back, then fold the
    # working arm upwards behind the edge, and only then reach out over the table.
    r.send(r.tucked(False), 0, 25); r.send(r.tucked(True), 0, 40); r.want = None; r.observe()
    log("  folded: hand", r.pos.round(3), "fingers", r.fingers.round(2), "error", (r.cmd - r.q)[r.active].round(2))
    r.servo(at(.11), 1.4, waist=at(0), tol=(.02, 8), max_extra=1.5, verbose=True)
    e = r.servo(at(.10), .4, tol=(.007, 4), settle=2, max_extra=1.6, hand=PRE); log("  yaw %.0f above" % yaw, r.step, e, "ball", T.c.round(3), T.n)
    if e[0] > 0.05:
        raise Lost("cannot reach above the ball: %.3f" % e[0])
    r.servo(at(HOVER + .01), .9, max_extra=0, gain=.3)
    for g in range(REALIGN + 1):
        # align with the thumb tip still clear of the table (it touches at about +13 mm; servoing in
        # contact makes the body twist and the hand slide 1-3 cm off the ball), then drop and close
        e = r.servo(at(HOVER), .4, hand=PRE, tol=(.009, 5, .003), settle=1, max_extra=2, gain=.2, verbose=VERB)
        off = float((r.pos - at(HOVER)(r)[0]) @ inw)
        log("  aligned", r.step, "err %.4f %.1f sideways %.4f" % (*e, off), "ball", T.c.round(3), "vis %.2f" % T.frac, r.obs["rgb_png"][-9:])
        if abs(off) < .006 or g == REALIGN:
            break
        r.servo(at(.10), .8, max_extra=1.0, tol=(.007, 4), settle=2)
        r.servo(at(HOVER + .01), .9, max_extra=0, gain=.3)
    # must really be down before closing: fingers closing on the upper half squeeze the ball out
    r.servo(at(0), .2, max_extra=.8, gain=.2, ticks=5, tol=(0, 0), stop=lambda q: q.pos[2] - T.c[2] < DZ + .006)
    for k in range(10):
        r.send(r.cmd, min(CLOSE, PRE + (k + 1) * (CLOSE - PRE) / 5), 5); r.observe(); T.update(r.obs)
        L = r.pos - T.c
        if k in (0, 2, 4, 9):
            log("  c%d in %.0f up %.0f vis %.0f" % (k, 1000 * L @ inw, 1000 * L[2], 100 * T.frac), r.ft.round(2))
    hold = r.pos.copy();     # lift in short steps at the closing squeeze and feel the weight arrive on the fingertip joints.
    # A heavy ball then gets a hard squeeze just long enough to be drawn up against the palm, and a
    # moderate one afterwards: kept up, the hard squeeze pushes it out sideways between the fingers.
    # If it is not against the palm yet, the outer finger joints still carry it at the moderate squeeze:
    # squeeze hard once more, otherwise it creeps out over a few seconds.
    tight, roll, load = [None], [ROLL], [0.0]

    def level(rr):
        """Called every 0.2 s once lifted.  The ball creeps towards the finger that carries more; raise that side so its weight brings it back."""
        a, b = abs(rr.ft[3:5]).sum(), abs(rr.ft[5:7]).sum()      # index, middle
        want = ROLL + (np.clip(TILT_GAIN * (b - a) / (a + b + .1), -TILT_MAX, TILT_MAX) if tight[0] is not None else 0)
        roll[0] += np.clip(want - roll[0], -TILT_STEP, TILT_STEP)
        if tight[0] is None or rr.step - tight[0] < SEAT_TICKS + 25:      # wait until the squeeze has eased
            load[0] = 0.0
        else:
            load[0] = weight(rr) if load[0] == 0 else .6 * load[0] + .4 * weight(rr)
            if load[0] > LOOSE:
                log("  not seated: load %.2f, squeeze again" % load[0], rr.step); tight[0] = rr.step

    def up(rr, h=LIFT):
        return (hold + [0, 0, h], *orient(rr.side, PITCH, yaw, roll[0]))

    def grip(rr):
        if tight[0] is None:
            return CLOSE
        return GRIP_SEAT if rr.step - tight[0] < SEAT_TICKS else GRIP_HOLD
    for k in range(LIFT_STEPS):
        r.servo(lambda rr, h=LIFT * (k + 1) / LIFT_STEPS: up(rr, h), .2, max_extra=0, hand=grip(r))
        w = weight(r)
        if tight[0] is None and w > .35:
            tight[0] = r.step
        level(r)
        log("  lift %d weight %.2f grip %.2f roll %.0f" % (k, w, grip(r), roll[0]), r.ft.round(2))
    r.servo(up, .2, max_extra=.2, hand=grip(r))
    if not held(r):
        raise Lost("ball lost while lifting")
    return up, grip, level


def weight(r):
    """Load on the outer finger joints at the closing squeeze: 0 a light ball, 1 a heavy one."""
    return float((abs(r.ft[[2, 4, 6]]).sum() - .40) / .40)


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
            up, grip, level = grasp(r, T)
            t0 = r.step
            while r.step < min(t0 + 450, MAX_STEP):
                r.servo(up, .2, max_extra=0, gain=.15, hand=grip(r)); level(r)
                if not held(r):
                    raise Lost("ball lost while holding")
            log("held", r.step, r.ft.round(2))
            return {"ok": True, "attempts": n, "step": r.step}
        except Lost as e:
            log("  lost:", e, "step", r.step, r.obs["rgb_png"][-9:])
        # retreat: open, go back in front of the shoulder, stand, look again
        r.servo(up_pose(r, T), 1.0, hand=0, waist=np.zeros(3), max_extra=0)
        r.send(r.tucked(True), 0, 30); r.send(r.tucked(False), 0, 40); r.want = None; r.corr[:] = 0
    return {"ok": False, "why": "out of time", "step": r.step}


def main(ctx):
    try:
        out = pick(ctx)
    except Exception:
        out = {"ok": False, "why": traceback.format_exc()}
    log(out)
    return out
