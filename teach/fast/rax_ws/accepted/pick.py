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
TILT_GAIN, TILT_MAX, TILT_STEP = 90.0, 58.0, 18.0      # deg of hand roll against sideways creep, deg per 0.2 s
# load on the outer finger joints (Nm) that belongs to a squeeze q: LOAD_0 + LOAD_SLOPE * (q - CLOSE)
LOAD_0, LOAD_SLOPE, GRIP_GAIN = 0.43, 3.6, 0.8       # (seated balls measure about 0.40 + 3.3 * ...)
GRIP_FEEL, GRIP_MAX, BURST = 0.86, 1.0, 200.0      # top of the range that can be felt; burst squeeze, ticks per Nm of excess load
YAW_FROM, YAW_GAIN, YAW_MAX = 0.18, 200.0, 25.0   # m, deg per m, deg
HOVER, REALIGN = 0.012, 3
DOWN = .10                        # m/s, coming down over the ball
VERB = True
RECENTRE, OFF_GAIN, OFF_OK = 0, .019, .003      # closing again, m per unit of load imbalance between the fingers, m
IN_PALM = 0.96                    # thumb torques at the closing squeeze, Nm: below this the ball already sits in the palm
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
    def descend():
        """Come down only while the hand is over the ball: fingers that arrive to one side knock it away.
        The lower the hand, the closer it must be; far off, it waits, and rises a little."""
        self = dict(h=.10, e=None, step=r.step)
        def t(rr):
            pos, f1, p1 = at(0)(rr); dt = (rr.step - self["step"]) / 50; self["step"] = rr.step
            low = pos[2] + self["h"] - rr.pos[2]; d = (rr.pos - pos)[:2]; self["e"] = d if self["e"] is None else self["e"] + min(1, dt * 3) * (d - self["e"])
            side, fwd = abs(self["e"] @ inw[:2]), abs(self["e"] @ head[:2]); h = self["h"]
            off = max(side / (.004 + .10 * h), fwd / (.007 + .10 * h), low / .010)      # 1 = at the edge of the funnel; a hand that sags waits too
            self["h"] = float(np.clip(h - DOWN * dt * np.clip(3 * (1 - off), -.5, 1), HOVER + .01, .11)); self["off"] = off
            return pos + [0, 0, self["h"]], f1, p1
        r.servo(t, .2, gain=.3, max_extra=3.5, ticks=5, verbose=VERB, until=lambda q: self["h"] < HOVER + .0101)
        log("  came down", r.step, "height %.3f off %.2f" % (self["h"], self["off"]))
    # the hands start below the table top, fingertips close to its edge: a hand that rises or swings
    # forward there catches the edge and pushes the robot away. Swing both arms back, then fold the
    # working arm upwards behind the edge, and only then reach out over the table.
    r.send(r.tucked(False), 0, 25); r.send(r.tucked(True), 0, 40); r.want = None; r.observe()
    log("  folded: hand", r.pos.round(3), "fingers", r.fingers.round(2), "error", (r.cmd - r.q)[r.active].round(2))
    r.servo(at(.11), 1.4, waist=at(0), tol=(.02, 8), max_extra=1.5, verbose=True)
    e = r.servo(at(.10), .4, tol=(.007, 4), settle=2, max_extra=1.6, hand=PRE); log("  yaw %.0f above" % yaw, r.step, e, "ball", T.c.round(3), T.n)
    if e[0] > 0.05:
        raise Lost("cannot reach above the ball: %.3f" % e[0])
    descend()
    for g in range(REALIGN + 1):
        # align with the thumb tip still clear of the table (it touches at about +13 mm; servoing in
        # contact makes the body twist and the hand slide 1-3 cm off the ball), then drop and close
        e = r.servo(at(HOVER), .4, hand=PRE, tol=(.009, 5, .003), settle=1, max_extra=2, gain=.2, verbose=VERB)
        off = float((r.pos - at(HOVER)(r)[0]) @ inw)
        log("  aligned", r.step, "err %.4f %.1f sideways %.4f" % (*e, off), "ball", T.c.round(3), "vis %.2f" % T.frac, r.obs["rgb_png"][-9:])
        if abs(off) < .006 or g == REALIGN:
            break
        r.servo(at(.10), .8, max_extra=1.0, tol=(.007, 4), settle=2)
        descend()
    for g in range(RECENTRE + 1):
        # must really be down before closing: fingers closing on the upper half squeeze the ball out
        r.servo(at(0), .2, max_extra=.8, gain=.2, ticks=5, tol=(0, 0), stop=lambda q: q.pos[2] - (T.c[2] + DZ if g == 0 else floor) < .006)
        feel = []
        for k in range(10):
            r.send(r.cmd, min(CLOSE, PRE + (k + 1) * (CLOSE - PRE) / 5), 5); r.observe(); T.update(r.obs); feel.append(r.ft)
            L = r.pos - T.c
            if k in (0, 2, 4, 9):
                log("  c%d in %.0f up %.0f vis %.0f" % (k, 1000 * L @ inw, 1000 * L[2], 100 * T.frac), r.ft.round(2))
        # the two fingers share the load only if the ball sits midway between them; off centre, every
        # squeeze pushes it further out sideways. Measure the offset by feel; open, shift and close again.
        m = abs(np.mean(feel[-4:], 0)); a, b = m[3:5].sum(), m[5:7].sum()      # index (inner side), middle
        off = OFF_GAIN * (a - b) / (a + b + .1)
        log("  ball off centre by feel: %.1f mm towards the %s finger" % (1000 * abs(off), "index" if off > 0 else "middle"), r.step, "thumb %.2f" % (m[1] + m[2]))
        # a light ball has already slipped up into the palm (the thumb relaxes): leave it there
        if abs(off) < OFF_OK or g == RECENTRE or a + b < .2 or m[1] + m[2] < IN_PALM:
            break
        # shift from where the hand really is, not from where it was sent: it drifts while closing
        spot = r.pos + np.clip(off, -.01, .01) * inw; floor = spot[2]
        r.send(r.cmd, PRE, 10)
        r.servo(lambda rr: (spot + [0, 0, HOVER], f, p), .4, max_extra=.6, gain=.2, tol=(.009, 5, .002))
        at = lambda up, spot=spot: (lambda rr: (spot + [0, 0, up], f, p))
    hold = r.pos.copy()
    # Lift in short steps; from the first one on, the squeeze and the roll of the hand follow what the
    # fingers feel (see level), without deciding which ball it is.
    grip, roll, burst = [CLOSE], [ROLL], [-999, 0]

    def level(rr):
        """One step of the holding reflex, called every 10 ticks.
        Squeeze: a ball hanging in the fingertips loads the outer finger joints, one drawn up against the
        palm does not. Squeeze harder the more they carry, and ease again once the ball is seated, because
        more squeeze than needed pushes it out sideways. The squeeze itself loads the joints too, so the
        load is compared with a line that lies above that of a seated ball at every squeeze. Above GRIP_FEEL
        seated and hanging feel the same: go there only in short bursts, then ease and feel again.
        Roll: the ball creeps towards the finger that carries more; raise that side so its weight brings it back."""
        load = abs(rr.ft[[2, 4, 6]]).sum(); q = grip[0]
        excess = load - LOAD_0 - LOAD_SLOPE * (q - CLOSE); t = rr.step - burst[0]
        if t < burst[1]:
            pass
        elif q > GRIP_FEEL:
            grip[0] = GRIP_FEEL
        elif t > burst[1] + 10:           # the fingers have settled after a burst
            if q == GRIP_FEEL and excess > 0:
                grip[0] = GRIP_MAX; burst[:] = [rr.step, float(np.clip(BURST * excess, 10, 60))]     # longer the more still hangs
                log("  still hanging in the fingertips: load %.2f, burst of %.0f ticks at" % (load, burst[1]), rr.step)
            else:
                grip[0] = float(np.clip(q + GRIP_GAIN * excess, CLOSE, GRIP_FEEL))
        a, b = abs(rr.ft[3:5]).sum(), abs(rr.ft[5:7]).sum()      # index, middle
        want = ROLL + np.clip(TILT_GAIN * (b - a) / (a + b + .1), -TILT_MAX, TILT_MAX)
        roll[0] += np.clip(want - roll[0], -TILT_STEP, TILT_STEP)
        return load

    def up(rr, h=LIFT):
        return (hold + [0, 0, h], *orient(rr.side, PITCH, yaw, roll[0]))
    for k in range(LIFT_STEPS):
        r.servo(lambda rr, h=LIFT * (k + 1) / LIFT_STEPS: up(rr, h), .2, max_extra=0, hand=grip[0])
        load = level(r)
        log("  lift %d load %.2f grip %.2f roll %.0f" % (k, load, grip[0], roll[0]), r.ft.round(2))
    r.servo(up, .2, max_extra=.2, hand=grip[0])
    if not held(r):
        raise Lost("ball lost while lifting")
    return up, grip, level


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
                r.servo(up, .2, max_extra=0, gain=.15, hand=grip[0]); level(r)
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
