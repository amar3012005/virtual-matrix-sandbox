"""Set down on the upper shelf: climb, look with the palm still turned up, then upright and down in one go, look, open, hand to the side.
RULE: no hovering with the part upright.  Upright the bracket turned over in my hand after 2 to 7 s (attempts 9 to 13) and the gear slid 5 cm in 10 s (attempt 6); with the palm turned up nothing ever moved."""
import math, numpy as np, see, grasp, putdown as pd
TOP = 1.12; YAW = pd.RIGHT + .3; LEFT_OF_FINGERS = np.array([.955, .296])      # room direction to the left of my fingers at this heading: there the foot goes when I turn the palm up
HANG = {"filter": .095, "piston": .106, "gear": .130, "shock": .124, "bracket": .060}      # foot under my hand, upright (all measured but the filter)
REL = {"filter": (.015, -.035), "piston": (.025, -.031), "gear": (.026, -.032), "shock": (.008, -.035), "bracket": (.011, -.061)}      # hand minus foot, upright, x and y (all measured but the filter)
CLEAR = .080                                                            # after every move my hand is 2 to 4 cm too far in the direction it came from (measured, attempt 11)


def middle(q, name, near):
    """middle of the foot from its lowest visible band"""
    R = see.RADIUS[name]; c = pd.circle(q, R, near) if name != "bracket" else None
    if c is not None: return np.array(c), "circle"
    return np.array([.5 * sum(np.percentile(q[:, 0], [4, 96])), np.percentile(q[:, 1], 95) - R]), "edges"


def connected(q, top):
    """only what hangs together downwards from my hand: a few dark pixels of the inner rim, 7 cm lower, once counted as the foot (attempt 8)"""
    foot = None; gap = 0; z = top
    while z > TOP:
        n = int(((q[:, 2] <= z) & (q[:, 2] > z - .008)).sum()) if len(q) else 0
        if n >= 12: foot = z - .008; gap = 0
        elif foot is not None:
            gap += 1
            if gap >= 2: break
        z -= .008
    return q[q[:, 2] > foot] if foot is not None else q[:0]


def look(bot, name, slot, tag):
    """one photo: dict(hand, foot z, part xy, frame xy)"""
    m = bot.sense(); hand = np.array(m["hand"]); s = bot.capture("front", "%s_%s" % (tag, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2); cx = see.COLS[slot % 3]; nominal = np.array([cx, -1.805]); r = dict(hand=hand, tilt=math.radians(m["palm_tilt_deg"]), z=None, part=None, frame=nominal, how="")
    if not len(P): return r
    t = see.trays(bot, s).get(slot)
    if t is not None and min(t[3]) > .11 and np.hypot(*(np.array(t[:2]) - nominal)) < .04: r["frame"] = .5 * (np.array(t[:2]) + nominal)      # one photo is up to 2 cm off, the frames stand at the section centres
    yellow = (C[:, 0] > .8) & (C[:, 1] > .7) & (C[:, 2] < .85 * C[:, 0]) & (np.abs(P[:, 2] - TOP) < .025)      # lit rim and lit shelf, not the white bracket
    k = ~pd.orange(C) & ~pd.wood_like(C) & ~yellow & (P[:, 2] > TOP + .017) & (P[:, 2] < hand[2] - .030) & (np.abs(P[:, 0] - hand[0]) < .11) & (np.abs(P[:, 1] - hand[1]) < .10); q = connected(P[k], hand[2] - .030)
    if len(q) < 40: return r
    z = float(np.percentile(q[:, 2], 1.5)); low = q[q[:, 2] < TOP + .028] if z < TOP + .024 else q[(q[:, 2] > z + .003) & (q[:, 2] < z + .022)]      # standing I see only the piece above the rim; the wheel of the gear begins at 26 mm
    if len(low) < 40: low = q[q[:, 2] < z + .04]
    r["z"] = z; r["part"], r["how"] = middle(low, name, hand)
    bot.note("%s: hand %s, tilt %.0f, foot %s at z %.3f by %s (%d), frame %s" % (tag, np.round(hand, 3).tolist(), m["palm_tilt_deg"], np.round(r["part"], 3).tolist(), z, r["how"], len(low), np.round(r["frame"], 3).tolist())); return r


def upright(name, v):
    """hand minus foot (x, y) and hanging depth once the palm is level, from a look with the palm turned up by v['tilt']; half my own measurement, half what I know of the part"""
    rel = np.array(REL[name]); L = HANG[name]
    if v["part"] is None or abs(v["tilt"]) > .9: return rel, L
    seen = v["hand"][:2] - v["part"] + L * math.sin(v["tilt"]) * LEFT_OF_FINGERS; deep = (v["hand"][2] - v["z"]) / math.cos(v["tilt"])
    return rel + .6 * np.clip(seen - rel, -.03, .03), L + .5 * float(np.clip(deep - L, -.02, .03))


def down(bot, goal, contact):
    """upright and down in one go, steering sideways by where my hand really is.  goal: hand x, y; contact: hand height at which the part should stand"""
    cmd = np.array([*goal, contact + .045]); bot.reach(cmd, YAW, 1.0, tol=.015, extra=.35, still=True); seen = []; z = cmd[2]
    m = bot.sense(); h = np.array(m["hand"]); before = np.array(m["finger_loads"])
    for i in range(18):
        cmd[:2] += np.clip(.5 * (goal - h[:2]), -.012, .012); z -= .012; bot.reach([cmd[0], cmd[1], z], YAW, .3, tol=.010, extra=.05, still=True); m = bot.sense(); h = np.array(m["hand"]); seen.append(float(h[2]))
        if sum(m["finger_loads"]) < grasp.HOLDING: return None, h
        if h[2] < contact + .02 and np.abs(np.array(m["finger_loads"]) - before).sum() > .5: return True, h      # my fingers feel the shelf through the part
        if len(seen) > 2 and np.ptp(seen[-3:]) < .007 and h[2] < contact + .02 and z < h[2]: return True, h        # my hand sinks no further
        if z < contact - .055: break
    return False, h


def put(bot, name, slot):
    H = bot.memory["held"]; story = []; f = np.array([see.COLS[slot % 3], -1.805])      # I never walk: 3 cm of walking took 80 s and left me 7 cm worse
    if name != "bracket": bot.grip(1.3, .4)                                # every climb that held a round part had 1.3; at its pick-up squeeze of 1.1 the filter was gone at z 1.06 (attempt 15).  The bracket climbs and stands with its 1.2 (attempt 14)
    if not pd.climb(bot, H["dz"], story, HANG[name]): return False, story + ["lost it while raising my hand"]
    rel, L = np.array(REL[name]), HANG[name]
    for turn in range(3):
        cmd = np.array([*(f + rel), min(TOP + L + CLEAR, 1.35)]); bot.posture(cmd - [0, 0, .04], YAW); bot.reach(cmd, YAW, 1.6, tol=.015, extra=1.2, roll=.6, still=True)
        v = look(bot, name, slot, "above%d" % turn)
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
        f = v["frame"]; rel, L = upright(name, v); goal = f + rel; story.append("upright my hand must be %s mm from the foot, %.0f mm above it" % (np.round(1000 * rel).tolist(), 1000 * L))
        bot.posture([*goal, TOP + L + .03], YAW); touch, h = down(bot, goal, TOP + L)
        if touch is None: return False, story + ["lost it while lowering"]
        v = look(bot, name, slot, "stands%d" % turn); d = v["part"] - f if v["part"] is not None else h[:2] - goal; story.append("%s, hand %s mm from its goal, z %.3f, expected %.3f, part %s mm off" % ("stands" if touch else "no touch", np.round(1000 * (h[:2] - goal)).tolist(), h[2], TOP + L, np.round(1000 * d).tolist()))
        if np.hypot(*d) < .025 or turn == 2: break
        up = min(h[2] + CLEAR, 1.35); bot.reach([h[0], h[1], up], YAW, 1., tol=.02, extra=.3, roll=.6, still=True); f = v["frame"]      # up again with the palm turned up
    for c in (1.1, .95, .8, .65, .5, .35, .2, 0): bot.grip(c, .15)
    bot.grip(0, .4); g = np.array(bot.sense()["hand"])
    for d, t in ((-.018, .6), (-.05, .8), (-.10, .7)): bot.reach(g + [d, .01, 0], YAW, t, tol=.008, extra=.4)
    bot.look("placed_" + name); return True, story
