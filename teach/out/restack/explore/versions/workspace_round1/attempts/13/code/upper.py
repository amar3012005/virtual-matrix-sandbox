"""Set down on the upper shelf: climb, hover high, look, correct sideways, go down once until my hand sinks no further, look, open, hand to the side."""
import numpy as np, see, grasp, putdown as pd
TOP = 1.12; YAW = pd.RIGHT + .3
HANG = {"filter": .095, "piston": .106, "gear": .130, "shock": .125, "bracket": .065}      # how far the foot hangs under my hand when I arrive (all measured but the filter)
DEEPEST = -1.845                                                        # my hand no further into the shelf than this: each time it went deeper with the bracket, the bracket was turned over in the air (attempts 9 to 12)
CLEAR = .080                                                           # after every move my hand is 2 to 4 cm too far in the direction it came from (measured, attempt 11), once 5: with 45 mm of air the foot hit the shelf and the bracket turned over in my hand (attempts 9, 10, 11)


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
    hand = np.array(bot.sense()["hand"]); s = bot.capture("front", "%s_%s" % (tag, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2); cx = see.COLS[slot % 3]; nominal = np.array([cx, -1.805]); r = dict(hand=hand, z=None, part=None, frame=nominal, how="")
    if not len(P): return r
    t = see.trays(bot, s).get(slot)
    if t is not None and min(t[3]) > .11 and np.hypot(*(np.array(t[:2]) - nominal)) < .04: r["frame"] = .5 * (np.array(t[:2]) + nominal)      # one photo is up to 2 cm off, the frames stand at the section centres
    yellow = (C[:, 0] > .8) & (C[:, 1] > .7) & (C[:, 2] < .85 * C[:, 0]) & (np.abs(P[:, 2] - TOP) < .025)      # lit rim and lit shelf, not the white bracket
    k = ~pd.orange(C) & ~pd.wood_like(C) & ~yellow & (P[:, 2] > TOP + .017) & (P[:, 2] < hand[2] - .035) & (np.abs(P[:, 0] - hand[0]) < .09) & (np.abs(P[:, 1] - hand[1]) < .10); q = connected(P[k], hand[2] - .035)
    if len(q) < 40: return r
    z = float(np.percentile(q[:, 2], 1.5)); low = q[q[:, 2] < TOP + .028] if z < TOP + .024 else q[(q[:, 2] > z + .003) & (q[:, 2] < z + .022)]      # standing I see only the piece above the rim; the wheel of the gear begins at 26 mm
    if len(low) < 40: low = q[q[:, 2] < z + .04]
    r["z"] = z; r["part"], r["how"] = middle(low, name, hand)
    bot.note("%s: hand %s, foot %s at z %.3f by %s (%d), frame %s" % (tag, np.round(hand, 3).tolist(), np.round(r["part"], 3).tolist(), z, r["how"], len(low), np.round(r["frame"], 3).tolist())); return r


def lower(bot, cmd, contact):
    """straight down in small steps from the command cmd that holds me over the frame.  contact: hand height at which the part should stand.
    (True, hand) as soon as three steps no longer move my hand and it is about there"""
    z = float(cmd[2]); seen = []; h = np.array(bot.sense()["hand"])
    for i in range(22):
        z -= .010; bot.reach([cmd[0], cmd[1], z], YAW, .35, tol=.012, extra=.1, still=True); h = np.array(bot.sense()["hand"]); seen.append(float(h[2]))
        if grasp.held(bot) < grasp.HOLDING: return None, h
        if len(seen) > 3 and np.ptp(seen[-4:]) < .008 and h[2] < contact + .025 and z < h[2] + .005: return True, h
        if z < contact - .055: break
    return False, h


def put(bot, name, slot):
    H = bot.memory["held"]; story = []; dz = max(HANG[name], H["dz"] + .010); f = np.array([see.COLS[slot % 3], -1.805])      # I never walk: 3 cm of walking took 80 s and left me 7 cm worse
    if not pd.climb(bot, H["dz"], story, dz): return False, story + ["lost it while raising my hand"]
    rel = np.array([.01, -.06]) if name == "bracket" else np.array([.025, -.03]); cmd = np.array([*(f + rel), min(TOP + dz + CLEAR, 1.35)]); cmd[1] = max(cmd[1], DEEPEST)
    bot.posture(cmd - [0, 0, .04], YAW); bot.reach(cmd + [0, .02, .01], YAW, 1.6, tol=.02, extra=1., roll=.6, still=True); bot.reach(cmd, YAW, 1.2, tol=.012, extra=1., still=True)
    for turn in range(2):
        off = 1.; contact = TOP + dz
        for k in range(4):
            v = look(bot, name, slot, "hover%d%d" % (turn, k))
            if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
            if v["part"] is None: cmd[2] = min(cmd[2] + .02, 1.36)
            else:
                d = v["frame"] - v["part"]; d[1] = max(d[1], min(0., DEEPEST - v["hand"][1])); off = float(np.hypot(*d)); contact = float(v["hand"][2] - v["z"] + TOP)
                if off < .015: break
                cmd[:2] += np.clip(.8 * d, -.06, .06); cmd[2] = min(max(cmd[2] + (TOP + CLEAR - .02 - v["z"] if v["z"] < TOP + .05 else 0.), TOP + .10), 1.36)
            if k < 3: bot.reach(cmd, YAW, 1.3, tol=.010, extra=.9, still=True)
        story.append("hover: part %.0f mm off, hangs %.0f mm" % (1000 * off, 1000 * (contact - TOP))); touch, h = lower(bot, cmd, contact)
        if touch is None: return False, story + ["lost it while lowering"]
        v = look(bot, name, slot, "stands%d" % turn); d = v["part"] - v["frame"] if v["part"] is not None else np.zeros(2); story.append("%s, hand z %.3f, expected %.3f, part %s mm off" % ("stands" if touch else "no touch", h[2], contact, np.round(1000 * d).tolist()))
        d[1] = min(d[1], max(0., v["hand"][1] - DEEPEST))
        if np.hypot(*d) < .024 or turn: break
        cmd[:2] -= np.clip(d, -.06, .06); cmd[2] = min(contact + CLEAR, 1.35); dz = contact - TOP; bot.reach([h[0], h[1], cmd[2]], YAW, 1.2, tol=.02, extra=.5, still=True); bot.reach(cmd, YAW, 1.2, tol=.012, extra=.9, still=True)      # up again, shifted by what I see
    for c in (1.1, .95, .8, .65, .5, .35, .2, 0): bot.grip(c, .15)
    bot.grip(0, .4); g = np.array(bot.sense()["hand"])
    for d, t in ((-.018, .6), (-.05, .8), (-.10, .7)): bot.reach(g + [d, .01, 0], YAW, t, tol=.008, extra=.4)
    bot.look("placed_" + name); return True, story
