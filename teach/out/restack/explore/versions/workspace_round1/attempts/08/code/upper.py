"""Set down on the upper shelf: climb, hover high, look, correct, lower until my hand lags behind (= the part stands), look again, open, hand to the side."""
import numpy as np, see, grasp, putdown as pd
TOP = 1.12; YAW = pd.RIGHT + .3
HANG = {"filter": .095, "piston": .106, "gear": .130, "shock": .135, "bracket": .080}      # how far the foot really hangs under my hand when I arrive: piston, gear, shock measured; filter and bracket guessed (remembered value + 25 mm)


def middle(q, name, near):
    """middle of the foot from its lowest visible band"""
    R = see.RADIUS[name]; c = pd.circle(q, R, near) if name != "bracket" else None
    if c is not None: return np.array(c), "circle"
    return np.array([.5 * sum(np.percentile(q[:, 0], [4, 96])), np.percentile(q[:, 1], 95) - R]), "edges"


def look(bot, name, slot, tag):
    """one photo: dict(hand, foot z, part xy, frame xy)"""
    hand = np.array(bot.sense()["hand"]); s = bot.capture("front", "%s_%s" % (tag, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2); cx = see.COLS[slot % 3]; nominal = np.array([cx, -1.805]); r = dict(hand=hand, z=None, part=None, frame=nominal, how="")
    if not len(P): return r
    t = see.trays(bot, s).get(slot)
    if t is not None and min(t[3]) > .11 and np.hypot(*(np.array(t[:2]) - nominal)) < .04: r["frame"] = .5 * (np.array(t[:2]) + nominal)      # one photo is up to 2 cm off, the frames stand at the section centres
    yellow = (C[:, 0] > .8) & (C[:, 1] > .7) & (np.abs(P[:, 2] - TOP) < .025)      # lit rim and lit shelf
    k = ~pd.orange(C) & ~pd.wood_like(C) & ~yellow & (P[:, 2] > TOP + .013) & (P[:, 2] < hand[2] - .035) & (np.abs(P[:, 0] - hand[0]) < .09) & (np.abs(P[:, 1] - hand[1]) < .09); q = P[k]
    if len(q) < 60: return r
    z = float(np.percentile(q[:, 2], 1.5)); low = q[q[:, 2] < TOP + .026] if z < TOP + .022 else q[(q[:, 2] > z + .003) & (q[:, 2] < z + .022)]      # standing I see only the piece above the rim; the wheel of the gear begins at 26 mm
    if len(low) < 40: low = q[q[:, 2] < z + .04]
    r["z"] = z; r["part"], r["how"] = middle(low, name, hand)
    bot.note("%s: hand %s, foot %s at z %.3f by %s (%d), frame %s" % (tag, np.round(hand, 3).tolist(), np.round(r["part"], 3).tolist(), z, r["how"], len(low), np.round(r["frame"], 3).tolist())); return r


def lower(bot, xy, z):
    """down in small steps with a still torso.  (True, hand) as soon as my hand stays behind: the part stands"""
    seen = []; h = np.array(bot.sense()["hand"])
    for i in range(16):
        z -= .013; bot.reach([xy[0], xy[1], z], YAW, .3, tol=.006, extra=.2, still=True); h = np.array(bot.sense()["hand"]); seen.append(h[2] - z)
        if grasp.held(bot) < grasp.HOLDING: return None, h
        if i > 1 and min(seen[-2:]) > .030 and seen[-1] > .038: return True, h
        if z < TOP + .03: break
    return False, h


def put(bot, name, slot):
    H = bot.memory["held"]; story = []; dz = max(HANG[name], H["dz"] + .016); rel = np.array(H["rel"], float); f = np.array([see.COLS[slot % 3], -1.805]); bot.grip(1.3, .4)      # I never walk: 3 cm of walking took 80 s and left me 7 cm worse
    if not pd.climb(bot, H["dz"], story, dz): return False, story + ["lost it while raising my hand"]
    at = lambda up: np.array([f[0] + rel[0], f[1] + rel[1], min(TOP + dz + up, 1.36)])
    bot.posture(at(.05), YAW); bot.reach(at(.065), YAW, 1.4, tol=.02, extra=1.2, roll=.6, still=True); bot.reach(at(.055), YAW, .6, tol=.01, extra=1.2, still=True)
    for turn in range(3):
        off = 1.
        for k in range(3):                                               # few looks: upright the part slides down in my hand, up to 5 mm every second
            v = look(bot, name, slot, "hover%d%d" % (turn, k)); f = v["frame"]
            if v["part"] is not None: rel = v["hand"][:2] - v["part"]; dz = float(np.clip(v["hand"][2] - v["z"], dz - .03, dz + .06)); off = float(np.hypot(*(v["part"] - f)))
            if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
            if off < .014: break
            bot.posture(at(.04), YAW); bot.reach(at(.04), YAW, .6, tol=.008, extra=1.3, still=True)
        story.append("hover: part %.0f mm off, hangs %.0f mm" % (1000 * off, 1000 * dz)); touch, h = lower(bot, at(0)[:2], float(bot.sense()["hand"][2]))
        if touch is None: return False, story + ["lost it while lowering"]
        v = look(bot, name, slot, "stands%d" % turn)
        if v["z"] is not None and v["z"] > TOP + .035: touch, h = lower(bot, at(0)[:2], float(h[2]) - .01); v = look(bot, name, slot, "lower%d" % turn)      # it still hangs in the air
        if touch is None: return False, story + ["lost it while lowering"]
        d = v["part"] - v["frame"] if v["part"] is not None else np.zeros(2); story.append("%s, hand z %.3f, part %s mm off" % ("stands" if touch else "no touch", h[2], np.round(1000 * d).tolist()))
        if np.hypot(*d) < .022: break
        if turn < 2:                                                     # up again, shifted by what I see
            rel = v["hand"][:2] - v["part"]; f = v["frame"]; dz = float(h[2] - TOP) if touch else dz; bot.reach([h[0], h[1], h[2] + .04], YAW, .8, tol=.015, extra=.6, still=True); bot.reach(at(.045), YAW, .8, tol=.01, extra=1.2, still=True)
    h = np.array(bot.sense()["hand"]); bot.reach(h, YAW, .4, tol=.01, extra=.2, still=True)      # stop pressing before I open
    for c in (1.1, .95, .8, .65, .5, .35, .2, 0): bot.grip(c, .15)
    bot.grip(0, .4); g = np.array(bot.sense()["hand"])
    for d, t in ((-.018, .6), (-.05, .8), (-.10, .7)): bot.reach(g + [d, .01, 0], YAW, t, tol=.008, extra=.4)
    bot.look("placed_" + name); return True, story
