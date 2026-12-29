"""From my chest into the numbered frame.  One procedure for the lower shelf (low), one for the upper (top); above the frame both use the same quiet hand:
turn the part upright, one photo of part and frame together, slow correction, lower, feel, open with my arm held still, look, hand away."""
import math, numpy as np, see, grasp
RIGHT = -math.pi / 2; AIM_Y = (-1.685, -1.808); YAW = (RIGHT, RIGHT + .3)   # upper shelf: at shoulder height my arm is only steady with the hand turned in a little
HIDDEN = {"filter": .010, "piston": .022, "gear": .021, "shock": .005, "bracket": .030}      # my fingers cover the right side of the part, so without a circle fit it looks this much too far to the left
# facing the numbered rack my right is -x: 'beside' the part is at smaller x, 'into the shelf' is -y


# ---------------------------------------------------------------- eyes
def wood_like(C): r, g, b = C.T; return (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r)


def orange(C): r, g, b = C.T; return (r > .55) & (g > .3 * r) & (g < .78 * r) & (b < .25 * r)


def hand_now(bot, n=6): return np.mean([bot.sense()["hand"] for _ in range(n)], 0)      # one reading is off by up to 5 mm


def circle(q, R, near):
    """middle of the round foot (x, y) and the typical misfit, from visible surface points"""
    if len(q) < 50: return None
    q = q[::max(1, len(q) // 300)]; c = np.array(near, float); best = None
    for half, step in ((.06, .006), (.007, .001)):
        a = np.arange(-half, half + 1e-6, step); X, Y = np.meshgrid(c[0] + a, c[1] + a, indexing="ij"); d = np.abs(np.hypot(q[:, 0, None, None] - X, q[:, 1, None, None] - Y) - R); m = np.mean(np.minimum(d, .012), 0); i = np.unravel_index(np.argmin(m), m.shape); c = np.array([X[i], Y[i]]); best = float(m[i])
    return c, best


def look(bot, name, slot, hand, tag):
    """one moment, two photos: dict(foot (x, y) or None, z of the foot, tilt, frame (x, y) or None)"""
    h = slot // 3; cx = see.COLS[slot % 3]; frames, feet = [], []
    for cam in ("down", "front"):
        s = bot.capture(cam, "%s_%s_%s" % (tag, cam, name)); P, C, _ = bot.points(s, 2)
        if not len(P): continue
        o = orange(C); t = P[o & (np.abs(P[:, 0] - cx) < .12) & (np.abs(P[:, 2] - see.TOP[h] - .01) < .03) & (P[:, 1] < AIM_Y[h] + .11) & (P[:, 1] > AIM_Y[h] - .11)]
        if len(t) > 50:
            x, y = np.percentile(t[:, 0], [2, 98]), np.percentile(t[:, 1], [2, 98])
            if np.ptp(x) > .11: frames.append((float(x.mean()), float(y.mean()) if np.ptp(y) > .11 else float(y[1]) - .068, len(t)))
        k = ~wood_like(C) & ~(o & (P[:, 2] < see.TOP[h] + .02)) & (P[:, 2] < hand[2] - .035) & (P[:, 2] > max(hand[2] - .22, see.TOP[h] + .012)) & (np.abs(P[:, 0] - hand[0] + .01) < .09) & (P[:, 1] > hand[1] - .06) & (P[:, 1] < hand[1] + .13)
        if k.sum() < 60: continue
        q = P[k]; z = float(np.percentile(q[:, 2], 2)); low = q[q[:, 2] < z + .035]; x = np.percentile(low[:, 0], [4, 96]); R = see.RADIUS[name]
        flat = (float(x.mean()) - (HIDDEN[name] if np.ptp(x) < 1.7 * R else 0.), float(np.percentile(low[:, 1], 92)) - R); c = circle(low, R, flat) if name != "bracket" else None
        feet.append(dict(cam=cam, n=int(k.sum()), z=z, flat=flat, round=None if c is None else tuple(map(float, c[0])), miss=9. if c is None else c[1]))
    f = max(frames, key=lambda a: a[2])[:2] if frames else None; p = min(feet, key=lambda a: (a["miss"], -a["n"])) if feet else None
    foot = None if p is None else p["round"] if p["miss"] < .003 else p["flat"]
    bot.note("I see: foot %s, lowest point %s, frame %s | %s" % (None if foot is None else np.round(foot, 3).tolist(), None if p is None else round(p["z"], 3), None if f is None else np.round(f, 3).tolist(), "; ".join("%s n%d z%.3f flat %.3f %.3f round %s miss %.1f" % (a["cam"], a["n"], a["z"], *a["flat"], None if a["round"] is None else np.round(a["round"], 3).tolist(), 1000 * a["miss"]) for a in feet)))
    return dict(foot=foot, z=None if p is None else p["z"], frame=f)


# ---------------------------------------------------------------- the two ways above the frame
def put(bot, name, slot):
    """returns (True, how) or (False, what went wrong)"""
    bot.note("The %s belongs at number %d" % (name, slot + 1)); story = []; ok = (low if slot < 3 else top)(bot, name, slot, story); return ok, story


def low(bot, name, slot, story):
    H = bot.memory["held"]; cx = see.COLS[slot % 3]; f = np.array([cx, AIM_Y[0]])
    for k in range(3):                                                   # RULE: I walk only when I stand wrong
        w = bot.where(); off = max(abs(w["x"] - (cx + grasp.ASIDE[0])), abs(w["y"] - (f[1] + .36)))
        if off < .075: break
        story.append("I stand %.0f mm off" % (1000 * off)); grasp.walk_up(bot, [*f, see.TOP[0]], 0, RIGHT, -1)
        if lost(bot, story, "on the way"): return False
    z = see.TOP[0] + H["dz"]; over = np.array([cx - .005, f[1] - .035])
    bot.swing([over[0], -1.48, z + .13], RIGHT + .4, 1.5, roll=1.3); bot.posture([*over, z + .05], RIGHT)
    bot.reach([*over, z + .10], RIGHT, 1.5, tol=.015, extra=.6, roll=1.2, still=True)     # still level: like this it does not slide
    if lost(bot, story, "on the way in"): return False
    bot.reach([*over, z + .06], RIGHT, 1.2, tol=.012, extra=.4, still=True)
    ok = lower(bot, name, slot, story)
    if ok:
        g = hand_now(bot); bot.reach([g[0], -1.42, g[2] + .02], RIGHT, 1.3, tol=.03, extra=.6); bot.tuck()
    return ok


def top(bot, name, slot, story):
    """raise the part level while I stand clear of the rack, then walk up with it already above the shelf"""
    H = bot.memory["held"]; cx = see.COLS[slot % 3]; f = np.array([cx, AIM_Y[1]]); x, y = cx + grasp.ASIDE[1], f[1] + .375; w = bot.where()
    if w["y"] < -.80: bot.go(x, -.68, RIGHT, hold=True)
    elif abs(math.remainder(w["heading"] - RIGHT, 2 * math.pi)) > .3: bot.turn(RIGHT, hold=True)
    if lost(bot, story, "on the way back"): return False
    bot.lift(level=grasp.SINK.get(name, 0.)); w = bot.go(x, y, RIGHT, hold=True); story.append("walked up: %.0f and %.0f mm off" % (1000 * (w["x"] - x), 1000 * (w["y"] - y)))
    if lost(bot, story, "while walking up"): return False
    z = see.TOP[1] + H["dz"]; over = np.array([cx - .005, f[1] - .03]); bot.posture([*over, z + .05], YAW[1])
    bot.reach([*over, z + .09], YAW[1], 1.5, tol=.02, extra=.5, roll=1.0, still=True)
    bot.reach([*over, z + .06], YAW[1], 1.2, tol=.015, extra=.5, still=True)
    return lower(bot, name, slot, story)


def lost(bot, story, where):
    if grasp.held(bot) >= grasp.HOLDING: return False
    story.append("lost it %s" % where); return True


# ---------------------------------------------------------------- above the frame
def lower(bot, name, slot, story):
    """part upright above its frame: look, correct slowly, lower, feel, open, look, away.  RULE: slow moves (quick ones make me sway 2 cm), but few: upright it slides 4 mm each second"""
    h = slot // 3; yaw = YAW[h]; floor = see.TOP[h]; H = bot.memory["held"]; f = np.array([see.COLS[slot % 3], AIM_Y[h]]); rel = np.array([.0, -.035]); dz = H["dz"]; seen = False
    for k, up in enumerate((.022, .010, .008, .008)):
        g = hand_now(bot); s = look(bot, name, slot, g, "over%d" % k)
        if s["frame"] is not None and np.hypot(*(np.array(s["frame"]) - f)) < .03: f = np.array(s["frame"])
        if s["foot"] is not None:
            r = g[:2] - s["foot"]
            if abs(r[0] - .01) < .07 and abs(r[1] + .035) < .06: rel = r; seen = True
            if s["z"] > floor + .018: dz = float(np.clip(g[2] - s["z"], H["dz"] - .02, H["dz"] + .10))
        off = g[:2] - rel - f; bot.note("part %.0f and %.0f mm from the middle, foot %.0f mm under my hand, %.0f mm above the shelf" % (1000 * off[0], 1000 * off[1], 1000 * dz, 1000 * (g[2] - dz - floor)))
        if k and np.abs(off).max() < .009 and g[2] - dz - floor < .035: break
        if k == 3: break
        bot.nudge([*(f + rel), floor + dz + up], yaw, 1.1 if k == 0 else .8, tol=.006, extra=.3)
        if lost(bot, story, "above the frame"): return False
    story.append("over it: part %.0f %.0f mm off, dz %.0f, %s" % (1000 * off[0], 1000 * off[1], 1000 * dz, "seen" if seen else "NOT seen"))
    for again in range(3):
        t = bot.press((.06, .09)[h], yaw, at=[*(f + rel)]); g = hand_now(bot); story.append("touch %s after %.0f mm, %.0f N, hand %.0f mm above the height I expect" % (t["touched"], 1000 * t["lowered"], t["force"], 1000 * (g[2] - dz - floor)))
        if lost(bot, story, "while lowering"): return False
        if t["touched"]: break
    look(bot, name, slot, g, "touch"); open_still(bot, yaw); g = hand_now(bot); look(bot, name, slot, g, "open"); away(bot, yaw); look(bot, name, slot, g, "placed"); return True


def open_still(bot, yaw):
    """only my fingers open; my arm is told all the time to stay where it is"""
    g = hand_now(bot)
    for c in (1.05, .95, .85, .75, .6, .4, .2, 0., 0.): bot.close_at(c, g, yaw, .25)
    e = hand_now(bot) - g; bot.note("while opening my hand moved %s mm" % np.round(1000 * e).tolist())


def away(bot, yaw):
    """thumb free first (a little towards me), then to the right; all small quiet moves"""
    g = hand_now(bot)
    for dx, dy, t in ((-.012, .015, .7), (-.045, .02, .9), (-.08, .02, .8), (-.115, .02, .8)): bot.nudge(g + [dx, dy, 0], yaw, t, tol=.01, extra=.2)
