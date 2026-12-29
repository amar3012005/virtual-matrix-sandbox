"""From my chest into the numbered frame.  One procedure for the lower shelf (low), one for the upper (top); above the frame both use the same quiet hand:
turn the part upright, one photo of part and frame together, slow correction, lower, feel, open with my arm held still, look, hand away."""
import math, numpy as np, see, grasp, lean
RIGHT = -math.pi / 2; AIM_Y = (-1.685, -1.808); YAW = (RIGHT, RIGHT + .3)   # upper shelf: at shoulder height my arm is only steady with the hand turned in a little
HIDDEN = {"filter": .010, "piston": .022, "gear": .021, "shock": .005, "bracket": .030}      # my fingers cover the right side of the part, so without a circle fit it looks this much too far to the left
REL = ({"filter": (-.020, -.032), "piston": (.016, -.047), "gear": (.015, -.042), "shock": (.000, -.042), "bracket": (.037, -.055)},
       {"filter": (-.005, -.025), "piston": (.030, -.027), "gear": (.025, -.024), "shock": (.010, -.035), "bracket": (.055, -.022)})      # hand minus part when it stood: measured in test 1, the same within 1 cm for every hold of a part
DEEPEST = (-1.745, -1.87)                                                # RULE: lower shelf, hand deeper than this: my arm climbs 10 cm by itself (test 2, 13 times)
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
        k = ~wood_like(C) & ~(o & (P[:, 2] < see.TOP[h] + .02)) & (P[:, 2] < hand[2] - .035) & (P[:, 2] > max(hand[2] - .22, see.TOP[h] + .022)) & (np.abs(P[:, 0] - hand[0] + .01) < .09) & (P[:, 1] > hand[1] - .10) & (P[:, 1] < hand[1] + .13)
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
    bot.note("The %s belongs at number %d" % (name, slot + 1)); story = []; way = low if slot < 3 else top; t0 = bot.sense()["time"]
    for stand in range(2):
        ok = way(bot, name, slot, story, stand or bot.sense()["time"] - t0 > 75.)
        if ok is not None: break
        story.append("no real touch from here, I take a new stand"); step_back(bot, slot)
    return ok, story


def goal(name, h, f, rel, z): return [f[0] + rel[0], max(f[1] + rel[1], DEEPEST[h]), z]


def low(bot, name, slot, story, last):
    H = bot.memory["held"]; f = np.array([see.COLS[slot % 3], AIM_Y[0]]); rel = REL[0][name]
    for k in range(3):                                                   # RULE: I walk only when I stand wrong
        w = bot.where(); off = max(abs(w["x"] - (f[0] + grasp.ASIDE[0])), abs(w["y"] - (f[1] + .36)))
        if off < .075: break
        story.append("I stand %.0f mm off" % (1000 * off)); grasp.walk_up(bot, [*f, see.TOP[0]], 0, RIGHT, -1)
        if lost(bot, story, "on the way"): return False
    z = see.TOP[0] + H["dz"]; g = goal(name, 0, f, rel, z)
    bot.swing([g[0], -1.48, z + .15], RIGHT + .4, 1.5, roll=1.3); bot.posture([g[0], g[1], z + .06], RIGHT)
    bot.reach([g[0], g[1], z + .12], RIGHT, 1.6, tol=.012, extra=1.5, roll=.6, still=True)
    if lost(bot, story, "on the way in"): return False
    bot.reach([g[0], g[1], z + .075], RIGHT, .6, tol=.012, extra=1.2, still=True)
    ok = lower(bot, name, slot, story, last)
    if not ok: return ok
    g = hand_now(bot); bot.reach([g[0], -1.42, g[2] + .02], RIGHT, 1.3, tol=.03, extra=.6); bot.tuck(); return True


def top(bot, name, slot, story, last):
    """raise the part level while I stand clear of the rack, then walk up with it already above the shelf"""
    H = bot.memory["held"]; f = np.array([see.COLS[slot % 3], AIM_Y[1]]); rel = REL[1][name]; x, y = f[0] + grasp.ASIDE[1], f[1] + .375; w = bot.where()
    if w["y"] < -.80: bot.go(x, -.68, RIGHT, hold=True)
    elif abs(math.remainder(w["heading"] - RIGHT, 2 * math.pi)) > .3: bot.turn(RIGHT, hold=True)
    if lost(bot, story, "on the way back"): return False
    bot.lift(level=grasp.SINK.get(name, 0.)); w = bot.go(x, y, RIGHT, hold=True); story.append("walked up: %.0f and %.0f mm off" % (1000 * (w["x"] - x), 1000 * (w["y"] - y)))
    if lost(bot, story, "while walking up"): return False
    z = see.TOP[1] + H["dz"]; g = goal(name, 1, f, rel, z); bot.posture([g[0], g[1], z + .055], YAW[1])
    bot.reach([g[0], g[1], z + .075], YAW[1], 1.3, tol=.03, extra=.5, roll=.6, still=True); bot.reach([g[0], g[1], z + .065], YAW[1], .5, tol=.015, extra=.8, still=True)
    return lower(bot, name, slot, story, last)


def lost(bot, story, where):
    if grasp.held(bot) >= grasp.HOLDING: return False
    story.append("lost it %s" % where); return True


# ---------------------------------------------------------------- above the frame
def lower(bot, name, slot, story, last):
    """part upright above its frame: look, correct, lower, feel, open, away.  RULE: few moves, upright it slides 4 mm each second"""
    h = slot // 3; yaw = YAW[h]; floor = see.TOP[h]; H = bot.memory["held"]; f = np.array([see.COLS[slot % 3], AIM_Y[h]]); prior = np.array(REL[h][name]); rel = prior; dz = H["dz"] + .02; unseen = 0
    for k in range(5):
        g = hand_now(bot); s = look(bot, name, slot, g, "over%d" % k); clear = s["z"] is not None and s["z"] > floor + .035
        if s["frame"] is not None and np.hypot(*(np.array(s["frame"]) - f)) < .02: f = .5 * f + .5 * np.array(s["frame"])
        unseen += s["foot"] is None and s["frame"] is not None
        if k == 1 and unseen == 2: story.append("its foot is not under my hand: it sits crooked between my fingers. I keep it, it needs a new grip"); keep(bot); return False
        if clear:                                                        # so near the shelf that I cannot tell foot from frame I trust what I know
            r = g[:2] - s["foot"]; rel = prior + np.clip(.8 * (r - prior), -.03, .03); dz = float(np.clip(g[2] - s["z"], H["dz"] - .02, H["dz"] + .07))
        off = g[:2] - goal(name, h, f, rel, 0)[:2]; bot.note("part %.0f and %.0f mm from where I want it, foot %.0f mm under my hand, %.0f mm above the shelf" % (1000 * off[0], 1000 * off[1], 1000 * dz, 1000 * (g[2] - dz - floor)))
        if np.hypot(*off) < .012 and g[2] - dz - floor < .065: break
        if k and np.hypot(*off) > .035: bot.posture(goal(name, h, f, rel, floor + dz + .045), yaw)      # my hand drifts off: a fresh posture first (test 12: 39 cm away)
        if k < 4: bot.reach(goal(name, h, f, rel, floor + dz + .045), yaw, .6, tol=.008, extra=1.2, still=True)
        if lost(bot, story, "above the frame"): return False
    story.append("over it: part %.0f %.0f mm off, dz %.0f" % (1000 * off[0], 1000 * off[1], 1000 * dz))
    if np.hypot(*off) > .035 and not last: return None                   # so far off I do not lower at all
    aim = np.array([goal(name, h, f, rel, 0)[0], f[1] + rel[1] - .007]); best = None      # 7 mm deeper: on the way down my hand comes that much towards me (mean of 38)
    for again in range(4):
        t = bot.press((.09, .12)[h], yaw, force=6, at=aim); g = hand_now(bot); want = np.array(goal(name, h, f, rel, 0)[:2]); off = g[:2] - want; up = g[2] - dz - floor
        story.append("touch %s after %.0f mm, %.0f N, hand %.0f mm above the height I expect, %.0f %.0f mm aside, leans %.0f" % (t["touched"], 1000 * t["lowered"], t["force"], 1000 * up, 1000 * off[0], 1000 * off[1], t["lean_deg"]))
        if lost(bot, story, "while lowering"): return False
        s = look(bot, name, slot, g, "touch%d" % again); m = crooked(bot, name, slot, g); foot = s["foot"] or (m["foot"] if m else None); seen = foot is not None and np.hypot(*(np.array(foot) - f)) < .06
        if seen: off = .4 * off + .6 * (np.array(foot) - f)              # what I see counts more than where my hand is
        low_z = m["z"] if m else s["z"]; real = t["touched"] and (up < .045 or (up < .06 and low_z is not None and low_z < floor + .032))
        bot.note("at the touch the part is %.0f and %.0f mm from the middle, lowest point %s, %s" % (1000 * off[0], 1000 * off[1], low_z, "a real touch" if real else "NOT a real touch"))
        if real and (np.abs(off).max() < .019 or again):                 # RULE: I never open without a real touch, and never with a leaning hand
            L, left = straighten(bot, name, slot, yaw, floor, m)
            if left < 8. or again == 3: break
            bot.note("my hand still leans %.0f degrees, I do not open" % left); real = False
        if again == 3: break
        bot.note("I go up and lower once more"); aim = aim - (np.clip(off - (g[:2] - want), -.02, .02) if real else 0.); bot.reach([aim[0], max(aim[1], DEEPEST[h]), max(floor + dz, g[2] if real else 0.) + .045], yaw, .8, tol=.008, extra=1.2, still=True)
    if not real and not last: return None
    if not real: story.append("very last resort: I open without a sure touch")
    if not real: L, left = straighten(bot, name, slot, yaw, floor, None)
    bot.let_go(yaw, 1.2, lean=L); g = hand_now(bot); o = crooked(bot, name, slot, g, "open")
    away(bot, name, slot, g, yaw, o); look(bot, name, slot, g, "placed"); return True


# ---------------------------------------------------------------- crooked in my hand
def size(m): return float(np.hypot(*m["lean"]))


def crooked(bot, name, slot, hand, tag="lean"):
    """how the upper end of the part leans (degrees towards +x, +y), its foot and lowest point; None if I cannot tell"""
    h = slot // 3; floor = see.TOP[h]; best = None
    for cam in ("down", "front"):
        s = bot.capture(cam, "%s_%s_%s" % (tag, cam, name)); P, C, _ = bot.points(s, 1)
        if not len(P): continue
        k = ~wood_like(C) & ~(orange(C) & (P[:, 2] < floor + .02)) & (np.hypot(P[:, 0] - hand[0] + (.02 if name == "bracket" else 0.), P[:, 1] - hand[1] - .03) < .12) & (P[:, 2] > floor + .02) & (P[:, 2] < hand[2] + .16) & (P[:, 2] < floor + .28); P = P[k]
        if len(P) < 150: continue
        z = float(np.percentile(P[:, 2], 1)); a = lean.faces(P) if name == "bracket" else lean.axis(P, floor + .005, see.RADIUS[name])
        if a is None: continue
        good = (a["flat"] >= 80 and a["miss"] < .002) if name == "bracket" else (a["miss"] < .0022 and a["span"] > .06)
        bot.note("lean by %s: %s, %s, miss %.1f mm, n %d%s" % (cam, np.round(a["lean"], 1).tolist(), "good" if good and size(a) < 25 else "not sure", 1000 * a["miss"], a["n"], ", flat %d" % a["flat"] if name == "bracket" else ", foot %s, span %.2f" % (np.round(a["foot"], 3).tolist(), a["span"])))
        if good and size(a) < 25 and (best is None or a["n"] > best["n"]): best = dict(lean=a["lean"], foot=a.get("foot"), z=z, n=a["n"])
    return best


def straighten(bot, name, slot, yaw, floor, m):
    """turn my hand upright; for a part more than 8 deg crooked on the lower shelf lean it the other way.  Returns (lean of my hand, degrees left over)"""
    zero = [0., 0.]; foot = bot.memory["held"]["dz"] + .02
    if m is None or size(m) < 8. or slot > 2: return zero, bot.upright(yaw, foot)["lean_deg"]      # lower shelf 5 of 5 stood after leaning, upper shelf: shock fell (tests 11, 12)
    a = size(m); L = [float(-v * min(10., a - 4.) / a) for v in m["lean"]]; g = hand_now(bot); left = bot.upright(yaw, max(.04, g[2] - floor), lean=L)["lean_deg"]; n = crooked(bot, name, slot, hand_now(bot))
    if n is None or size(n) < size(m) - 2.: bot.note("I lean my hand %s against it, left over: %s" % (np.round(L, 1).tolist(), None if n is None else np.round(n["lean"], 1).tolist())); return L, left
    bot.note("leaning did not help, back upright"); return zero, bot.upright(yaw, foot)["lean_deg"]


# ---------------------------------------------------------------- hand away
def keep(bot):
    """back to my chest with it, level"""
    g = hand_now(bot); bot.reach([g[0], -1.45, g[2] + .06], RIGHT, 1.4, tol=.04, extra=.4, roll=grasp.PALM_UP); bot.tuck(roll=grasp.LEVEL); bot.wait(.4)


def step_back(bot, slot):
    """away from the rack with the part, level, for a new stand"""
    g = hand_now(bot)
    if slot < 3: keep(bot); return
    bot.reach([g[0], g[1], g[2] + .07], YAW[1], .8, tol=.03, extra=.3, roll=.6); bot.reach([g[0], -1.58, g[2] + .09], YAW[1], 1.2, tol=.04, extra=.3, roll=grasp.PALM_UP); bot.tuck(roll=grasp.LEVEL); bot.wait(.4); bot.go(bot.where()["x"], -.68, RIGHT, hold=True)


def away(bot, name, slot, g, yaw, o):
    """thumb free first (a little towards me), then to the right.  If the part comes along: back, and out along my fingers"""
    for i, (dx, dy, t, e) in enumerate(((-.015, 0, .5, .3), (-.018, .02, .6, .3), (-.05, .025, .9, .4), (-.10, .025, .7, .5))):
        bot.nudge(g + [dx, dy, 0], yaw, t, tol=.01, extra=e)
        if i in (1, 2) and o and o["foot"]:
            n = crooked(bot, name, slot, hand_now(bot), "away")
            if n and size(n) > max(8., size(o) + 5):
                bot.note("it comes along with my hand: back, and out along my fingers"); bot.grip(0, .3); bot.nudge(g, yaw, .6, tol=.01, extra=.3); bot.nudge(g + [0, .03, 0], yaw, .7, tol=.01, extra=.2); bot.nudge(g + [-.01, .055, 0], yaw, .7, tol=.01, extra=.2); bot.nudge(g + [-.05, .055, 0], yaw, .8, tol=.01, extra=.2); bot.nudge(g + [-.10, .04, 0], yaw, .8, tol=.01, extra=.3); return
