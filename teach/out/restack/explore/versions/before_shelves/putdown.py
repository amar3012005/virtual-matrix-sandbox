"""From my chest into the numbered frame: walk up, part above the frame, one photo of both, correct, set down, let go, check."""
import math, numpy as np, see, grasp
RIGHT = -math.pi / 2; INWARD = (0., .3); UP = (.13, .075)                # the upper shelf is at my shoulders: there my arm only stays steady with the hand turned in a little and the part kept low above the frame
IN = grasp.IN; DEEP = (-1.68, -1.80); HIDDEN = {"filter": .010, "piston": .022, "gear": .021, "shock": .005, "bracket": .030}      # my fingers cover the right side of the part, so it looks this much too far to the left
# facing the numbered rack my right is -x: 'beside' the part is at smaller x, 'into the shelf' is -y


def wood_like(C): r, g, b = C.T; return (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r)


def orange(C): r, g, b = C.T; return (r > .55) & (g > .3 * r) & (g < .78 * r) & (b < .25 * r)


def part_and_frame(bot, name, slot, hand, tag):
    """where the foot of the part and the frame are, seen in one photo: (part xy or None, frame xy or None)"""
    part = frame = None; h = slot // 3; cx = see.COLS[slot % 3]
    for cam in ("down", "front"):
        s = bot.capture(cam, "%s_%s_%s" % (tag, cam, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 2)
        if not len(P): continue
        o = orange(C); t = P[o & (np.abs(P[:, 0] - cx) < .14) & (np.abs(P[:, 2] - see.TOP[h] - .01) < .035) & (P[:, 1] < -1.56)]
        if len(t) > 60 and (frame is None or len(t) > frame[2]):
            x, y = np.percentile(t[:, 0], [2, 98]), np.percentile(t[:, 1], [2, 98])
            if np.ptp(x) > .10: frame = (float(x.mean()), float(y.mean()) if np.ptp(y) > .11 else float(y[1]) - .070, len(t))
        k = ~o & ~wood_like(C) & (P[:, 2] < hand[2] - .045) & (P[:, 2] > max(hand[2] - .20, see.TOP[h] + .02)) & (P[:, 0] > hand[0] - .02) & (P[:, 0] < hand[0] + .11) & (np.abs(P[:, 1] - hand[1]) < .10)
        if k.sum() > 40 and (part is None or k.sum() > part[3]):
            q = P[k]; z = float(np.percentile(q[:, 2], 2)); low = q[q[:, 2] < z + .035]; part = (float(.5 * sum(np.percentile(low[:, 0], [4, 96]))) - HIDDEN[name], float(np.percentile(low[:, 1], 92)) - see.RADIUS[name], z, int(k.sum()))      # nearest side of the foot is towards me (+y)
        if h == 1 and cam == "front" and name != "bracket":              # a circle of the known radius on the visible side of the foot: 1 mm residual in attempt 4, where the fixed shift above was up to 8 mm wrong
            q = P[~o & ~wood_like(C) & (P[:, 2] < hand[2] - .045) & (P[:, 2] > see.TOP[h] + .025) & (np.abs(P[:, 0] - hand[0]) < .10) & (np.abs(P[:, 1] - hand[1]) < .10)]
            if len(q) >= 60:
                z = float(np.percentile(q[:, 2], 2)); c = circle(q[q[:, 2] < z + .045], see.RADIUS[name], hand)
                if c is not None: return (c[0], c[1], z, len(q)), frame
    return part, frame


def circle(q, R, near):
    """middle of the round foot (x, y) from its visible surface points, or None if they do not fit a circle of radius R"""
    if len(q) < 60 or np.ptp(np.percentile(q[:, 0], [2, 98])) < R: return None
    q = q[::max(1, len(q) // 500)]; G = np.arange(-.06, .0601, .002); best = (1., 0., 0.)
    for a in G:
        for b in G: best = min(best, (float(np.median(np.abs(np.hypot(q[:, 0] - near[0] - a, q[:, 1] - near[1] - b) - R))), float(near[0] + a), float(near[1] + b)))
    return best[1:] if best[0] < .003 else None


def put(bot, name, slot):
    """returns (True, how) or (False, what went wrong)"""
    H = bot.memory["held"]; h = slot // 3; top = see.TOP[h]; aim = np.array([see.COLS[slot % 3], DEEP[h]]); bot.note("The %s belongs at number %d" % (name, slot + 1)); story = []
    for k in range(3 if h == 0 else 0):                                  # RULE: I walk only when I stand wrong
        w = bot.where(); off = max(abs(w["x"] - (aim[0] + grasp.ASIDE[h])), abs(w["y"] - (aim[1] + .36)))
        if off < .06: break
        story.append("I stand %.0f mm off" % (1000 * off)); grasp.walk_up(bot, [*aim, top], h, RIGHT, -1)
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it on the way, load %.1f" % grasp.held(bot)]
    if h == 1 and not high_up(bot, name, aim, story): return False, story + ["lost it while raising my hand"]
    bot.bookmark("arrived_" + name); rel = np.array(H["rel"])                      # part minus hand while picking (facing left): turned half round now
    goal = lambda f, up: np.array([f[0] + rel[0], f[1] + rel[1], top + H["dz"] + up])
    for stand in range(3):
        if stand and h == 1: high(bot, H["dz"])                          # my hand stays above the shelf: going down and up again would cost more than it gives
        elif stand:
            leave_with(bot)                                              # first once more from here, only then a new stand
            if stand == 2: grasp.walk_up(bot, [*aim, top], h, RIGHT, -1)
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it on the way, load %.1f" % grasp.held(bot)]
        yaw = RIGHT + INWARD[h]
        if h == 0: bot.swing(goal(aim, UP[h] + .02) + [0, .23, 0], RIGHT + .4, 1.5, roll=1.3)
        p = bot.posture(goal(aim, UP[h] - .02), yaw)["planned_error"]; e = bot.reach(goal(aim, UP[h]), yaw, 1.6 if h == 0 else 1.3, tol=.012 if h == 0 else .03, extra=2. if h == 0 else .5, roll=.6, still=True)["error"]
        if p > .02 or e > .05: story.append("above the frame: hand %.0f mm off, planned %.0f" % (1000 * e, 1000 * p))
        if h == 1: bot.reach(goal(aim, .065), yaw, .5, tol=.015, extra=.8, still=True)      # RULE: upright it slides 3 to 4 mm each second, so from here on I hurry.  The part upright before I look: tilted, its foot is not where it will stand
        bot.bookmark("over_" + name); ok, story = set_down(bot, name, slot, story, stand)
        if ok is not None: break
    return ok, story


def high_up(bot, name, aim, story):
    """raise the part level while I stand clear of the rack, then walk up with it already above the shelf.  RULE: upright it slides out of my hand, level it does not; so it stays level until it is above its frame"""
    x, y = aim[0] + grasp.ASIDE[1], aim[1] + .375; w = bot.where()
    if w["y"] < -.80: bot.go(x, -.68, RIGHT, hold=True)
    elif abs(math.remainder(w["heading"] - RIGHT, 2 * math.pi)) > .3: bot.turn(RIGHT, hold=True)
    if grasp.held(bot) < grasp.HOLDING: return False
    bot.lift(level=grasp.SINK.get(name, 0.)); w = bot.go(x, y, RIGHT, hold=True); story.append("walked up with it high: %.0f and %.0f mm off" % (1000 * (w["x"] - x), 1000 * (w["y"] - y))); return grasp.held(bot) > grasp.HOLDING


def seen_from_me(w, ahead, aside):
    """room position of a place this far in front of my pelvis and to my right"""
    c, s = math.cos(w["heading"]), math.sin(w["heading"]); return [w["x"] + ahead * c + aside * s, w["y"] + ahead * s - aside * c]


def from_under(bot):
    """at my chest my fingers and the part are already below the upper shelf: first straight back out"""
    w = bot.sense(); z = max(.90, min(.95, w["hand"][2])); bot.reach([w["hand"][0] - .015, w["y"] - .20, z], RIGHT + .15, .8, tol=.03, extra=.2, roll=1.6); bot.reach([w["x"] - .20, w["y"] - .13, z], RIGHT + .15, .8, tol=.03, extra=.3, roll=1.6)


# ahead, to my right, height, fingers turned inwards, palm up.  Measured in attempt 3 with my empty hand: closer than 40 cm in front of me my arm
# passes from chest to shoulder height only with the fingers turned far inwards; and with the palm turned down more and more on the way
LADDER = [(.24, .22, .95, 1.1, 1.4), (.25, .22, 1.05, 1.1, 1.2), (.25, .22, 1.17, 1.1, 1.0), (.25, .22, 1.29, 1.1, .8)]


def climb(bot, dz, story):
    """from my chest to above the upper shelf, in front of its edge.  False if I lose the part"""
    for limit in (-1.60, -1.58, -1.56):                                  # RULE: never deeper than this on the way up. At -1.71 my hand caught under the shelf and pushed me 12 cm back (attempt 4)
        from_under(bot); w = bot.sense(); caught = False
        for i, (a, s, z, turn, roll) in enumerate(LADDER):
            z += max(0., dz - .075) if i == 3 else 0.; p = seen_from_me(w, a, s); p[1] = max(p[1], limit); e = bot.reach([*p, z], w["heading"] + turn, .9, tol=.02, extra=.6, roll=roll)["error"]; f = grasp.held(bot); story.append("rung %d: %.0f mm off, load %.1f" % (i, 1000 * e, f))
            if f < grasp.HOLDING: return False
            if i > 1 and bot.sense()["hand"][2] < z - .07: caught = True; break
        if not caught: break
        story.append("my hand does not come up, I pull it out and try nearer to me"); g = bot.sense()["hand"]; bot.reach([g[0] - .01, -1.60, .95], RIGHT + .4, .9, tol=.02, extra=.5, roll=1.4); bot.reach([g[0], -1.55, .93], RIGHT + .5, .8, tol=.02, extra=.5, roll=1.4)
    high(bot, dz); return grasp.held(bot) > grasp.HOLDING


def high(bot, dz):
    """hand above the shelf edge, high enough that the foot of the part clears the frame"""
    w = bot.sense(); bot.reach([*seen_from_me(w, .28, .18), 1.24 + dz], w["heading"] + .5, 1., tol=.02, extra=.8, roll=.8)


def leave_with(bot):
    """the part still in my hand: up, straight back, to my chest"""
    g = np.array(bot.sense()["hand"]); bot.reach(g + [0, 0, .08], RIGHT, .8, tol=.03, extra=.3); bot.reach([g[0], -1.42, g[2] + .09], RIGHT, 1.3, tol=.04, extra=.4, roll=grasp.PALM_UP); bot.tuck(roll=grasp.LEVEL); bot.wait(.4)


def set_down(bot, name, slot, story=None, stand=0):
    """the part hangs above its frame: look, correct, lower, let go, check"""
    story = story or []; H = bot.memory["held"]; h = slot // 3; top = see.TOP[h]; aim = np.array([see.COLS[slot % 3], DEEP[h]]); yaw = RIGHT + INWARD[h]; rel = np.array(H["rel"]); f = aim.copy(); drop = None
    goal = lambda f, up: np.array([f[0] + rel[0], f[1] + rel[1], top + H["dz"] + up])
    for look in range(3 if h == 0 else 2):                                                # see part and frame together, correct, look again
        z = np.array(bot.sense()["hand"]); part, frame = part_and_frame(bot, name, slot, z, "over%d" % look)
        if frame is not None and np.hypot(*(np.array(frame[:2]) - aim)) < .06: f = np.array(frame[:2])
        if part is not None: r = z[:2] - part[:2]; rel = r if -.05 < r[0] < .08 and -.10 < r[1] < .04 else rel; drop = z[2] - part[2] if part[2] > top + .03 else max(H["dz"], z[2] - part[2])      # close to the shelf I cannot see how low the foot is
        bot.note("part %s, frame %s" % (np.round(part[:3], 3).tolist() if part else "not seen", np.round(f, 3).tolist()))
        if drop is not None: H["dz"] = float(np.clip(drop, H["dz"] - .02, H["dz"] + .09))
        e = bot.reach(goal(f, (.06, .05, .045)[look]), yaw, .5, tol=.008, extra=1.8 if h == 0 else .9, still=True)["error"]                 # my torso stays still: that halves the wobble of my hand
        if e > .025: bot.posture(goal(f, .03), yaw); e = bot.reach(goal(f, .05), yaw, .8, tol=.008, extra=1.5, still=True)["error"]
        if h == 1: g = np.array(bot.sense()["hand"]); e = float(np.hypot(*(g - goal(f, 0))[:2]))      # only sideways counts here: my hand always hangs about 2 cm higher than I aim
        if look and e < .012 and part is not None: break
    if e > .025 and stand < 2: story.append("my hand stays %.0f mm off, I take a new stand" % (1000 * e)); return None, story
    story.append("over it: hand %.0f mm off, foot %.0f mm under my hand" % (1000 * e, 1000 * H["dz"]))
    if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
    for again in range(3):                                               # RULE: I open my hand only when I feel that the part stands
        t = bot.press((.075, .12)[h], yaw, at=goal(f, 0))                # 75 mm ended 2 cm above the shelf, three times (attempt 4)
        story.append("touch %s after %.0f mm, %.0f N" % (t["touched"], 1000 * t["lowered"], t["force"]))
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
        up = bot.sense()["hand"][2] - top - H["dz"]
        if t["touched"] and -.035 < up < (.035, .06)[h]: break              # it may have slid down a little since I looked
        bot.note("I do not feel the shelf where it should be. I go back over the frame"); bot.reach(goal(f, .05), yaw, .8, tol=.01, extra=1.2, still=True)
    else:
        if h == 1: e = bot.reach(goal(f, -.02), yaw, .8, tol=.01, extra=1., still=True)["error"]; story.append("never felt the shelf; I lower as far as I can and open there, hand %.0f mm above contact" % (1000 * (bot.sense()["hand"][2] - top - H["dz"])))      # opening from high above was a 6 cm drop
        elif stand < 2: return None, story
    for c in (1.1, .95, .85, .75, .65, .55, .45, .3, .15, 0): bot.grip(c, .14)     # I feel it stand: arm quite still, only my fingers open
    bot.grip(0, .4); g = np.array(bot.sense()["hand"]); leave(bot, g, g[1] - rel[1] - .01, yaw); bot.capture("down" if h == 0 else "front", "placed_" + name); bot.bookmark("placed_" + name); return True, story


def leave(bot, g, y, yaw):
    """my open hand first lines up with the part as when I picked it (y), so that my thumb does not hook it; then to the right, straight back towards me, and only then to my chest"""
    y0 = g[1]; y = float(np.clip(y, g[1] - .01, g[1] + .05)); g = np.array([g[0], y, g[2]]); bot.reach([g[0] - .015, y0, g[2]], yaw, .5, tol=.006, extra=.3); bot.reach(g + [-.018, 0, 0], yaw, .6, tol=.008, extra=.3); bot.reach(g + [-.05, 0, 0], yaw, .9, tol=.01, extra=.4); bot.reach(g + [-.10, 0, 0], yaw, .7, tol=.015, extra=.5)
    if abs(g[2] - see.TOP[1]) < .26: return                              # over the upper shelf I stop here, 10 cm beside the part: straight back to my chest my arm flips
    for k in range(3):
        if bot.reach([g[0] - .10, -1.42, g[2] + .02], RIGHT, 1.2 if k == 0 else .6, tol=.03, extra=.8)["error"] < .05: break
    bot.tuck()
