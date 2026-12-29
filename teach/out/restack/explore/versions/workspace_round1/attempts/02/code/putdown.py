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
    return part, frame


def put(bot, name, slot):
    """returns (True, how) or (False, what went wrong)"""
    H = bot.memory["held"]; h = slot // 3; top = see.TOP[h]; aim = np.array([see.COLS[slot % 3], DEEP[h]]); bot.note("The %s belongs at number %d" % (name, slot + 1)); story = []
    for k in range(3):
        off, w = grasp.walk_up(bot, [*aim, top], h, RIGHT, -1)
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it on the way, load %.1f" % grasp.held(bot)]
        if off < .11: break
        story.append("walk %.0f mm off" % (1000 * off))
    bot.bookmark("arrived_" + name); rel = np.array(H["rel"])                      # part minus hand while picking (facing left): turned half round now
    goal = lambda f, up: np.array([f[0] + rel[0], f[1] + rel[1], top + H["dz"] + up])
    for stand in range(3):
        if stand: leave_with(bot)                                        # first once more from here, only then a new stand
        if stand == 2: grasp.walk_up(bot, [*aim, top], h, RIGHT, -1)
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it on the way, load %.1f" % grasp.held(bot)]
        yaw = RIGHT + INWARD[h]; bot.swing(goal(aim, UP[h] + .02) + [0, .23, 0], RIGHT + .4, 1.5, roll=1.3); p = bot.posture(goal(aim, UP[h] - .02), yaw)["planned_error"]; e = bot.reach(goal(aim, UP[h]), yaw, 1.6, tol=.012, extra=2., roll=.6, still=True)["error"]
        if p > .02 or e > .05: story.append("above the frame: hand %.0f mm off, planned %.0f" % (1000 * e, 1000 * p))
        bot.bookmark("over_" + name); ok, story = set_down(bot, name, slot, story, stand)
        if ok is not None: break
    return ok, story


def leave_with(bot):
    """the part still in my hand: up, straight back, to my chest"""
    g = np.array(bot.sense()["hand"]); bot.reach(g + [0, 0, .08], RIGHT, .8, tol=.03, extra=.3); bot.reach([g[0], -1.42, g[2] + .09], RIGHT, 1.3, tol=.04, extra=.4, roll=grasp.PALM_UP); bot.tuck(roll=grasp.LEVEL); bot.wait(.4)


def set_down(bot, name, slot, story=None, stand=0):
    """the part hangs above its frame: look, correct, lower, let go, check"""
    story = story or []; H = bot.memory["held"]; h = slot // 3; top = see.TOP[h]; aim = np.array([see.COLS[slot % 3], DEEP[h]]); yaw = RIGHT + INWARD[h]; rel = np.array(H["rel"]); f = aim.copy(); drop = None
    goal = lambda f, up: np.array([f[0] + rel[0], f[1] + rel[1], top + H["dz"] + up])
    for look in range(3):                                                # see part and frame together, correct, look again
        z = np.array(bot.sense()["hand"]); part, frame = part_and_frame(bot, name, slot, z, "over%d" % look)
        if frame is not None and np.hypot(*(np.array(frame[:2]) - aim)) < .06: f = np.array(frame[:2])
        if part is not None: r = z[:2] - part[:2]; rel = r if -.05 < r[0] < .08 and -.10 < r[1] < .04 else rel; drop = z[2] - part[2] if part[2] > top + .03 else max(H["dz"], z[2] - part[2])      # close to the shelf I cannot see how low the foot is
        bot.note("part %s, frame %s" % (np.round(part[:3], 3).tolist() if part else "not seen", np.round(f, 3).tolist()))
        if drop is not None: H["dz"] = float(np.clip(drop, H["dz"] - .02, H["dz"] + .09))
        e = bot.reach(goal(f, (.06, .05, .045)[look]), yaw, .5, tol=.008, extra=1.8, still=True)["error"]                 # my torso stays still: that halves the wobble of my hand
        if e > .025: bot.posture(goal(f, .03), yaw); e = bot.reach(goal(f, .05), yaw, .8, tol=.008, extra=1.5, still=True)["error"]
        if look and e < .012 and part is not None: break
    if e > .025 and stand < 2: story.append("my hand stays %.0f mm off, I take a new stand" % (1000 * e)); return None, story
    story.append("over it: hand %.0f mm off, foot %.0f mm under my hand" % (1000 * e, 1000 * H["dz"]))
    if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
    for again in range(3):                                               # RULE: I open my hand only when I feel that the part stands
        t = bot.press(.075, yaw, at=goal(f, 0)); story.append("touch %s after %.0f mm, %.0f N" % (t["touched"], 1000 * t["lowered"], t["force"]))
        if grasp.held(bot) < grasp.HOLDING: return False, story + ["lost it above the frame"]
        if t["touched"] and abs(bot.sense()["hand"][2] - top - H["dz"]) < .035: break
        bot.note("I do not feel the shelf where it should be. I go back over the frame"); bot.reach(goal(f, .05), yaw, .8, tol=.01, extra=1.2, still=True)
    else:
        if stand < 2: return None, story
    for c in (.95, .85, .75, .65, .55, .45, .3, .15, 0): bot.grip(c, .14)     # I feel it stand: arm quite still, only my fingers open
    bot.grip(0, .4); g = np.array(bot.sense()["hand"]); leave(bot, g, g[1] - rel[1] - .01, yaw); bot.capture("down" if h == 0 else "front", "placed_" + name); bot.bookmark("placed_" + name); return True, story


def leave(bot, g, y, yaw):
    """my open hand first lines up with the part as when I picked it (y), so that my thumb does not hook it; then to the right, straight back towards me, and only then to my chest"""
    y0 = g[1]; y = float(np.clip(y, g[1] - .01, g[1] + .05)); g = np.array([g[0], y, g[2]]); bot.reach([g[0] - .015, y0, g[2]], yaw, .5, tol=.006, extra=.3); bot.reach(g + [-.018, 0, 0], yaw, .6, tol=.008, extra=.3); bot.reach(g + [-.05, 0, 0], yaw, .9, tol=.01, extra=.4); bot.reach(g + [-.10, 0, 0], yaw, .7, tol=.015, extra=.5)
    for k in range(3):
        if bot.reach([g[0] - .10, -1.42, g[2] + .02], RIGHT, 1.2 if k == 0 else .6, tol=.03, extra=.8)["error"] < .05: break
    bot.tuck()
