"""From the parts rack to my chest: walk up, look closely, hand beside, close, feel, lift, pull back."""
import math, numpy as np, see
LEFT = math.pi / 2; IN = .8                                              # heading of the parts rack; how far I turn the hand inwards near my chest
HOLD = {"filter": (.054, 1.2), "piston": (.090, 1.2), "gear": (.098, 1.2), "shock": (.075, 1.2), "bracket": (.055, 1.2)}      # height of the hold above the foot, squeeze
LEVEL = 1.6                                                              # palm while I carry: with less, a round part creeps out of my hand on the way (1.3 mm every second)
SINK = {"filter": 0., "gear": -4., "shock": -2.}                              # how far (deg) I let the foot of the part point up while I carry it: level it does not slide, and a little beyond it creeps back into my hand
PALM_UP = 1.5                                                            # how far I turn my palm up once the part is off the shelf, so that it rests in my hand
HOLDING = .9                                                            # an empty fist reads up to 0.5 when I squeeze hard, a part reads 1.9 or more
AHEAD = (.37, .44); ASIDE = (.15, .11)                                   # where I stand: this far in front of the part and to its left, low and high shelf


def close_look(bot, name, d):
    """foot of the part, seen from close by"""
    h = d["shelf"]; s = bot.capture("down" if h == 0 else "front", "close_" + name); x, y, top = d["foot"]; P, C = see.cloud(bot, s, (0, 480), (120, 640), 4); r, g, b = C.T; wood = (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r)
    k = (np.abs(P[:, 0] - see.COLS[d["column"]]) < .10) & (P[:, 2] > top + .012) & (P[:, 2] < top + .24) & (P[:, 1] > y - .10) & (P[:, 1] < y + .09) & ~(wood & (P[:, 2] < top + .03))
    if k.sum() < 25: return None, int(k.sum())
    Q = P[k]; R = see.RADIUS[name]; low = Q[Q[:, 2] < top + .055] if name != "bracket" else Q[Q[:, 2] > top + .03]
    if len(low) < 12: low = Q
    if name == "bracket": return [float(np.median(low[:, 0])), float(np.percentile(low[:, 1], 10)) + .026, top], int(k.sum())
    return [float(.5 * (np.percentile(low[:, 0], 5) + np.percentile(low[:, 0], 95))), float(np.percentile(low[:, 1], 8)) + R, top], int(k.sum())


def circle_look(bot, name, d, foot):
    """the middle of a round part, from a circle of its known size laid on the surface I see: right within 9 mm, half hidden too (the middle between the edges I see is up to 17 mm wrong)"""
    hand = bot.sense()["hand"]; R = see.RADIUS[name]; best = None
    for cam in ("down", "front"):
        s = bot.capture(cam, "round_%s_%s" % (cam, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 3)
        if not len(P): continue
        r, g, b = C.T; wood = (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r); k = (P[:, 0] < hand[0] - .03) & (np.hypot(P[:, 0] - foot[0], P[:, 1] - foot[1]) < .11) & (P[:, 2] > foot[2] + .02) & (P[:, 2] < foot[2] + .10) & ~wood
        if k.sum() > 60 and (best is None or k.sum() > len(best)): best = P[k][:, :2]
    if best is None: return None
    q = best[::max(1, len(best) // 400)]; c = np.array(foot[:2], float)
    for half, step in ((.07, .006), (.008, .001)):
        a = np.arange(-half, half + 1e-6, step); X, Y = np.meshgrid(c[0] + a, c[1] + a, indexing="ij"); m = np.mean(np.minimum(np.abs(np.hypot(q[:, 0, None, None] - X, q[:, 1, None, None] - Y) - R), .012), 0); i = np.unravel_index(np.argmin(m), m.shape); c = np.array([X[i], Y[i]])
    return [float(c[0]), float(c[1]), foot[2]] if m[i] < .002 else None


def look_again(bot, name, d, foot):
    """my hand is beside the part: find the part once more, in the same photo as my hand, only left of my hand"""
    hand = bot.sense()["hand"]; best = None
    for cam in ("down", "front"):
        s = bot.capture(cam, "again_%s_%s" % (cam, name)); P, C = see.cloud(bot, s, (0, 480), (0, 640), 3); r, g, b = C.T; wood = (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r); top = foot[2]
        k = (P[:, 0] < hand[0] - (.080 if d["shelf"] == 0 else .065)) & (P[:, 1] > EDGE[d["shelf"]] - .005) & (P[:, 0] > foot[0] - .09) & (np.abs(P[:, 0] - see.COLS[d["column"]]) < .13) & (P[:, 2] > top + .015) & (P[:, 2] < top + .24) & (P[:, 1] > foot[1] - .08) & (P[:, 1] < foot[1] + .15) & ~(wood & (P[:, 2] < top + .03))
        if best is None or k.sum() > len(best): best = P[k]
    if len(best) < 25: return None
    low = best[best[:, 2] < top + .06]; low = low if len(low) > 12 and name != "bracket" else best
    if name == "bracket": low = best[best[:, 2] > top + .03] if (best[:, 2] > top + .03).sum() > 8 else best; return [float(np.median(low[:, 0])), float(np.percentile(low[:, 1], 10)) + .026, top]
    return [float(.5 * (np.percentile(low[:, 0], 5) + np.percentile(low[:, 0], 95))), float(np.percentile(low[:, 1], 8)) + see.RADIUS[name], top]


def walk_up(bot, foot, shelf, heading=LEFT, side=1):
    """stand in front of a place on a rack (side 1: parts rack, -1: numbered rack)"""
    x, y = foot[0] - side * ASIDE[shelf], foot[1] - side * (AHEAD[shelf] if side > 0 else (.36, .375)[shelf]); w = bot.go(x, y, heading, hold=side < 0); return max(abs(w["x"] - x), abs(w["y"] - y)), w


EDGE = (1.62, 1.74)                                                     # front edge of each shelf: nothing of a part is nearer, my thumb is
WIDE = (.13, .11)                                                        # how far to the right of the part my hand goes in
CHANGES = [(0, 0, 0), (.010, 0, .1), (.018, -.008, .1), (-.008, .008, .1), (.010, -.014, .1), (.022, .006, .1)]      # what I change from try to try: deeper, higher, tighter

MORE = {"filter": [(-.016, .008, .1), (-.008, .020, .1), (-.016, .020, 0), (-.008, .008, -.2), (-.024, .012, .1), (-.008, .008, .2),
                   (-.008, .008, .1, -.010), (-.008, .008, .1, -.018), (0, .008, .1, -.014), (-.008, .008, .1, .008),
                   (0, 0, .1, 0, .020), (0, 0, .1, 0, .035), (-.015, .006, .1, 0, .020), (-.015, .006, .1, 0, .035), (-.025, .006, .1, 0, .035)]}      # further holds for the round filter, in the direction that worked


def options(name): return [(*o, 0, 0)[:5] for o in CHANGES + MORE.get(name, [(-.015, .006, .1, 0, .035)])]                             # deeper, higher, tighter, sideways, following the part while I close


def best_order(bot, name):
    """which hold to try first: what my own memory says worked best for this part"""
    L = bot.recall("grip " + name); score = []
    for i in range(len(options(name))): m = [x["worked"] for x in L if x.get("change") == i]; score.append((sum(m) + 1) / (len(m) + 2) - .001 * i)
    o = sorted(range(len(options(name))), key=lambda i: -score[i])
    if L: bot.note("I remember %d tries with the %s. Best hold so far: number %d, worked %d of %d" % (len(L), name, o[0], sum(x["worked"] for x in L if x.get("change") == o[0]), sum(x.get("change") == o[0] for x in L)))
    return o


def hold_words(name, i): dy, dz, dq, dx, fol = options(name)[i]; return ", ".join(w for w in ("%.0f mm deeper" % (1000 * dy) if dy > 0 else "%.0f mm less deep" % (-1000 * dy) if dy < 0 else "", "%.0f mm higher" % (1000 * dz) if dz > 0 else "%.0f mm lower" % (-1000 * dz) if dz < 0 else "", "tighter" if dq > 0 else "gentler" if dq < 0 else "", "pressed %.0f mm into my palm" % (-1000 * dx) if dx < 0 else "", "my palm following %.0f mm while closing" % (1000 * fol) if fol else "") if w) or "the plain hold"


STEADY = {"filter"}                                                      # parts I approach and close on with the steady arm move


def approach(bot, g):
    """the last centimetres to the part without a jump.  Returns how far my hand is off"""
    bot.nudge(g + [.075, 0, .005], LEFT, .8, tol=.012, extra=.8, calm=True); return bot.nudge(g, LEFT, 1.4, tol=.008, extra=1.5, calm=True)["error"]


def steady_close(bot, g, squeeze, follow):
    """close while my palm goes after the part, my arm steady all the time"""
    g = np.array(g, float)
    for c, a in ((.45, .4), (.7, .7), (.9, 1.)): bot.squeeze(c, g - [a * follow, 0, 0], LEFT, .5)
    g = g - [follow, 0, 0]; bot.squeeze(squeeze, g, LEFT, .7); bot.wait(.2); return held(bot), g


def feels(bot):
    """what my fingers say about the hold: "" when the part lies in my palm with both fingers and the thumb around it, else what is wrong"""
    Z = [bot.sense() for _ in range(3)]; f = np.mean([z["finger_loads"] for z in Z], 0); a = np.mean([z["finger_angles"] for z in Z], 0)
    if f.sum() < HOLDING: return "empty"
    if min(f[3], f[5]) < 1.: return "one finger beside it"              # that finger is closed on air: I hold the part at its edge and it will slide off
    if a[2] > -1.: return "only between my fingertips"                  # my thumb is stretched: the part is not in my palm
    return ""


def close_on(bot, g, squeeze, follow):
    """close; with follow, in three stages with the palm pressing after the part so that it does not walk out to my fingertips"""
    g = np.array(g, float)
    if follow:
        for c, a in ((.45, .4), (.7, .7), (.9, 1.)): bot.close_at(c, g - [a * follow, 0, 0], LEFT, .5)
        g = g - [follow, 0, 0]
    else: bot.close_at(.6, g, LEFT, .4)
    return sum(bot.close_at(squeeze, g, LEFT, .9)["finger_loads"]), g


def held(bot): return sum(bot.sense()["finger_loads"])


def pull_out(bot, side=1):
    """if my hand is over a shelf, bring it straight back out before anything else"""
    z = bot.sense(); h = np.array(z["hand"])
    if side * h[1] > 1.50: bot.reach([h[0], side * 1.42, h[2] + .02], side * LEFT, 1.2, tol=.03, extra=.6)


def back_off(bot, g):
    """open, move the hand out to the right, stay where I stand"""
    bot.grip(0, .6); h = np.array(bot.sense()["hand"]); bot.reach([max(h[0], g[0]) + .10, g[1] - .02, g[2] + .01], LEFT, .8, tol=.02, extra=.5)


def pick(bot, name, tries=6, start=False, only=None):
    """stay at the shelf until I hold the part.  Returns (True, how) or (False, what went wrong in every try)"""
    d = bot.memory["parts"][name]; h = d["shelf"]; hz, squeeze = HOLD[name]; story = []; foot = bot.memory["foot"] if start else None; beside = start; walks = 0; n = 0; order = [only] if only is not None else best_order(bot, name); learn = lambda ok, text, i, **f: bot.remember("grip " + name, text, worked=ok, change=i, **f); bot.note("I go for the %s" % name)
    while n < tries and walks < 5:
        if not beside:                                                   # walk up (again) and bring the hand beside it
            walks += 1; pull_out(bot); bot.tuck(); off, w = walk_up(bot, d["foot"], h)
            if off > .07: story.append("walk %.0f mm off" % (1000 * off)); bot.note("I stand %.0f mm off, I walk up again" % (1000 * off)); continue
            foot, c = close_look(bot, name, d)
            if foot is None:
                story.append("not seen (%d points)" % c); bot.look("missing_" + name)
                if walks > 1: bot.note("Twice I looked and it is not on the shelf. I look down and around instead of gripping air"); break
                bot.note("I cannot see it from here, I walk up again"); continue
            g = np.array(foot) + [0, 0, hz]; bot.grip(0, .1); a = bot.swing(g + [.11, -.18, .03], LEFT + IN, 1.6); e = bot.reach(g + [WIDE[h], -.01, .01], LEFT, 1.2, tol=.015)["error"]
            if e > .03: e = bot.reach(g + [WIDE[h], -.01, .01], LEFT, .8, tol=.015, extra=2.)["error"]
            if e > .03: z = bot.sense(); bot.bookmark("short_" + name); story.append("beside %.0f mm off, planned %.0f, aim-hand %s, part-me %.2f %.2f, heading %.2f, lean %.0f" % (1000 * e, 1000 * a["planned_error"], np.round(g + [WIDE[h], -.01, .01] - z["hand"], 3).tolist(), foot[0] - z["x"], foot[1] - z["y"], z["heading"], z["lean_deg"])); bot.note("My hand stays %.0f mm short from here, I take a new stand" % (1000 * e)); continue
            beside = True; bot.memory["foot"] = foot; (bot.bookmark("beside_" + name) if n == 0 else None)
        s = look_again(bot, name, d, foot)
        if s is None:                                                    # RULE: I never close my hand on something I do not see
            bot.note("I do not see the %s here. I take my hand out of the way and look properly" % name); back_off(bot, [foot[0], foot[1], foot[2] + hz]); pull_out(bot); bot.tuck(); beside = False; bot.look("missing_" + name); s, c = close_look(bot, name, d)
            if s is None: walks = 9; story.append("gone from the shelf"); bot.note("The shelf is empty here. I look down and around instead of gripping air"); break
            d["foot"] = [*s[:2], d["foot"][2]]; continue
        if name in STEADY: s = circle_look(bot, name, d, s) or s
        if np.hypot(s[0] - foot[0], s[1] - foot[1]) < (.05 if n == 0 else .15): foot = s
        i = order[n]; dy, dz, dq, dx, fol = options(name)[i]; n += 1; g = np.array(foot) + [dx, dy, hz + dz]; bot.memory["foot"] = foot; steady = name in STEADY
        if steady:
            e = approach(bot, g)
            if e > .02:                                                  # RULE: my hand is not there, so I do not close it: that only knocks the part over
                n -= 1; story.append("hand %.0f mm off, not closed" % (1000 * e)); bot.note("My hand is %.0f mm off. I do not close, I take a new stand" % (1000 * e)); back_off(bot, g); beside = False; continue
            f, g = steady_close(bot, g, min(1.3, squeeze + dq), fol); bad = feels(bot)
            if bad and bad != "empty":
                learn(False, "The %s: %s with %s. I opened before lifting." % (name, bad, hold_words(name, i)), i, where="feel", load=f, off=e); story.append("felt: " + bad); bot.note("Try %d: %s. That will slip, I open and grip again" % (n, bad)); back_off(bot, g); continue
        else: bot.reach(g + [.075, 0, .005], LEFT, .6, tol=.015, extra=.6); e = bot.reach(g, LEFT, 1., tol=.008)["error"]; f, g = close_on(bot, g, min(1.3, squeeze + dq), fol)
        bot.bookmark("gripped_" + name)
        if f < HOLDING: learn(False, "The %s: my hand closed on nothing with %s, it ended %.0f mm off." % (name, hold_words(name, i), 1000 * e), i, where="empty", load=f, off=e); story.append("grip empty, hand %.0f mm off" % (1000 * e)); bot.bookmark("empty_" + name); bot.note("Try %d: nothing in my hand. I open, look again and correct" % n); back_off(bot, g); continue
        bot.reach(g + [0, 0, .015], LEFT, .5, tol=.01, extra=.4); bot.wait(.3); f1 = held(bot)
        if f1 < HOLDING: learn(False, "The %s: I had it (load %.1f) with %s, but it slipped at the first small lift. Next time a different hold." % (name, f, hold_words(name, i)), i, where="small lift", load=f, off=e); story.append("slipped at 15 mm, load %.1f" % f); bot.note("Try %d: it slips after 1.5 cm. I set it down, change my hold and try again" % n); back_off(bot, g); continue
        bot.reach(g + [0, 0, .07], LEFT, .8, tol=.02, extra=.3, roll=PALM_UP); f2 = held(bot)
        if f2 < HOLDING: learn(False, "The %s: it slipped halfway up with %s, load was %.1f." % (name, hold_words(name, i), f1), i, where="lift", load=f1, off=e); story.append("slipped at 70 mm, load %.1f %.1f" % (f, f1)); bot.note("Try %d: it slipped higher up. I look where it went" % n); back_off(bot, g); continue
        bot.reach(g + [0, -.21, .10], LEFT + IN, 1.4, tol=.03, extra=.3, roll=PALM_UP); bot.tuck(roll=LEVEL, level=SINK.get(name, 0.)); bot.wait(1.2); f3 = held(bot)
        if f3 < HOLDING: learn(False, "The %s: it slipped while I pulled back with %s, load was %.1f." % (name, hold_words(name, i), f2), i, where="pull back", load=f2, off=e); story.append("slipped pulling back, load %.1f %.1f %.1f" % (f, f1, f2)); bot.note("Try %d: I lost it on the way to my chest" % n); beside = False; continue
        learn(True, "The %s: %s holds all the way to my chest, load %.1f." % (name, hold_words(name, i), f3), i, where="chest", load=f3, off=e); bot.memory["held"] = dict(name=name, dz=float(g[2] - foot[2]), rel=[-.02, -.03]); bot.bookmark("holding_" + name); bot.note("Try %d: I hold the %s" % (n, name)); return True, "try %d, stand %d, load %.1f" % (n, walks, f3), story
    return False, story
