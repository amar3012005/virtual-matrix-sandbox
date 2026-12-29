"""A part fell: look for it, go to it, bend down, pick it up.  Never close my hand on a place where I do not see the part."""
import math, numpy as np, see, grasp
STAND = (.38, .30)                                                      # the part lies this far ahead and to my right when I am bent down
BIAS = (.12, .035)                                                     # bending down moves my hips this far back and to the left: measured in 13 bends, always the same, so I plan for it
TALL = {"filter": .110, "piston": .152, "gear": .165, "shock": .196, "bracket": .090}
WAYS = [(.01, .018), (.04, .018), (.04, .0), (.01, .0)]                       # what I change from grip to grip: further ahead, height above the middle of the part


def things(bot, shots, near=None, clear=.19):
    """points of a thing lying on the floor (room position, colour)"""
    w = bot.sense(); hand = np.array(w["hand"]); A, K = [], []
    for s in shots:
        P, C = see.cloud(bot, s, (0, 480), (0, 640), 4)
        if not len(P): continue
        r = np.hypot(P[:, 0] - w["x"], P[:, 1] - w["y"]); k = (P[:, 2] > .018) & (P[:, 2] < .24) & (r < 2.6) & (r > .22) & (np.linalg.norm(P - hand, axis=1) > clear) & (np.abs(P[:, 1]) < 1.62) & (np.abs(P[:, 0]) < 3)
        k &= ~((np.abs(P[:, 1]) > 1.45) & (np.abs(np.abs(P[:, 0]) - .77) < .12))                      # the posts of the racks
        k &= ~((C[:, 2] > 1.25 * C[:, 0]) & (P[:, 2] < .03 + .012 * r * r))                             # floor colour, and no higher than the noise of my eyes at that distance
        A.append(P[k]); K.append(C[k])
    if not A: return None
    P, C = np.concatenate(A), np.concatenate(K)
    if near is not None: k = np.hypot(P[:, 0] - near[0], P[:, 1] - near[1]) < .22; P, C = P[k], C[k]
    if len(P) < 12: return None
    n = [(np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]) < .10).sum() for p in P[::max(1, len(P) // 60)]]; c = P[::max(1, len(P) // 60)][int(np.argmax(n))]; k = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < .17
    return (P[k], C[k]) if k.sum() >= 12 else None


def lie(name, P, C):
    """how the part lies: foot (x, y), direction from its foot to its top, standing upright or not"""
    q = P[:, :2]; m = .5 * (np.percentile(q, 3, 0) + np.percentile(q, 97, 0)); e, V = np.linalg.eigh(np.cov((q - q.mean(0)).T)); a = V[:, 1]; t = (q - m) @ a; lo, hi = np.percentile(t, [2, 98]); m = m + a * (lo + hi) / 2; t = t - (lo + hi) / 2; L = hi - lo; high = np.percentile(P[:, 2], 97); up = high > .085 and high > L + .02
    r, g, b = C.T; end = np.abs(t) > .28 * L; side = t > 0; wide = lambda k: np.ptp(np.percentile((q[k] - m) @ V[:, 0], [5, 95])) if k.sum() > 4 else 0
    if name == "shock": k = (b > .25) & (b > 1.8 * r); s = -np.sign(t[k].mean()) if k.sum() > 3 else 1                        # blue is the lower half
    elif name == "filter": k = C.mean(1) < .2; s = -np.sign(t[k].mean()) if k.sum() > 3 else 1                                 # black foot
    else: s = 1 if wide(end & ~side) > wide(end & side) else -1                                                            # the wide end is the foot
    d = a * s; return dict(foot=(m - d * L / 2).tolist(), top=(m + d * L / 2).tolist(), along=math.atan2(d[1], d[0]), upright=bool(up), length=round(float(L), 3), middle=m.tolist())


def look_for(bot, name):
    """look down where I stand, then turn round until I see it; if nothing, look from another place"""
    for place in range(3):
        for k in range(6):
            t = things(bot, [bot.capture("down", "search_%s" % name), bot.capture("front", "search2_%s" % name)])
            if t: h = lie(name, *t); bot.note("I see the %s on the floor at %.2f %.2f, %.1f m away" % (name, *h["middle"], math.hypot(h["middle"][0] - bot.where()["x"], h["middle"][1] - bot.where()["y"]))); return h
            bot.turn(bot.where()["heading"] + math.pi / 3)
        w = bot.where(); a = math.atan2(-w["y"], .9 - w["x"]) if place == 0 else math.atan2(-w["y"], -.9 - w["x"]); bot.note("Not here. I look from another place"); bot.go(w["x"] + .9 * math.cos(a), w["y"] + .9 * math.sin(a), a)
    return None


def stand_by(bot, foot, wish, hz, middle, free=.6):
    """decide where to stand so that the hold of the part lies in reach of my right hand; my body walks there by itself.  wish: the direction I would like to face, free: how far I may turn away from it.
    Returns the heading I took, or None if the racks leave no room"""
    p = np.array(foot) + hz * np.array([-math.sin(wish), math.cos(wish)]); w = bot.where(); best = None
    for e in np.arange(-free, free + .01, .2):
        h = wish + e; u = np.array([math.cos(h), math.sin(h)]); r = np.array([u[1], -u[0]]); s = p - (STAND[0] - BIAS[0]) * u - (STAND[1] - BIAS[1]) * r
        if abs(s[1]) > 1.25 or abs((s + .45 * u)[1]) > 1.5: continue                                         # keep hips and head clear of the racks
        c = math.hypot(s[0] - w["x"], s[1] - w["y"]) + 1.6 * abs(e)
        if best is None or c < best[0]: best = (c, h, s)
    if best is None: return None
    bot.go(*best[2], best[1], avoid=[(*middle, .42)]); return best[1]


def lay_down(bot, name):
    """in the open: bend, put the part on the floor, let go, stand up"""
    w = bot.where(); a = math.atan2(-w["y"], -w["x"]); bot.go(0, 0, a, hold=True); bot.bend(); w = bot.where(); c, v = math.cos(w["heading"]), math.sin(w["heading"]); at = [w["x"] + STAND[0] * c + STAND[1] * v, w["y"] + STAND[0] * v - STAND[1] * c]
    bot.reach_low([*at, .25], w["heading"], 1.4, tol=.04, extra=.6); bot.reach_low([*at, see.RADIUS[name] + .02], w["heading"], .8, near=True); bot.grip(0, .8); bot.reach_low([*at, .22], w["heading"], .8, tol=.03, extra=.4, near=True); bot.rise(); bot.tuck()


def tip_over(bot, name, m, h):
    """a part standing on its foot: push it near its top, from my right to my left"""
    q = np.array([math.sin(h), -math.cos(h)]); z = .75 * TALL[name]; bot.note("It stands upright. I tip it over first"); bot.reach_low([*(m + .15 * q), .28], h, 1.2, tol=.04, extra=.6); bot.reach_low([*(m + .15 * q), z], h, .7, tol=.02, near=True); bot.reach_low([*(m - .11 * q), z], h, .7, tol=.03, extra=.6, near=True); bot.reach_low([*(m - .05 * q), .28], h, .7, tol=.05, extra=.3, near=True)


def grab(bot, name, o, h, turned, story, n):
    """one grip while I am bent down.  o: how the part lies.  Returns the load on my fingers after a small lift"""
    hz, squeeze = grasp.HOLD[name]; rad = see.RADIUS[name]; k = o["along"] + (math.pi / 2 if turned else -math.pi / 2); y = h + float(np.clip((k - h + math.pi) % (2 * math.pi) - math.pi, -.45, .45)); f = np.array([math.cos(y), math.sin(y)]); fw, dz = WAYS[n % len(WAYS)]
    g = np.array(o["foot"]) + hz * np.array([math.cos(o["along"]), math.sin(o["along"])]) + fw * f; at = lambda z: [g[0], g[1], z]
    bot.reach_low(at(.28), y, 1.4, tol=.04, extra=.8, below=rad + dz); e0 = bot.reach_low(at(.17), y, .8, tol=.012, near=True)["error"]; bot.finish("above", name); bot.capture("front", "beside_floor_" + name); bot.memory["hover"] = dict(g=g.tolist(), y=y); bot.bookmark("hover_" + name); e1 = bot.reach_low(at(rad + .05), y, .6, tol=.012, extra=1., near=True)["error"]; e2 = bot.reach_low(at(rad + dz), y, .5, tol=.01, extra=1.2, near=True)["error"]; bot.finish("down", name)
    bot.grip(.5, .4); bot.grip(.9, .4); bot.grip(min(1.3, squeeze + .1)); bot.finish("grip", name); bot.reach_low(at(.17), y, .8, tol=.03, extra=.4, near=True); bot.finish("lift", name); load = grasp.held(bot); ok = load >= grasp.HOLDING; story.append("grip %d: hand off %.0f %.0f %.0f mm, load %.1f" % (n + 1, 1000 * e0, 1000 * e1, 1000 * e2, load))
    bot.remember("floor " + name, "Bent down over the %s, hand %.0f mm off: %s" % (name, 1000 * e2, "I have it, load %.1f." % load if ok else "my hand closed on nothing."), worked=ok, way=n % len(WAYS)); return load


def pick_up(bot, name, bends=6):
    """returns (True, story) or (False, story)"""
    story = []; hz = grasp.HOLD[name][0]; n = 0; bot.grip(0, .3); bot.tuck()
    for b in range(bends):
        o = look_for(bot, name)
        if o is None: story.append("not found"); return False, story
        bot.finish("find", name, o["middle"]); w = bot.where(); turned = False
        if o["upright"]: h = stand_by(bot, o["middle"], math.atan2(o["middle"][1] - w["y"], o["middle"][0] - w["x"]), 0, o["middle"], 3.1)
        else:                                                            # I face it so that its top is on my left: in my hand it is upright then
            h = stand_by(bot, o["foot"], o["along"] - math.pi / 2, hz, o["middle"])
            if h is None: turned = True; h = stand_by(bot, o["foot"], o["along"] + math.pi / 2, -hz, o["middle"]); bot.note("A rack is in my way on the good side, I take it from the other side")
        if h is None: story.append("no room to stand at %.2f %.2f" % tuple(o["middle"])); return False, story
        seen = o["middle"]; bot.bend(); bot.finish("stand", name); bot.finish("bend", name); have = False
        for again in range(4):                                           # stay down here and keep trying
            t = things(bot, [bot.capture("front", "bent_" + name)], seen); w = bot.where()
            if t is None: story.append("not under me"); break
            o = lie(name, *t); seen = o["middle"]; d = np.array(o["foot"]) + (0 if o["upright"] else hz) * np.array([math.cos(o["along"]), math.sin(o["along"])]) - [w["x"], w["y"]]; ahead, right = float(d @ [math.cos(h), math.sin(h)]), float(d @ [math.sin(h), -math.cos(h)]); bot.note("It lies %.2f m ahead, %.2f m to my right" % (ahead, right))
            if not (.29 < ahead < .48 and .23 < right < .38): story.append("out of reach: ahead %.2f right %.2f" % (ahead, right)); break
            if o["upright"]: tip_over(bot, name, np.array(o["middle"]), h); story.append("tipped it over"); bot.bend(2.); continue
            if abs((o["along"] + (math.pi / 2 if turned else -math.pi / 2) - h + math.pi) % (2 * math.pi) - math.pi) > 1.0: story.append("it lies the wrong way round now"); break
            have = grab(bot, name, o, h, turned, story, n) >= grasp.HOLDING; n += 1
            if have: break
            bot.note("Nothing in my hand. I stay down, look again and try again"); bot.grip(0, .4); bot.bend(2.)
        bot.rise()
        if have:
            bot.finish("rise", name); f = grasp.held(bot); bot.tuck(roll=grasp.PALM_UP); bot.wait(.4); bot.finish("chest", name); f2 = grasp.held(bot); story.append("standing %.1f, chest %.1f" % (f, f2))
            if f2 >= grasp.HOLDING and turned: lay_down(bot, name); story.append("laid it down in the open"); continue
            if f2 >= grasp.HOLDING: bot.memory["held"] = dict(name=name, dz=hz, rel=[-.02, -.03]); bot.bookmark("refound_" + name); bot.note("I have the %s again" % name); return True, story
            bot.remember("floor " + name, "I had the %s from the floor and lost it while standing up." % name, worked=False)
        bot.grip(0, .3); bot.tuck()
    return False, story
