"""My eyes: find and name the parts on the left rack, read the pictures on the right rack."""
import math, numpy as np, cv2
COLS = (-.5, 0., .5); TOP = (.78, 1.12)                                  # section centres and shelf tops, measured with locate()
RADIUS = {"filter": .037, "piston": .036, "gear": .034, "shock": .030, "bracket": .026}
NAMES = list(RADIUS)


def cloud(bot, shot, rows, cols, step=2):
    """room position and colour of the pixels in a window"""
    P, C = [], []
    for v in range(rows[0], rows[1], step):
        for u in range(cols[0], cols[1], step):
            p = bot.locate(shot, u, v)
            if p is not None: P.append(p); C.append(shot["image"][v, u])
    return np.array(P), np.array(C, float) / 255


def name_it(P, C, top):
    """name and foot of the thing made of points P (standing on a shelf of height top)"""
    h = np.percentile(P[:, 2], 98) - top; r, g, b = C.T; red = np.mean((r > .4) & (r > 2 * g) & (r > 2 * b)); blue = np.mean((b > .25) & (b > 1.8 * r)); yellow = np.mean((r > .5) & (g > .4) & (b < .5 * r)); low = P[:, 2] - top < .06; dark = np.mean(C[low].mean(1) < .33) if low.any() else 0
    n = "filter" if red > .3 else "shock" if blue + yellow > .2 else "bracket" if h < .115 else "gear" if dark > .3 else "piston"
    foot = P[low] if low.sum() > 6 else P; x = .5 * (np.percentile(foot[:, 0], 4) + np.percentile(foot[:, 0], 96)); y = np.percentile(foot[:, 1], 10) + RADIUS[n]; return n, [float(x), float(y), top], dict(height=round(float(h), 3), red=round(red, 2), blue_yellow=round(blue + yellow, 2), dark_foot=round(float(dark), 2), points=len(P))


def parts(bot, shot, step=2):
    """{name: dict(foot, section, shelf)} for everything on the left rack"""
    P, C = cloud(bot, shot, (90, 420), (60, 580), step); out = {}; facts = []
    r, g, b = C.T; wood = (r > .3) & (b > .42 * r) & (b < .85 * r) & (g > .68 * r) & (g < .97 * r)
    for h, top in enumerate(TOP):
        for i, x in enumerate(COLS):
            k = (np.abs(P[:, 0] - x) < .13) & (P[:, 2] > top + .012) & (P[:, 2] < top + .24) & (P[:, 1] > 1.6) & (P[:, 1] < 1.90) & ~(wood & (P[:, 2] < top + .045))
            if k.sum() < 12 or np.percentile(P[k, 2], 98) < top + .05: continue
            n, foot, f = name_it(P[k], C[k], top); facts.append((n, i + 3 * h, f))
            if n in out and n in ("gear", "piston"):                    # both grey ones got the same name: the one with the darker foot is the gear shaft
                o = out.pop(n); a, b = (dict(foot=foot, shelf=h, column=i, dark=f["dark_foot"]), o); a, b = (a, b) if a["dark"] > b["dark"] else (b, a); out["gear"], out["piston"] = a, b; continue
            out[n] = dict(foot=foot, shelf=h, column=i, dark=f["dark_foot"])
    return out, facts


PLATE_Z = (1.035, 1.375); MM = 4                                         # plate centres (height); wall picture with 4 mm per pixel


def wall(bot, shot):
    """the right wall seen straight on: darkness, 4 mm per pixel, column 0 at x = +0.8 (my left is right there), row 0 at z = 1.6"""
    A, B = [], []
    for v in range(60, 420, 9):
        for u in range(100, 540, 12):
            p = bot.locate(shot, u, v)
            if p is not None and p[1] < -1.93: A.append([u, v]); B.append([(.8 - p[0]) * 1000 / MM, (1.6 - p[2]) * 1000 / MM])
    H, _ = cv2.findHomography(np.array(A, float), np.array(B, float), cv2.RANSAC, 3.); return 1 - cv2.warpPerspective(shot["image"], H, (400, 200)).astype(float).mean(2) / 255


def pictures(bot, shot):
    """the six pictures, lined up on the black borders of the upper plates"""
    D = wall(bot, shot); w, h = 32, 16; best = (-1, 0, 0)
    at = lambda i, dx, dz: (int(round((.8 - COLS[i % 3]) * 1000 / MM)) + dx, int(round((1.6 - PLATE_Z[i // 3]) * 1000 / MM)) + dz)
    for dx in range(-28, 29):
        for dz in range(-20, 21):
            e = 0
            for i in (3, 4, 5): c, r = at(i, dx, dz); e += D[r - h, c - w:c + w].mean() + D[r + h - 1, c - w:c + w].mean() + D[r - h:r + h, c - w].mean() + D[r - h:r + h, c + w - 1].mean()
            best = max(best, (e, dx, dz))
    out = []
    for i in range(6): c, r = at(i, *best[1:]); q = D[r - 13:r + 14, c + 3:c + 28].copy(); q -= np.percentile(q[14:], 10); q[:14 if i < 3 else 0] = np.nan; out.append(q)
    return out, best[1:]


def read(pics, templates):
    """best one-to-one naming of the six pictures (one is empty): {name: place 0..5} and how clear it was"""
    import itertools
    T = {**templates, "empty": np.zeros((27, 25))}; cost = np.zeros((6, 6)); N = list(T)
    for i, p in enumerate(pics):
        for j, n in enumerate(N): cost[i, j] = min(np.nanmean(np.abs(p[2:-2, 2:-2] - T[n][2 + a:25 + a, 2 + b:23 + b])) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2))
    A = sorted(((sum(cost[i, j] for i, j in enumerate(o)), o) for o in itertools.permutations(range(6)))); return {N[j]: i for i, j in enumerate(A[0][1])}, float(A[1][0] - A[0][0])


def trays(bot, shot, step=2, rows=(0, 480), cols=(0, 640)):
    """centres of the orange frames on the right rack that I can see whole enough: {place 0..5: (x, y, points)}"""
    P, C = cloud(bot, shot, rows, cols, step); r, g, b = C.T; k = (r > .55) & (g > .3 * r) & (g < .78 * r) & (b < .25 * r); P = P[k]; out = {}
    for i in range(6):
        t = P[(np.abs(P[:, 0] - COLS[i % 3]) < .13) & (np.abs(P[:, 2] - TOP[i // 3] - .01) < .035) & (P[:, 1] < -1.58)] if len(P) else P
        if len(t) > 25: out[i] = (float(.5 * sum(np.percentile(t[:, 0], [3, 97]))), float(.5 * sum(np.percentile(t[:, 1], [3, 97]))), len(t), [round(float(np.ptp(np.percentile(t[:, j], [3, 97]))), 3) for j in (0, 1)])
    return out
