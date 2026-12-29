"""Five car parts built from simple solids: different size, weight and balance.  Each piece: (kind, size, centre (x, y, z above the part's foot), colour, share of the weight, solid).  Solid pieces touch things; the others are looks only."""
import numpy as np
STEEL, DARK, ALU, BLACK, YEL, RED, BLUE = (.62, .65, .70), (.24, .26, .30), (.80, .82, .85), (.10, .10, .12), (.96, .76, .10), (.80, .16, .14), (.13, .36, .72)
PI = np.pi


def _filter():      # oil filter: medium, even
    return [("cyl", (.037, .045), (0, 0, .057), RED, .8, 1), ("cyl", (.035, .006), (0, 0, .006), BLACK, .1, 1), ("cyl", (.030, .004), (0, 0, .106), RED, .1, 1), ("cyl", (.0375, .009), (0, 0, .060), (.95, .95, .93), 0, 0)] + [("box", (.0385, .003, .012), (0, 0, .088), (.60, .10, .10), 0, 0, PI * k / 6) for k in range(6)]


def _piston():      # crown at the foot, rod standing up: all the weight is low
    return [("cyl", (.036, .026), (0, 0, .026), ALU, .75, 1), ("box", (.012, .007, .036), (0, 0, .088), STEEL, .15, 1), ("tube", (.017, .010), (0, 0, .135), STEEL, .10, 1), ("tube", (.009, .0105), (0, 0, .135), BLACK, 0, 0)] + [("cyl", (.0365, .0015), (0, 0, z), DARK, 0, 0) for z in (.012, .020, .028)]


def _gear():        # shaft with a gear: small to hold, heavy
    return [("cyl", (.030, .008), (0, 0, .008), STEEL, .20, 1), ("cyl", (.0145, .075), (0, 0, .090), ALU, .30, 1), ("cyl", (.034, .012), (0, 0, .040), DARK, .50, 1)] + [("box", (.041, .0045, .011), (0, 0, .040), DARK, 0, 0, PI * k / 8) for k in range(8)]


def _shock():       # tall, top-heavy: tips over first
    return [("cyl", (.030, .007), (0, 0, .007), BLACK, .10, 1), ("cyl", (.021, .046), (0, 0, .060), BLUE, .30, 1), ("cyl", (.010, .040), (0, 0, .140), ALU, .15, 1), ("cyl", (.029, .010), (0, 0, .186), BLACK, .45, 1)] + [("cyl", (.030, .0032), (0, 0, z), YEL, 0, 0) for z in np.linspace(.108, .168, 6)]


def _bracket():     # small, light, weight to one side
    return [("box", (.036, .026, .005), (0, 0, .005), STEEL, .35, 1), ("box", (.006, .026, .040), (-.030, 0, .050), STEEL, .60, 1), ("box", (.018, .004, .012), (-.010, 0, .020), DARK, .05, 1), ("cyl", (.007, .0055), (.016, .0, .0055), BLACK, 0, 0)]


#        name             pieces      kg   height
CAR = [("oil filter", _filter(), .40, .110), ("piston", _piston(), .55, .152), ("gear shaft", _gear(), .90, .165), ("shock absorber", _shock(), .75, .196), ("bracket", _bracket(), .18, .090)]


def add(body, G, k):
    name, pieces, kg, _ = CAR[k]
    for i, p in enumerate(pieces):
        kind, size, pos, col, share, solid = p[:6]; a = p[6] if len(p) > 6 else 0.; q = [np.cos(a / 2), 0, 0, np.sin(a / 2)] if kind != "tube" else [.7071068, .7071068, 0, 0]
        body.add_geom(name="ball" if k == 0 and i == 0 else "car_%d_%d" % (k, i), type=G.mjGEOM_BOX if kind == "box" else G.mjGEOM_CYLINDER, size=[*size, 0][:3], pos=pos, quat=q, rgba=[*col, 1], mass=kg * share, contype=int(solid), conaffinity=int(solid), condim=6, friction=[1., .01, .002])


def drawing(d, k, c, h):
    """side view on a number plate: centre c, height h in pixels for a 20 cm part"""
    s = h / .20; name, pieces, _, tall = CAR[k]; y0 = c[1] + tall * s / 2
    for p in sorted(pieces, key=lambda p: p[5] == 0):
        kind, z, x, r, g = p[0], p[1], p[2], p[1][0], int(255 * np.mean(p[3]) * .62)
        if kind == "tube": d.ellipse([c[0] + (x[0] - r) * s, y0 - (x[2] + r) * s, c[0] + (x[0] + r) * s, y0 - (x[2] - r) * s], fill=(g, g, g + 8), outline=(10, 14, 22), width=2)
        else: hz = z[1] if kind == "cyl" else z[2]; d.rectangle([c[0] + (x[0] - r) * s, y0 - (x[2] + hz) * s, c[0] + (x[0] + r) * s, y0 - (x[2] - hz) * s], fill=(g, g, g + 8), outline=(10, 14, 22), width=2)
