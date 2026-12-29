"""An open room for restacking car parts: a left wall with a parts rack, a right wall with numbered slots, both with a shelf at the robot's pelvis and one at its shoulder.  World: the robot starts at the origin facing +x, left wall at +y, right wall at -y.
layout(seed) decides which part lies where and which number and part each slot asks for; dress(m, L) paints the number plates, stock(m, qpos, L) puts the parts on the left rack."""
import os, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from teach.pm_tracker import DT, SUB, ROOT
from teach.rax_pick.env import XML, FOVY
from teach.restack import parts as P
OUT = os.path.join(ROOT, "teach/out/restack"); TEX = os.path.join(OUT, "tex"); G = mujoco.mjtGeom
NAMES = [c[0] for c in P.CAR]; TALL = [c[3] for c in P.CAR]; KG = [c[2] for c in P.CAR]; PARTS = ["ball", "part_1", "part_2", "part_3", "part_4"]      # body names ("ball" only because the pick-up code we reuse looks for it)
JOINT = ["ball_free"] + ["part_%d_free" % p for p in range(1, 5)]
WALL_Y = 2.0; FRONT = 1.62; HIGH = (.78, 1.12); FACE = (FRONT, FRONT + .12)       # shelf tops (pelvis, shoulder); y of the front edge of each shelf: the upper one is set back so the arms reach under it
COLX = (-.5, 0., .5); SLOTS = [(x, h) for h in (0, 1) for x in COLX]              # slot k: column x, shelf h; numbered 1..6 on the right wall
INNER = .062                                                                     # half opening of a slot tray
EYES_FOV = 75.                                                                   # second head camera, level: the G1's own one points 48 deg down and cannot see the shoulder shelf


def plate(n, k):
    """number + side view of the part that belongs here"""
    f = os.path.join(TEX, "c_%d_%s.png" % (n, "none" if k is None else k))
    if not os.path.exists(f):
        os.makedirs(TEX, exist_ok=True); im = Image.new("RGB", (512, 256), (247, 246, 240)); d = ImageDraw.Draw(im); d.rectangle([4, 4, 507, 251], outline=(25, 35, 50), width=10); font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 210); d.text((130, 126), str(n), font=font, fill=(20, 28, 42), anchor="mm")
        if k is not None: P.drawing(d, k, (375, 128), 210)
        im.rotate(180).save(f)
    return f


def layout(seed):
    r = np.random.default_rng(seed); spot = r.permutation(6)[:5]; want = [None] * 6
    for part, slot in enumerate(r.permutation(6)[:5]): want[slot] = part
    return dict(seed=seed, at=[int(v) for v in spot], want=want, jitter=r.uniform(-.012, .012, (5, 2)), turn=r.uniform(-.3, .3, 5))      # at[p]: left section of part p; want[s]: part that slot s asks for (None = stays empty)


def place(i): x, h = SLOTS[i]; return x, FACE[h] + .07, HIGH[h]      # centre of section or slot i (x, distance from the middle, shelf top)


def build():
    s = mujoco.MjSpec.from_file(XML); w = s.worldbody; wood, steel, dark = [.80, .66, .48, 1], [.33, .38, .46, 1], [.93, .62, .10, 1]; box = G.mjGEOM_BOX
    for y in (-1, 1): w.add_light(pos=[0, -.9 * y, 3.], dir=[0, .75 * y, -.66], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[.42, .42, .42], specular=[.05, .05, .05], castshadow=False)
    for g, y in (("left", 1), ("right", -1)):
        w.add_geom(name="wall_" + g, type=box, size=[1.25, .03, .95], pos=[0, y * (WALL_Y + .03), .95], rgba=[.80, .83, .86, 1] if y > 0 else [.72, .80, .88, 1])
        b = w.add_body(name="table" if y > 0 else "rack_right")
        for h in (0, 1):
            dep = (WALL_Y - FACE[h]) / 2; b.add_geom(name="shelf_%s_%d" % (g, h), type=box, size=[.78, dep, .012], pos=[0, y * (FACE[h] + dep), HIGH[h] - .012], rgba=wood, friction=[.9, .01, .001]); b.add_geom(type=box, size=[.78, .006, .016], pos=[0, y * (FACE[h] - .006), HIGH[h] - .016], rgba=steel)
        for x in (-.79, .79): b.add_geom(type=box, size=[.014, .014, .74], pos=[x, y * (WALL_Y - .02), .74], rgba=steel); b.add_geom(type=box, size=[.014, .014, .38], pos=[x, y * (FRONT + .02), .38], rgba=steel)
        for i, (x, h) in enumerate(SLOTS):
            cx, cy, z = place(i)
            if y < 0:
                t = INNER + .004
                for dx, dy, a, c in ((t, 0, .004, INNER + .008), (-t, 0, .004, INNER + .008), (0, t, INNER, .004), (0, -t, INNER, .004)): b.add_geom(type=box, size=[a, c, .005], pos=[x + dx, -cy + dy, z + .005], rgba=dark)
                b.add_geom(name="plate_%d" % i, type=box, size=[.13, .065, .003], pos=[x, -(WALL_Y - .006), z + .255], quat=[.7071068, -.7071068, 0, 0], contype=0, conaffinity=0, rgba=[1, 1, 1, 1])      # its own z points into the room
            else: b.add_geom(type=box, size=[.003, (WALL_Y - FACE[h]) / 2 - .01, .03], pos=[x + .25, (WALL_Y + FACE[h]) / 2, z + .03], rgba=steel)
    for n in range(1, 7):
        for k in [None, 0, 1, 2, 3, 4]: name = "p_%d_%s" % (n, k); s.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=plate(n, k)); t = s.add_material(name=name, specular=.1, emission=.25); t.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    for p in range(5): b = w.add_body(name=PARTS[p], pos=[p, 5, .5]); b.add_freejoint(name=JOINT[p]); P.add(b, G, p)
    tor = s.body("torso_link"); p = 0.8307767239493009; cam = lambda n, p, at, fov: tor.add_camera(name=n, pos=at, xyaxes=[0, -1, 0, np.sin(p), 0, np.cos(p)], fovy=fov)
    cam("head", p, [.0576235, .01753, .42987], FOVY); cam("eyes", .10, [.075, 0, .47], EYES_FOV)
    m = s.compile(); m.opt.timestep = DT / SUB; m.vis.global_.offwidth, m.vis.global_.offheight = 1600, 1000
    for i in range(m.ngeom):
        if "_hand_" in m.body(m.geom_bodyid[i]).name and m.geom_contype[i]: m.geom_condim[i] = 6; m.geom_friction[i] = [1., .01, .002]
    return m


def dress(m, L):
    for i in range(6): m.geom_matid[m.geom("plate_%d" % i).id] = m.material("p_%d_%s" % (i + 1, L["want"][i])).id


def stock(m, qpos, L):
    for p, i in enumerate(L["at"]): x, y, z = place(i); a = m.joint(JOINT[p]).qposadr[0]; t = L["turn"][p] / 2; qpos[a:a + 7] = [x + L["jitter"][p, 0], y + L["jitter"][p, 1], z + .001, np.cos(t), 0, 0, np.sin(t)]
