"""(the table is moved away: a bump is not in the predictor's model) Is the ball robot's sense of itself right?  Stand, then swing an arm; compare the estimate with the simulator's truth.   python -m teach.fast.senses_check"""
import mujoco, numpy as np, time


class NoCamera:
    def __init__(self, *a, **k): pass
    def enable_depth_rendering(self): pass


mujoco.Renderer = NoCamera
import teach.rax_pick.env as E
from teach.fast.senses import Senses
from teach.rax.world import minjerk
E.Live = lambda *a, **k: None

if __name__ == "__main__":
    first = True
    for mode, lat in (("full", 2), ("full", 4), ("raw", 4)):
        e = E.PickEnv(); S = Senses(e, mode, lat); S.keep_err = True; t = time.time()
        if first:
            first = False; a, b = e.m, S.nominal; w = lambda m, n: m.body_subtreemass[m.body(n).id]
            print("same joint order", [b.joint(i).name for i in range(1, b.njnt)] == [n + "_joint" for n in E.JOINTS], "| robot mass with hands %.2f kg, filter's model %.2f kg | wrist and hand %.2f vs %.2f kg" % (w(a, "pelvis"), w(b, "pelvis"), w(a, "left_wrist_yaw_link"), w(b, "left_wrist_yaw_link")))
        for seed in (1, 2):
            e.reset(seed); e.m.body_pos[e.tab][0] = 5.; q = E.DEFAULT.copy(); q[15] -= .9; q[18] += .3
            e._run(np.hstack([np.vstack([minjerk(E.DEFAULT, q, 60), np.tile(q, (60, 1)), minjerk(q, E.DEFAULT, 60), np.tile(E.DEFAULT, (320, 1))]), np.zeros((500, 2))]))
            x = np.array(S.err); r = np.sqrt((x ** 2).mean(0))
            print("%-4s %d ms seed %d | fell %s, tilt now %.1f deg | error, late sensors -> after prediction: joints %.2f -> %.2f deg, joint speed %.2f -> %.2f rad/s, body tilt %.2f -> %.2f deg" % (mode, lat * 5, seed, e.fell, e.tilt(), r[0], r[3], r[1], r[4], r[2], r[5]), flush=True)
        print("   %.0f s" % (time.time() - t))
