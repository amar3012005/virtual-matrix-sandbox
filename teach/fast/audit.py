"""Second opinion on the judge: replays the recorded motion of the last set and works out, from positions alone, how long the ball was really up in the hand and what broke each hold."""
import json, os, collections, numpy as np, mujoco
import teach.rax_pick.env as E
from teach.fast.lane import WALL


def audit():
    J = json.load(open(os.path.join(WALL, "wall.json"))); m = E.build(); d = mujoco.MjData(m); g = m.geom("ball").id; bb = m.body("ball").id; tb = m.body("table").id; w = 9 + m.nq; out = []
    for j in J["jobs"]:
        A = np.fromfile(os.path.join(WALL, "%s_%d_%d.bin" % (J["id"], j["slot"], j["turn"])), "<f4").reshape(-1, w)
        for n in sorted({int(a[8]) for a in A if a[8] > 0}):
            B = A[A[:, 8] == n]; up = best = 0; why = collections.Counter(); peak = -1; ph = 0
            for a in B:
                m.body_pos[tb] = [a[4], 0, a[5]]; d.qpos[:] = a[9:]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d); z = d.xpos[bb][2] - E.BALL_R - a[5]; peak = max(peak, z); hand = False; other = []
                for c in d.contact[:d.ncon]:
                    if g in (c.geom1, c.geom2):
                        o = m.body(m.geom_bodyid[c.geom2 if c.geom1 == g else c.geom1]).name
                        if "_hand_" in o or "wrist" in o: hand = True
                        else: other.append(o)
                up = up + 1 if z > .10 and hand else 0; best = max(best, up)      # ball clearly up and in the hand, whatever else it touches
                if ph > 0 and a[1] == 0: why["touched " + other[0] if other else "ball below 10 cm" if z <= .101 else "no contact for a moment" if not hand else "other"] += 1
                ph = a[1]
            out.append(dict(slot=j["slot"], turn=j["turn"], grab=n, judge=bool(B[-1][3]), judge_s=round(float(B[:, 1].max()) / 50, 2), seen_s=round(best / 25, 2), peak=round(100 * float(peak), 1), end_up=bool(B[-1][1] > 0), t0=round(float(B[0][0]), 1), t1=round(float(B[-1][0]), 1), why=dict(why)))
    return out


if __name__ == "__main__":
    R = audit()
    for r in R:
        if not r["judge"]: print("robot %2d table %d grab %d | judge best %.2f s, seen %.2f s, peak %5.1f cm | %5.1f to %5.1f s%s | %s" % (r["slot"] + 1, r["turn"] + 1, r["grab"], r["judge_s"], r["seen_s"], r["peak"], r["t0"], r["t1"], " STILL HOLDING AT THE END" if r["end_up"] else "", r["why"]))
    print("grabs %d, judge says held %d; ball up in the hand 2 s or more: %d" % (len(R), sum(r["judge"] for r in R), sum(r["seen_s"] >= 2 for r in R)))
