"""Can a general G1 tracker do KungfuBot's kicks and horse stances?  Feed PBHC's retargeted example motions (CC BY-NC 4.0, research test only) to the
ProtoMotions tracker and measure fall / joint error / how high the foot actually lifts compared with the reference.
Run: .venv/bin/python -m teach.pbhc_test [name ...]"""
import os, sys
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R, Slerp
from teach.safe_pickle import load_joblib
from teach import pm_tracker as PM

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def load_motion(name):
    d = load_joblib(os.path.join(ROOT, "third_party", "pbhc_examples", "motion", name + ".pkl")); m = d[list(d.keys())[0]]
    fps = float(m["fps"]); n = len(m["dof"]); t = np.arange(n) / fps; t50 = np.arange(0, t[-1], 0.02)
    dof23 = np.stack([np.interp(t50, t, m["dof"][:, j]) for j in range(23)], 1)
    rt = np.stack([np.interp(t50, t, m["root_trans_offset"][:, j]) for j in range(3)], 1)
    q = Slerp(t, R.from_quat(m["root_rot"]))(t50)
    d29 = np.zeros((len(t50), 29)); d29[:, 0:15] = dof23[:, 0:15]; d29[:, 15:19] = dof23[:, 15:19]; d29[:, 22:26] = dof23[:, 19:23]
    return d29, rt, q


def ref_foot_height(t, d29, rt, q):
    m, d = t.m, mujoco.MjData(t.m); lf, rf = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id; out = np.zeros((len(d29), 2))
    for k in range(len(d29)):
        d.qpos[:] = 0; d.qpos[0:3] = rt[k]; d.qpos[3:7] = q[k].as_quat()[[3, 0, 1, 2]]; d.qpos[7:] = d29[k]; mujoco.mj_kinematics(m, d); out[k] = [d.xpos[lf][2], d.xpos[rf][2]]
    return out


def main(names):
    t = PM.PMTracker()
    for name in names:
        d29, rt, q = load_motion(name)
        if os.environ.get("FOOTFIX"):
            from teach import footfix as FF; d29, info = FF.FootFix(t.m).correct(d29); print("  footfix:", FF.summary(info))
        yaw0 = q[0].as_euler("zyx")[0]; q = R.from_euler("z", -yaw0) * q                     # robot starts facing +x
        lead, tail, blend = 100, 50, 50
        ref = np.concatenate([np.tile(PM.DEFAULT, (lead, 1)), d29, np.tile(d29[-1], (tail, 1))])
        for i in range(blend):   # ease from the default stand into the first motion frame
            a = (i + 1) / blend; a = a * a * (3 - 2 * a); ref[lead + i] = (1 - a) * PM.DEFAULT + a * d29[i]
        qs = np.concatenate([np.tile(q[0].as_quat(), (lead, 1)), q.as_quat(), np.tile(q[-1].as_quat(), (tail, 1))]); qs_w = qs[:, [3, 0, 1, 2]]
        # reference root (upright, +x facing) for the foot-height comparison
        rts = np.concatenate([np.tile(rt[0], (lead, 1)), rt, np.tile(rt[-1], (tail, 1))]); rts[:, :2] -= rt[0, :2]
        r = t.run(ref, root_quat_wxyz=qs_w); n = len(r["actual"]); sl = slice(lead + blend, n)
        refh = ref_foot_height(t, ref, rts, R.from_quat(qs)); rh = refh[:n][sl]
        # actual foot heights
        m, dd = t.m, mujoco.MjData(t.m); lf, rf = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
        # re-run to read feet (cheap): track with hook
        feet = []
        def hook(k, tt, m_, d_): feet.append([d_.xpos[lf][2], d_.xpos[rf][2]])
        t.run(ref, hook=hook, root_quat_wxyz=qs_w); ah = np.array(feet)[sl]
        lift_ref = (rh.max(0) - rh.min(0)); lift_act = (ah.max(0) - ah.min(0))
        err = np.degrees(np.abs(r["actual"][sl] - ref[:n][sl])); legs, arms = list(range(12)), list(range(15, 19)) + list(range(22, 26))
        print("%-18s %3.1fs | fell=%s tilt %.0f deg | joint err legs %.1f arms %.1f deg | foot lift ref/actual: L %.0f/%.0f cm, R %.0f/%.0f cm | knee flex err %.0f deg" % (
            name, len(d29) * 0.02, r["fell"], r["tilt_deg"].max(), err[:, legs].mean(), err[:, arms].mean(), 100 * lift_ref[0], 100 * lift_act[0], 100 * lift_ref[1], 100 * lift_act[1], np.degrees(np.abs(r["actual"][sl][:, [3, 9]] - ref[:n][sl][:, [3, 9]])).mean()))


if __name__ == "__main__":
    main(sys.argv[1:] or ["Horse-stance_pose", "Horse-stance_punch", "Roundhouse_kick", "Side_kick", "Hooks_punch", "Bruce_Lee_pose"])
