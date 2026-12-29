"""Plain-assert tests: skill extraction from a synthetic punch + generic arm discovery + IK retargeting on 4 robots.
Run from project root:  .venv/bin/python -m teach.test_retarget
"""
from __future__ import annotations

import glob
import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from teach.retarget import discover_arms, retarget, default_qpos, root_body
from teach.skill import extract_skill, load_skill, save_skill

ROOT = Path(__file__).resolve().parent.parent
ROBOTS = {
    "g1": "third_party/menagerie_extra/unitree_g1/g1.xml",
    "h1": "third_party/menagerie_extra/unitree_h1/h1.xml",
    "apollo": "third_party/menagerie_extra/apptronik_apollo/apptronik_apollo.xml",
    "t1": "third_party/menagerie_extra/booster_t1/t1.xml",
}


# ------------------------------------------------------------------------------ synthetic File-1 motion
def _minjerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def make_synthetic_punch(path, fps=30.0, seed=0):
    """Right jab toward the camera. Body coords (f,l,u) relative to the right shoulder, converted to MediaPipe world axes
    (x = l, y = -u, z = -f; person faces the camera) with hip-centred origin."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 2.0, 1 / fps)
    upper, fore = 0.30, 0.27
    guard = np.array([0.20, 0.06, 0.05])
    windup = np.array([0.12, 0.05, 0.04])
    strike = np.array([0.53, 0.08, 0.02])
    w = np.tile(guard, (len(t), 1))
    for i, tt in enumerate(t):
        if tt < 0.5:
            p = guard
        elif tt < 0.65:
            p = guard + (windup - guard) * _minjerk((tt - 0.5) / 0.15)
        elif tt < 0.80:
            p = windup + (strike - windup) * _minjerk((tt - 0.65) / 0.15)
        elif tt < 0.88:
            p = strike
        elif tt < 1.15:
            p = strike + (guard - strike) * _minjerk((tt - 0.88) / 0.27)
        else:
            p = guard
        w[i] = p
    Sr = np.array([0.0, -0.18, 0.45])  # right shoulder in (f,l,u) hip-centred
    Sl = np.array([0.0, 0.18, 0.45])
    pole = np.array([0.0, -0.3, -1.0])

    def elbow(S, W):
        v = W - S
        d = np.linalg.norm(v)
        u = v / d
        a = (upper**2 - fore**2 + d**2) / (2 * d)
        h = np.sqrt(max(upper**2 - a**2, 0))
        p = pole - (pole @ u) * u
        return S + a * u + h * p / np.linalg.norm(p)

    Wr = Sr + w
    Er = np.array([elbow(Sr, x) for x in Wr])
    El = np.tile(Sl + np.array([0.0, 0.03, -0.30]), (len(t), 1))
    Wl = np.tile(Sl + np.array([0.05, 0.03, -0.55]), (len(t), 1))

    def mp(fl):  # (f,l,u) -> mediapipe (x=l, y=-u, z=-f)
        return np.stack([fl[..., 1], -fl[..., 2], -fl[..., 0]], axis=-1)

    kp = np.zeros((len(t), 33, 4), np.float32)
    kp[:, :, 3] = 1.0
    def put(i, fl):
        kp[:, i, :3] = mp(np.broadcast_to(fl, (len(t), 3)) if np.ndim(fl) == 1 else fl)
    put(0, np.array([0.05, 0, 0.62]))
    put(11, Sl); put(12, Sr); put(13, El); put(14, Er); put(15, Wl); put(16, Wr)
    put(23, np.array([0, 0.1, 0.0])); put(24, np.array([0, -0.1, 0.0]))
    kp[:, :, :3] += rng.normal(0, 0.002, kp[:, :, :3].shape).astype(np.float32)
    np.savez(path, fps=fps, t=t, kpw=kp, source="synthetic", windows=np.zeros((0, 2)), quality=json.dumps({"synthetic": True}))
    return dict(arm_len=upper + fore, peak_reach=float(np.max(np.linalg.norm(w, axis=1))), strike_t=(0.65, 0.8))


# ------------------------------------------------------------------------------ independent FK (plain mujoco)
def fk_wrist_base(model, chain, q_arm):
    d = mujoco.MjData(model)
    d.qpos[:] = default_qpos(model)
    root = root_body(model)
    mujoco.mj_forward(model, d)
    Rb, pb = d.xmat[root].reshape(3, 3).copy(), d.xpos[root].copy()
    out = []
    for q in q_arm:
        d.qpos[:] = default_qpos(model)
        for a, v in zip(chain.qpos_adr, q):
            d.qpos[a] = v
        mujoco.mj_forward(model, d)
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, chain.wrist_body)
        w = d.xpos[b] + d.xmat[b].reshape(3, 3) @ chain.wrist_offset_local
        out.append(Rb.T @ (w - pb))
    return np.array(out)


def main():
    tmp = Path(tempfile.mkdtemp())
    # ---------------- (A) skill extraction
    npz = tmp / "motion_synth_jab.npz"
    truth = make_synthetic_punch(npz)
    sk = extract_skill(npz, name="synth_jab", save=False)
    print("SKILL synthetic: side=%s arm_len=%.3f (true %.3f) peak_reach_ratio=%.3f (true %.3f) T=%d duration=%.2fs window=%s peak_speed=%.2f armlens/s"
          % (sk["side"], sk["human_arm_len_m"], truth["arm_len"], sk["peak_reach_ratio"], truth["peak_reach"] / truth["arm_len"],
             len(sk["wrist_rel"]), sk["duration_s"], np.round(sk["window_s"], 2).tolist(), sk["peak_wrist_speed_armlens_per_s"]))
    assert sk["side"] == "right" and sk["fps"] == 50 and sk["label"] == "punch"
    assert abs(sk["human_arm_len_m"] - truth["arm_len"]) < 0.02
    wr = np.array(sk["wrist_rel"]); er = np.array(sk["elbow_rel"])
    assert wr.shape == er.shape and wr.shape[1] == 3
    assert abs(wr[:, 0].max() - 0.53 / truth["arm_len"]) < 0.08, wr[:, 0].max()  # forward peak ~ strike distance
    assert wr[:, 0].max() > 0.8 and abs(np.argmax(wr[:, 0]) / 50 + sk["window_s"][0] - 0.8) < 0.2
    assert wr[0, 0] < 0.5 * wr[:, 0].max() and wr[-1, 0] < 0.5 * wr[:, 0].max()          # starts/ends near guard (wind-up + recovery included)
    assert 0.7 < sk["window_s"][1] - sk["window_s"][0] < 1.4   # true motion spans 0.5..1.15 s
    assert abs(sk["peak_reach_ratio"] - truth["peak_reach"] / truth["arm_len"]) < 0.06
    assert np.all(np.abs(np.linalg.norm(er, axis=1) - 0.30 / 0.57) < 0.06)               # elbow stays one upper-arm from shoulder
    # forced window and left side behave; save/load round-trip
    sk_w = extract_skill(npz, window=(0.4, 1.3), save=False)
    assert abs(sk_w["duration_s"] - 0.9) < 0.03
    p = save_skill(sk, out_dir=tmp / "skills_db")
    assert load_skill("synth_jab", out_dir=tmp / "skills_db")["wrist_rel"] == sk["wrist_rel"] and p.exists()
    real = sorted(glob.glob(str(ROOT / "teach/data/motion_*.npz")))
    for f in real:
        s = extract_skill(f, save=False)
        print("SKILL real %s: side=%s arm_len=%.3f peak_reach=%.2f T=%d" % (Path(f).name, s["side"], s["human_arm_len_m"], s["peak_reach_ratio"], len(s["wrist_rel"])))
        assert s["fps"] == 50 and len(s["wrist_rel"]) > 10
    if not real:
        print("SKILL real: no teach/data/motion_*.npz present at test time (not tested)")

    # ---------------- (B) discovery + retarget on 4 robots
    results, models = {}, {}
    for rn, rel in ROBOTS.items():
        m = mujoco.MjModel.from_xml_path(str(ROOT / rel))
        models[rn] = m
        arms = discover_arms(m)
        assert set(arms) == {"left", "right"}
        for s, c in arms.items():
            assert len(c.joint_names) >= 3 and c.arm_len_m > 0.1
            assert c.side == s and np.all(c.lo < c.hi)
        # sides are on the correct lateral sides and mirror each other
        assert arms["left"].shoulder_base[1] > 0 > arms["right"].shoulder_base[1]
        assert abs(arms["left"].arm_len_m - arms["right"].arm_len_m) < 1e-3
        print("DISCOVER %-6s dof L/R=%d/%d shoulder_dof=%d arm_len=%.3f m (upper %.3f fore %.3f) joints=%s"
              % (rn, len(arms["left"].joint_names), len(arms["right"].joint_names), arms["right"].n_shoulder_dof,
                 arms["right"].arm_len_m, arms["right"].upper_len_m, arms["right"].fore_len_m, arms["right"].joint_names))
        for side in ("right", "left"):
            r = retarget(sk, m, side, mjcf_name=rn)
            c = arms[side]
            q = r["q"]
            # joint limits respected
            assert np.all(q >= c.lo - 1e-9) and np.all(q <= c.hi + 1e-9), (rn, side)
            # independent FK reproduces the reported wrist path and residual
            fk = fk_wrist_base(m, c, q)
            assert np.allclose(fk, r["wrist_path_m"], atol=1e-6), (rn, side)
            res = np.linalg.norm(fk - r["target_path_m"], axis=1)
            assert abs(res.mean() - r["residual_m_mean"]) < 1e-6 and abs(np.percentile(res, 95) - r["residual_m_p95"]) < 1e-6
            assert r["unreachable_frac"] <= 1.0 and r["scale"] == c.arm_len_m and r["fps"] == 50
            assert r["q"].shape == (len(sk["wrist_rel"]), len(c.joint_names))
            results[(rn, side)] = r
            print("RETARGET %-6s %-5s dof=%d L=%.3f resid mean %.4f m (%.1f%% L) p95 %.4f m (%.1f%% L) unreachable=%.3f unmet=%.3f limit_hits=%.3f max_speed=%.1f rad/s elbow_res=%.3f rank=%d ok=%s"
                  % (rn, side, r["n_dof"], r["arm_len_m"], r["residual_m_mean"], 100 * r["residual_frac_mean"], r["residual_m_p95"],
                     100 * r["residual_frac_p95"], r["unreachable_frac"], r["unmet_frac"], r["limit_hits_frac"],
                     r["max_joint_speed_rad_s"], r["elbow_residual_m_mean"], r["wrist_jacobian_rank"], r["ok"]))
            for n in r["notes"]:
                print("   note:", n)
        # left arm of a right-handed skill is the mirrored solution of the right arm (side mirroring is applied)
        wl, wr_ = results[(rn, "left")]["wrist_path_m"], results[(rn, "right")]["wrist_path_m"]
        assert np.allclose(wl[:, 0], wr_[:, 0], atol=0.03) and np.allclose(wl[:, 1], -wr_[:, 1], atol=0.03), rn

    # same skill -> DIFFERENT joint trajectories on different robots
    names = list(ROBOTS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = results[(names[i], "right")], results[(names[j], "right")]
            same_shape = a["q"].shape == b["q"].shape
            diff = (not same_shape) or float(np.abs(a["q"] - b["q"]).max()) > 0.2
            assert diff, (names[i], names[j])
            assert a["joint_names"] != b["joint_names"]
    assert len({results[(n, "right")]["q"].shape[1] for n in names}) >= 2  # arm DoF differ across the robots
    # the targets are scaled by each robot's own arm length
    for n in names:
        r = results[(n, "right")]
        assert abs(np.max(np.linalg.norm(r["target_path_m"] - discover_arms(models[n])["right"].shoulder_base, axis=1)) - sk["peak_reach_ratio"] * r["arm_len_m"]) < 0.01 * r["arm_len_m"] + 1e-3
    # every frame the IK failed to meet (> 4% arm length) must be explained by a joint at its limit (honest failure, not a solver bug)
    for (n, side), r in results.items():
        c = discover_arms(models[n])[side]
        bad = np.linalg.norm(r["wrist_path_m"] - r["target_clamped_path_m"], axis=1) > 0.04 * r["arm_len_m"]
        near = ((r["q"] - c.lo) < 0.02) | ((c.hi - r["q"]) < 0.02)
        assert np.all(near[bad].any(axis=1)), (n, side, "unmet frame without a joint at its limit")
    # robots whose arms can fold deeply enough must track the punch well
    for n in ("g1", "h1"):
        assert results[(n, "right")]["ok"], (n, results[(n, "right")]["residual_frac_p95"])
    # apollo / t1 cannot fold the elbow as deeply as the human wind-up: honest not-ok, but the mean error stays small and only a minority of frames fail
    for n in ("apollo", "t1"):
        r = results[(n, "right")]
        assert r["residual_frac_mean"] < 0.03 and r["unmet_frac"] < 0.25, (n, r["residual_frac_mean"], r["unmet_frac"])

    # ---------------- negative control: target 3 arm-lengths away must be reported unreachable
    far = dict(sk)
    far["wrist_rel"] = (np.array(sk["wrist_rel"]) * 3.0 + np.array([2.0, 0, 0])).tolist()  # distance >= 3 arm lengths at peak
    far["elbow_rel"] = (np.array(sk["elbow_rel"]) * 3.0 + np.array([2.0, 0, 0])).tolist()
    for n in names:
        r = retarget(far, models[n], "right", mjcf_name=n)
        print("NEGCTRL %-6s unreachable=%.3f resid mean %.3f m (%.2f L) ok=%s" % (n, r["unreachable_frac"], r["residual_m_mean"], r["residual_frac_mean"], r["ok"]))
        assert r["unreachable_frac"] > 0.9 and not r["ok"] and r["residual_frac_mean"] > 1.0
        c = discover_arms(models[n])["right"]
        assert np.all(r["q"] >= c.lo - 1e-9) and np.all(r["q"] <= c.hi + 1e-9)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
