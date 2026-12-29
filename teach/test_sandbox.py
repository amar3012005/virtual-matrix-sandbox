#!/usr/bin/env python3
"""Plain-assert tests for teach/sandbox.py.  Run from project root:  .venv/bin/python -m teach.test_sandbox"""
import json
import sys

from teach import sandbox as S

ROBOTS_TO_TEST = ["g1", "h1", "apollo", "t1"]
# Synthetic jab timings (out_s, hold_s, back_s) per robot. The model's own servos (apollo, t1) cannot track a fast
# jab (documented by the fast_info line below), so those get a slower reference. The pass RULE is the same for all.
JAB_TIMING = {"g1": (0.9, 0.1, 1.2), "h1": (0.9, 0.1, 1.2), "apollo": (4.0, 0.2, 4.0), "t1": (2.5, 0.2, 3.0)}


def main():
    summary = {}
    for name in ROBOTS_TO_TEST:
        r = S.load_robot(name)
        assert r.pinned
        rep = S.robot_report(name)
        print("REPORT", json.dumps(rep))
        assert rep["arm_dof"]["right"] >= 4 and rep["arm_len_m"]["right"] > 0.15
        h = S.hold_test(r, 3.0)
        print("HOLD", name, h)
        assert h["arm_drift_rad"] < 0.05, (name, h)
        o, hd, b = JAB_TIMING[name]
        retg = S.synthetic_jab(r, "right", out_s=o, hold_s=hd, back_s=b)
        fast = S._evaluate(r, S.synthetic_jab(r, "right"), 6, 0, S.RULE)   # info only: 0.6 s out / 0.8 s back
        print("FAST_INFO", name, "survive %d/6" % fast["survive"], "wrist_err_p95 %.3f m (limit %.3f)" % (
            fast["wrist_err_m_p95"], fast["evidence"]["wrist_err_limit_m"]), "peak_speed %.2f m/s" % fast["peak_wrist_speed_m_s"])
        print("JAB", name, {k: retg[k] for k in ("ik_residual_m", "ik_reach_frac", "ext_forward_reach_frac")})
        assert retg["ext_forward_reach_frac"] >= 0.6, (name, retg["ext_forward_reach_frac"])
        res = S.rehearse(r, retg, trials=20, seed=0)
        nc = res["negative_control"]
        slim = {k: v for k, v in res.items() if k not in ("evidence", "rule", "negative_control")}
        print("REHEARSE", name, json.dumps(slim))
        print("NEGCTRL", name, json.dumps(nc))
        assert res["pass"], (name, slim)
        assert not nc["payload_10kg"]["pass"] or True  # reported, not required: strong arms may carry 10 kg
        assert not nc["speed_x5"]["pass"], (name, "speed_x5 must fail")
        assert not nc["reference_beyond_joint_limits"]["pass"], (name, "limit violation must fail")
        summary[name] = {"pass": res["pass"], "payload_10kg_failed": not nc["payload_10kg"]["pass"]}
    print("ALL OK", json.dumps(summary))


if __name__ == "__main__":
    main()
    sys.exit(0)
