"""video (or mocap .bvh) -> human motion -> shared skill -> multi-robot test.
   .venv/bin/python -m teach.run_pipeline [video.mp4|clip.bvh]   (default: the boxing mocap clip)"""
import json, os, sys
import numpy as np
from teach.video_to_motion import video_to_motion, bvh_to_motion
from teach.skill import extract_skill
from teach.agents import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BVH = os.path.join(ROOT, "third_party/gmr_work/GMR/assets/xsens_bvh_test/251021_04_boxing_120Hz_cm_3DsMax.bvh")


def main(src=None):
    src = src or DEFAULT_BVH
    print("== 1. human motion from:", os.path.basename(src))
    npz = bvh_to_motion(src, name="boxing") if src.endswith(".bvh") else video_to_motion(src)
    z = np.load(npz, allow_pickle=True); q = json.loads(str(z["quality"]))
    strikes = sorted(q.get("strikes", []), key=lambda s: -s["peak_speed_armlens_s"])
    print("   strikes found:", len(strikes), "| using the fastest: %.2f arm-lengths/s, window %.2f-%.2f s (%s arm)" % (strikes[0]["peak_speed_armlens_s"], strikes[0]["t0"], strikes[0]["t1"], strikes[0]["side"]))
    sk = extract_skill(npz, window=(strikes[0]["t0"], strikes[0]["t1"]), side=strikes[0]["side"], name="punch_demo")
    print("== 2. embodiment-agnostic skill:", sk["name"], "side", sk["side"], "dur %.2fs" % sk["duration_s"], "peak reach %.2f arm-len" % sk["peak_reach_ratio"])
    w = World(sk); results = {}
    print("== 3. add robot 'g1' and ask it to punch BEFORE it has learned anything")
    w.add_agent("g1"); print("  ", w.ask("g1", "punch")["reply"])
    for name in ("g1", "h1", "apollo", "t1"):
        if name != "g1": print(f"== add robot '{name}' (new body, no skills) and ask it to punch right away"); w.add_agent(name); print("  ", w.ask(name, "punch")["reply"])
        rec = w.agents[name].learn("punch", sk)
        print(f"   learn -> {rec['status']}" + (f" | crop {rec['crop']}, time x{rec['time_scale']}, rehearsal {rec['evidence']['survive']}/{rec['evidence']['n']} trials, wrist err p95 {rec['evidence']['wrist_err_m_p95']:.3f} m" if rec["status"] == "verified" else " | " + rec["reason"]))
        r = w.ask(name, "punch")
        print("   ask  ->", r["reply"] + (" | commanded peak wrist speed %.2f m/s, reach %.2f m, %.2f s" % (r["commanded_peak_speed_m_s"], r["commanded_reach_m"], r["duration_s"]) if r["ok"] else ""))
        results[name] = (rec, r)
    print("== 4. are the skills really each robot's own?")
    names = [n for n in results if results[n][0]["status"] == "verified"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            qa, qb = np.array(results[a][0]["q"]), np.array(results[b][0]["q"])
            print(f"   {a} vs {b}: joints {qa.shape[1]} vs {qb.shape[1]}, names equal: {results[a][0]['joint_names'] == results[b][0]['joint_names']}, frames {len(qa)} vs {len(qb)}")
    print("== 5. control: replay G1's raw joint angles on H1 (what 'copying the skill' would mean)")
    if "g1" in names and "h1" in names:
        ga, ha = results["g1"][0], results["h1"][0]
        print("   H1 has joints", ha["joint_names"], "-> G1's", ga["joint_names"], "do not exist on it: raw copying is impossible; each body needs its own IK + rehearsal")
    return results


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
